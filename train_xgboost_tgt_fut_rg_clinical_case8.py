#!/usr/bin/env python3
"""
Train Case8 XGBRegressor for tgt_fut_rg_clinical on v17 split CSV folders.

Case8 keeps the Case3 experimental design:
  - tgt_fut_rg_clinical 0~3 ordinal risk grade
  - XGBRegressor continuous risk score
  - Case2 24h summary features
  - numeric dynamic skew_24h/kurt_24h moments
  - validation score fixed, then ordinal threshold tuning

Only the dataset source changes from v16 split CSV files to the v17
train/validation folders used by Case6/Case7. Case8 also keeps the Case7
current-severity proxy exclusion policy for cur_sofa_*, news2_score, and qsofa.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import train_xgboost_tgt_fut_rg_clinical_case2 as case2
import train_xgboost_tgt_fut_rg_clinical_case3 as case3
import xgboost_pipeline_utils as pipeline_utils


N_TRIALS: int | str = 5

TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
CSV_PATTERN = "v17_part_*.csv"
OUTPUT_DIR = Path("outputs/outputs_xgboost_tgt_fut_rg_clinical_case8_v17_numeric_moments")
CASE8_SOURCE_PATH = Path("sample/v17")
CASE8_EXCLUDED_PROXY_COLS = {
    "news2_score",
    "qsofa",
}

_CURRENT_ARGS: argparse.Namespace | None = None
_CASE2_XGB_REGRESSOR_OPTION = case2.xgb_regressor_option


def load_v17_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    required = {"stay_id", "window_end", case2.TARGET_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing)}")

    df["window_end"] = pd.to_datetime(df["window_end"], errors="raise")
    if "window_start" in df.columns:
        df["window_start"] = pd.to_datetime(df["window_start"], errors="raise")
    return df


def max_files_from_n_trials(override: int | None, use_all_files: bool) -> int | None:
    if use_all_files:
        return None
    if override is not None:
        return override
    if N_TRIALS == "ALL":
        return None
    if isinstance(N_TRIALS, int) and N_TRIALS > 0:
        return N_TRIALS
    raise ValueError('N_TRIALS must be a positive int or "ALL".')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train Case8 tgt_fut_rg_clinical XGBRegressor using the Case3 "
            "numeric-moment design on sample/v17 train/validation folders."
        )
    )
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-pattern", default=CSV_PATTERN)
    parser.add_argument("--max-train-files", type=int, default=None)
    parser.add_argument("--max-validation-files", type=int, default=None)
    parser.add_argument(
        "--all-files",
        action="store_true",
        help="Use every train/validation CSV file instead of the N_TRIALS smoke scope.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=CASE8_SOURCE_PATH,
        help="Compatibility metadata path. Case8 loads --train-dir/--validation-dir.",
    )
    parser.add_argument("--validation-size", type=float, default=0.20)
    parser.add_argument(
        "--confusion-matrix-only",
        action="store_true",
        help="Generate confusion_matrix.png from an existing metrics.json without training.",
    )
    parser.add_argument(
        "--update-metrics-only",
        action="store_true",
        help="Add derived metrics to an existing metrics.json without training.",
    )
    parser.add_argument(
        "--auc-metrics-only",
        action="store_true",
        help="Deprecated for Case8 XGBRegressor; AUC probability metrics are not produced.",
    )
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--confusion-matrix-png", type=Path, default=None)
    parser.add_argument("--model-joblib", type=Path, default=None)
    parser.add_argument("--validation-predictions-csv", type=Path, default=None)
    parser.add_argument("--use-optuna", action="store_true", help="Deprecated.")
    parser.add_argument(
        "--no-optuna",
        action="store_true",
        help="Disable Optuna tuning and use default XGBoost hyperparameters.",
    )
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--optuna-timeout", type=int, default=None)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="XGBoost training device. Case8 defaults to CPU to avoid GPU contention.",
    )
    parser.add_argument(
        "--model-objective",
        choices=["reg:squarederror", "reg:pseudohubererror"],
        default="reg:squarederror",
    )
    parser.add_argument(
        "--threshold-objective",
        choices=["macro_f1", "qwk"],
        default="macro_f1",
    )
    parser.add_argument("--threshold-trials", type=int, default=300)
    parser.add_argument("--skip-shap", action="store_true")

    args = parser.parse_args()
    args.train_split_csv = args.train_dir
    args.validation_split_csv = args.validation_dir

    global _CURRENT_ARGS
    _CURRENT_ARGS = args
    return args


def load_v17_split_dataframe(
    split_dir: Path,
    csv_pattern: str,
    max_files: int | None,
    split_name: str,
) -> tuple[pd.DataFrame, list[Path]]:
    csv_files = pipeline_utils.list_csv_files(split_dir, csv_pattern, max_files)
    print(f"{split_name} files: {len(csv_files)}")
    frames = []
    for idx, csv_path in enumerate(csv_files, start=1):
        print(f"[{split_name} {idx:03d}] load {csv_path}")
        frames.append(load_v17_dataset(csv_path))
    return pd.concat(frames, ignore_index=True), csv_files


def validate_no_split_overlap(train_df: pd.DataFrame, validation_df: pd.DataFrame) -> None:
    train_stays = set(train_df["stay_id"].dropna().unique().tolist())
    validation_stays = set(validation_df["stay_id"].dropna().unique().tolist())
    overlap = train_stays & validation_stays
    if overlap:
        examples = sorted(overlap)[:10]
        raise ValueError(
            "Train/validation split overlap detected by stay_id: "
            f"{len(overlap)} overlapping stays, examples={examples}"
        )


def load_or_create_v17_split_datasets(
    csv_path: Path,
    train_split_csv: Path,
    validation_split_csv: Path,
    validation_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    del csv_path, validation_size
    args = _CURRENT_ARGS
    if args is None:
        raise RuntimeError("Case8 arguments were not initialized.")

    max_train_files = max_files_from_n_trials(args.max_train_files, args.all_files)
    max_validation_files = max_files_from_n_trials(
        args.max_validation_files,
        args.all_files,
    )

    with case2.timed_step("Load v17 train split CSV parts"):
        train_df, train_files = load_v17_split_dataframe(
            train_split_csv,
            args.csv_pattern,
            max_train_files,
            "train",
        )
    with case2.timed_step("Load v17 validation split CSV parts"):
        validation_df, validation_files = load_v17_split_dataframe(
            validation_split_csv,
            args.csv_pattern,
            max_validation_files,
            "validation",
        )

    validate_no_split_overlap(train_df, validation_df)
    print(f"train rows: {len(train_df)}, stays: {train_df['stay_id'].nunique()}")
    print(
        "validation rows: "
        f"{len(validation_df)}, stays: {validation_df['stay_id'].nunique()}"
    )
    return (
        train_df,
        validation_df,
        (
            "v17_train_validation_part_dirs"
            f"_train_files_{len(train_files)}"
            f"_validation_files_{len(validation_files)}"
        ),
    )


def build_row_feature_frames(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train_row_frame, validation_row_frame, metadata = case3.build_row_feature_frames(
        train_df,
        validation_df,
    )
    args = _CURRENT_ARGS
    metadata.update(
        {
            "case8_design_doc": "codex_md/xgboost_case8_v17_numeric_moments_plan.md",
            "base_case": "case3_numeric_moments",
            "dataset_version": "v17",
            "dataset_train_dir": str(args.train_dir if args else TRAIN_DIR),
            "dataset_validation_dir": str(
                args.validation_dir if args else VALIDATION_DIR
            ),
            "dataset_csv_pattern": args.csv_pattern if args else CSV_PATTERN,
            "dataset_source_scripts": [
                "train_xgboost_tgt_unexp_death_case6.py",
                "train_xgboost_tgt_unexp_death_case7.py",
            ],
            "excluded_current_severity_proxy_policy": (
                "case7_no_current_severity_proxy"
            ),
            "excluded_current_severity_proxy_columns": [
                "cur_sofa_*",
                *sorted(CASE8_EXCLUDED_PROXY_COLS),
            ],
        }
    )
    return train_row_frame, validation_row_frame, metadata


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = set(case2.ID_AND_TIME_COLS)
    excluded |= set(case2.STRICT_MASKING_COLS)
    excluded |= CASE8_EXCLUDED_PROXY_COLS
    excluded |= {col for col in df.columns if col.startswith("cur_sofa_")}
    excluded |= {col for col in df.columns if col.startswith("tgt_")}
    excluded |= {col for col in df.columns if col.startswith("ref_")}
    return [col for col in df.columns if col not in excluded]


def xgb_regressor_option(objective: str = "reg:squarederror") -> dict:
    params = _CASE2_XGB_REGRESSOR_OPTION(objective)
    args = _CURRENT_ARGS
    params["device"] = args.device if args else "cpu"
    params["tree_method"] = "hist"
    return params


def build_summary_feature_frame(
    features: pd.DataFrame,
    dynamic_feature_cols: list[str],
) -> pd.DataFrame:
    numeric_cols = [
        col
        for col in dynamic_feature_cols
        if not isinstance(features[col].dtype, pd.CategoricalDtype)
    ]
    if not numeric_cols:
        return pd.DataFrame(index=features.index)

    numeric = features[numeric_cols].apply(pd.to_numeric, errors="coerce")
    rolling = numeric.rolling(window=case2.LAG_HOURS, min_periods=1)
    moment_rolling = numeric.rolling(
        window=case2.LAG_HOURS,
        min_periods=case3.MOMENT_MIN_PERIODS,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        skew_24h = moment_rolling.skew().add_suffix("_skew_24h")
        kurt_24h = moment_rolling.kurt().add_suffix("_kurt_24h")

    parts = [
        numeric.add_suffix("_last"),
        rolling.mean().add_suffix("_mean_24h"),
        rolling.min().add_suffix("_min_24h"),
        rolling.max().add_suffix("_max_24h"),
        rolling.std().add_suffix("_std_24h"),
        (numeric - numeric.shift(case2.LAG_HOURS - 1)).add_suffix("_delta_24h"),
        skew_24h,
        kurt_24h,
    ]

    threshold_parts = []
    for source_col, (feature_name, operator, threshold) in (
        case2.THRESHOLD_COUNT_SPECS.items()
    ):
        if source_col not in numeric.columns:
            continue
        if operator == ">":
            crossed = numeric[source_col] > threshold
        elif operator == "<":
            crossed = numeric[source_col] < threshold
        else:
            raise ValueError(f"Unsupported threshold operator: {operator}")
        threshold_parts.append(
            crossed.astype(np.float32)
            .rolling(window=case2.LAG_HOURS, min_periods=1)
            .sum()
            .rename(feature_name)
        )

    if threshold_parts:
        parts.append(pd.concat(threshold_parts, axis=1))

    return pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan)


def configure_case8() -> None:
    case3.configure_case3()
    case2.CASE_NAME = "case8_v17_numeric_moments"
    case2.CASE_DESCRIPTION = (
        "Case3 rolling masking + 24h representative summary features "
        "+ numeric skew/kurt moments on v17 train/validation split folders"
    )
    case2.CSV_PATH = CASE8_SOURCE_PATH
    case2.SPLIT_TRAIN_PATH = TRAIN_DIR
    case2.SPLIT_VALIDATION_PATH = VALIDATION_DIR
    case2.OUTPUT_DIR = OUTPUT_DIR
    case2.parse_args = parse_args
    case2.load_or_create_split_datasets = load_or_create_v17_split_datasets
    case2.get_feature_columns = get_feature_columns
    case2.xgb_regressor_option = xgb_regressor_option
    case2.build_summary_feature_frame = build_summary_feature_frame
    case2.build_row_feature_frames = build_row_feature_frames


def main() -> None:
    configure_case8()
    case2.main()


if __name__ == "__main__":
    main()
