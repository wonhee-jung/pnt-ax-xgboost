#!/usr/bin/env python3
"""
Train Case6 XGBClassifier for tgt_unexp_death with categorical missing-labeling.

Case6 keeps the Case5 numeric rolling-moment baseline and adds object/category
columns as integer category-code features:
  - missing values -> "__MISSING__"
  - validation/test categories unseen in train -> "__UNKNOWN__"

Category mappings are learned from the train split only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

import prepare_xgboost_case5_numpy_dataset as case5_numpy
import train_xgboost_tgt_unexp_death_case5 as case5_train
import xgboost_pipeline_utils as pipeline_utils


N_TRIALS: int | str = 5

TARGET_COL = "tgt_unexp_death"
GROUP_COL = "stay_id"
TIME_COL = "window_end"
CSV_PATTERN = "v17_part_*.csv"
SEED = 42
UNKNOWN_CATEGORY = "__UNKNOWN__"
MISSING_CATEGORY = "__MISSING__"
UNKNOWN_CODE = 0
MISSING_CODE = 1

TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
OUTPUT_DIR = Path("outputs/outputs_xgboost_tgt_unexp_death_case6_xgbclassifier")
ARTIFACT_DIR_NAME = "numpy_dataset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train Case6 XGBClassifier with categorical missing-labeling ablation."
        )
    )
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-pattern", default=CSV_PATTERN)
    parser.add_argument("--window-size", type=int, default=case5_numpy.WINDOW_SIZE)
    parser.add_argument("--moment-min-periods", type=int, default=4)
    parser.add_argument(
        "--moment-features",
        default="mean,var,skew,kurt,latest,delta",
        help=(
            "Comma-separated rolling numeric features to materialize. "
            "Categorical columns are appended as current category-code features."
        ),
    )
    parser.add_argument(
        "--delete-numpy-parts",
        action="store_true",
        help="Delete per-CSV part .npy files after merged X/y/groups arrays are written.",
    )
    parser.add_argument("--max-train-files", type=int, default=None)
    parser.add_argument("--max-validation-files", type=int, default=None)
    parser.add_argument(
        "--all-files",
        action="store_true",
        help="Use every train/validation CSV file regardless of N_TRIALS.",
    )
    parser.add_argument(
        "--reuse-numpy",
        action="store_true",
        help="Reuse existing NumPy artifacts when metadata files are present.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--min-child-weight", type=float, default=20.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.7)
    parser.add_argument("--reg-lambda", type=float, default=10.0)
    parser.add_argument("--reg-alpha", type=float, default=0.0)
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--threshold-trials", type=int, default=1001)
    parser.add_argument("--recall-target", type=float, default=0.80)
    return parser.parse_args()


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


def normalize_category_values(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.strip()
    return normalized.mask(normalized.isna() | normalized.eq(""), MISSING_CATEGORY)


def infer_case6_feature_columns(
    first_csv: Path,
) -> tuple[list[str], list[str], list[str], list[str]]:
    sample = pd.read_csv(first_csv, nrows=5000, low_memory=False)
    columns = sample.columns.tolist()
    required = {GROUP_COL, TIME_COL, TARGET_COL}
    missing_required = sorted(required - set(columns))
    if missing_required:
        raise ValueError(f"Missing required columns in {first_csv}: {missing_required}")

    excluded = case5_numpy.excluded_columns(columns)
    numeric_candidates: list[str] = []
    categorical_candidates: list[str] = []
    for col in columns:
        if col in excluded:
            continue
        converted = pd.to_numeric(sample[col], errors="coerce")
        if converted.notna().sum() > 0:
            numeric_candidates.append(col)
        elif sample[col].notna().sum() > 0:
            categorical_candidates.append(col)

    static_numeric_cols = [
        col
        for col in columns
        if col in case5_numpy.STATIC_NUMERIC_COLS and col in numeric_candidates
    ]
    dynamic_numeric_cols = [
        col for col in numeric_candidates if col not in static_numeric_cols
    ]
    usecols = (
        [GROUP_COL, TIME_COL, TARGET_COL]
        + static_numeric_cols
        + dynamic_numeric_cols
        + categorical_candidates
    )
    return static_numeric_cols, dynamic_numeric_cols, categorical_candidates, usecols


def build_category_mappings(
    train_files: list[Path],
    categorical_cols: list[str],
) -> dict[str, dict[str, int]]:
    values_by_col: dict[str, set[str]] = {col: set() for col in categorical_cols}
    if not categorical_cols:
        return {}

    for idx, csv_path in enumerate(train_files, start=1):
        print(f"[{idx:03d}] scan categories {csv_path}")
        frame = pd.read_csv(csv_path, usecols=categorical_cols, low_memory=False)
        for col in categorical_cols:
            values = normalize_category_values(frame[col])
            unique_values = set(values[values != MISSING_CATEGORY].dropna().tolist())
            values_by_col[col].update(str(value) for value in unique_values)

    mappings: dict[str, dict[str, int]] = {}
    for col, values in values_by_col.items():
        mapping = {UNKNOWN_CATEGORY: UNKNOWN_CODE, MISSING_CATEGORY: MISSING_CODE}
        for offset, value in enumerate(sorted(values), start=2):
            mapping[value] = offset
        mappings[col] = mapping
    return mappings


def encode_categorical_frame(
    frame: pd.DataFrame,
    categorical_cols: list[str],
    category_mappings: dict[str, dict[str, int]],
    *,
    dtype=np.float32,
) -> np.ndarray:
    encoded = np.empty((len(frame), len(categorical_cols)), dtype=dtype)
    for idx, col in enumerate(categorical_cols):
        mapping = category_mappings[col]
        values = normalize_category_values(frame[col])
        encoded[:, idx] = (
            values.map(mapping)
            .fillna(UNKNOWN_CODE)
            .astype(dtype)
            .to_numpy()
        )
    return encoded


def make_case6_feature_metadata(
    static_cols: list[str],
    dynamic_cols: list[str],
    categorical_cols: list[str],
    moment_features: tuple[pipeline_utils.MomentOffset, ...],
) -> tuple[dict[str, int], list[str]]:
    _, feature_index, feature_names = pipeline_utils.make_moment_feature_index(
        static_cols,
        dynamic_cols,
        moment_features,
    )
    categorical_start = len(feature_names)
    for idx, col in enumerate(categorical_cols):
        feature_name = f"{col}_category_code"
        feature_names.append(feature_name)
        feature_index[pipeline_utils.sanitize_enum_name(feature_name)] = (
            categorical_start + idx
        )
    return feature_index, feature_names


class Case6NumpyDatasetBuilder:
    def __init__(
        self,
        *,
        output_dir: Path,
        static_cols: list[str],
        dynamic_cols: list[str],
        categorical_cols: list[str],
        category_mappings: dict[str, dict[str, int]],
        usecols: list[str],
        window_size: int,
        moment_min_periods: int,
        moment_features: tuple[pipeline_utils.MomentOffset, ...],
        delete_parts_after_merge: bool,
        float_dtype=np.float32,
        group_dtype=np.int64,
        target_dtype=np.int8,
    ) -> None:
        self.output_dir = output_dir
        self.static_cols = static_cols
        self.dynamic_cols = dynamic_cols
        self.categorical_cols = categorical_cols
        self.category_mappings = category_mappings
        self.usecols = usecols
        self.window_size = window_size
        self.moment_min_periods = moment_min_periods
        self.moment_features = moment_features
        self.delete_parts_after_merge = delete_parts_after_merge
        self.float_dtype = float_dtype
        self.group_dtype = group_dtype
        self.target_dtype = target_dtype
        self.feature_index, self.feature_names = make_case6_feature_metadata(
            static_cols,
            dynamic_cols,
            categorical_cols,
            moment_features,
        )
        self.feature_count = len(self.feature_names)
        self.carry_by_group: dict[int, pd.DataFrame] = {}
        self.static_first_by_group: dict[int, np.ndarray] = {}
        self.part_metadata: list[dict[str, object]] = []

    def process_csv_files(self, csv_files: list[Path]) -> None:
        for part_idx, csv_path in enumerate(csv_files, start=1):
            self.part_metadata.append(self.process_one_file(csv_path, part_idx))

    def process_one_file(self, csv_path: Path, part_idx: int) -> dict[str, object]:
        print(f"[{part_idx:03d}] load {csv_path}")
        df = pd.read_csv(csv_path, usecols=self.usecols, low_memory=False)
        df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
        df = df.sort_values([GROUP_COL, TIME_COL], kind="mergesort").reset_index(
            drop=True
        )

        X = np.empty((len(df), self.feature_count), dtype=self.float_dtype)
        y = (
            pd.to_numeric(df[TARGET_COL], errors="coerce")
            .fillna(0)
            .astype(self.target_dtype)
            .to_numpy()
        )
        groups = (
            pd.to_numeric(df[GROUP_COL], errors="raise")
            .astype(self.group_dtype)
            .to_numpy()
        )

        numeric_width = len(self.dynamic_cols) * len(self.moment_features)
        static_width = len(self.static_cols)
        categorical_start = numeric_width + static_width

        row_start = 0
        for group_id, current_group in df.groupby(GROUP_COL, sort=False):
            current_count = len(current_group)
            group_key = int(group_id)
            carry = self.carry_by_group.get(group_key)
            if carry is not None and len(carry):
                work_group = pd.concat([carry, current_group], axis=0, ignore_index=True)
            else:
                work_group = current_group.reset_index(drop=True)

            if group_key not in self.static_first_by_group:
                self.static_first_by_group[group_key] = (
                    work_group[self.static_cols]
                    .iloc[0]
                    .apply(pd.to_numeric, errors="coerce")
                    .to_numpy(dtype=self.float_dtype)
                )

            dynamic_features = pipeline_utils.build_rolling_moment_features(
                work_group[self.dynamic_cols],
                self.window_size,
                float_dtype=self.float_dtype,
                moment_min_periods=self.moment_min_periods,
                moment_features=self.moment_features,
            )
            features_current = dynamic_features[-current_count:]

            row_end = row_start + current_count
            X[row_start:row_end, :numeric_width] = features_current
            if self.static_cols:
                X[row_start:row_end, numeric_width:categorical_start] = (
                    self.static_first_by_group[group_key]
                )
            if self.categorical_cols:
                X[row_start:row_end, categorical_start:] = encode_categorical_frame(
                    current_group,
                    self.categorical_cols,
                    self.category_mappings,
                    dtype=self.float_dtype,
                )

            tail_cols = [GROUP_COL, TIME_COL] + self.dynamic_cols + self.static_cols
            self.carry_by_group[group_key] = (
                work_group[tail_cols].tail(self.window_size - 1).copy()
            )
            row_start = row_end

        if row_start != len(df):
            raise RuntimeError(f"Internal row assembly mismatch in {csv_path}")

        part_dir = self.output_dir / "parts"
        part_dir.mkdir(parents=True, exist_ok=True)
        x_path = part_dir / f"X_part_{part_idx:03d}.npy"
        y_path = part_dir / f"y_part_{part_idx:03d}.npy"
        groups_path = part_dir / f"groups_part_{part_idx:03d}.npy"
        np.save(x_path, X)
        np.save(y_path, y)
        np.save(groups_path, groups)

        return {
            "part_idx": part_idx,
            "csv": str(csv_path),
            "rows": int(len(df)),
            "positive_rows": int((y == 1).sum()),
            "x_path": str(x_path),
            "y_path": str(y_path),
            "groups_path": str(groups_path),
        }

    def merge_parts(self) -> dict[str, object]:
        return pipeline_utils.merge_npy_parts(
            self.part_metadata,
            self.output_dir,
            self.feature_count,
            float_dtype=self.float_dtype,
            group_dtype=self.group_dtype,
            target_dtype=self.target_dtype,
            delete_parts=self.delete_parts_after_merge,
        )

    def metadata(self, merged: dict[str, object]) -> dict[str, object]:
        positive_rows = int(sum(int(item["positive_rows"]) for item in self.part_metadata))
        return {
            "target_col": TARGET_COL,
            "group_col": GROUP_COL,
            "time_col": TIME_COL,
            "window_size": self.window_size,
            "moment_min_periods": self.moment_min_periods,
            "moment_offsets": {item.name: int(item) for item in pipeline_utils.MomentOffset},
            "selected_moment_features": [item.name.lower() for item in self.moment_features],
            "feature_index": self.feature_index,
            "feature_names": self.feature_names,
            "static_numeric_columns": self.static_cols,
            "dynamic_numeric_columns": self.dynamic_cols,
            "categorical_columns": self.categorical_cols,
            "categorical_encoding": {
                "missing_category": MISSING_CATEGORY,
                "unknown_category": UNKNOWN_CATEGORY,
                "missing_code": MISSING_CODE,
                "unknown_code": UNKNOWN_CODE,
                "known_category_start_code": 2,
                "mapping_source": "train split only",
                "feature_policy": "current row category code, no rolling moments",
            },
            "category_cardinality": {
                col: len(mapping) for col, mapping in self.category_mappings.items()
            },
            "part_metadata": self.part_metadata,
            "merged": merged,
            "positive_rows": positive_rows,
            "negative_rows": int(merged["rows"] - positive_rows),
        }


def build_or_load_numpy_dataset(
    *,
    split_name: str,
    csv_files: list[Path],
    output_dir: Path,
    static_cols: list[str],
    dynamic_cols: list[str],
    categorical_cols: list[str],
    category_mappings: dict[str, dict[str, int]],
    usecols: list[str],
    window_size: int,
    moment_min_periods: int,
    moment_features: tuple[pipeline_utils.MomentOffset, ...],
    delete_numpy_parts: bool,
    reuse_numpy: bool,
) -> dict:
    split_output_dir = output_dir / ARTIFACT_DIR_NAME / split_name
    metadata_path = split_output_dir / f"{split_name}_numpy_dataset_metadata.json"
    if reuse_numpy and metadata_path.exists():
        return pipeline_utils.load_json(metadata_path)

    split_output_dir.mkdir(parents=True, exist_ok=True)
    builder = Case6NumpyDatasetBuilder(
        output_dir=split_output_dir,
        static_cols=static_cols,
        dynamic_cols=dynamic_cols,
        categorical_cols=categorical_cols,
        category_mappings=category_mappings,
        usecols=usecols,
        window_size=window_size,
        moment_min_periods=moment_min_periods,
        moment_features=moment_features,
        delete_parts_after_merge=delete_numpy_parts,
    )
    builder.process_csv_files(csv_files)
    merged = builder.merge_parts()
    metadata = {
        "case": "case6_xgbclassifier_categorical_missing_labeling",
        "split": split_name,
        "data_dir": str(csv_files[0].parent) if csv_files else "",
        "csv_pattern": CSV_PATTERN,
        "file_count": len(csv_files),
        "csv_files": [str(path) for path in csv_files],
        **builder.metadata(merged),
    }
    pipeline_utils.write_json(metadata_path, metadata)
    return metadata


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = pipeline_utils.setup_run_logging(args.output_dir, args)

    max_train_files = max_files_from_n_trials(args.max_train_files, args.all_files)
    max_validation_files = max_files_from_n_trials(
        args.max_validation_files,
        args.all_files,
    )
    moment_features = pipeline_utils.parse_moment_features(args.moment_features)

    with pipeline_utils.timed_step("List split CSV files"):
        train_files = case5_train.list_split_files(
            args.train_dir,
            args.csv_pattern,
            max_train_files,
        )
        validation_files = case5_train.list_split_files(
            args.validation_dir,
            args.csv_pattern,
            max_validation_files,
        )
        print(f"train files: {len(train_files)}")
        print(f"validation files: {len(validation_files)}")

    with pipeline_utils.timed_step("Infer Case6 feature columns"):
        static_cols, dynamic_cols, categorical_cols, usecols = (
            infer_case6_feature_columns(train_files[0])
        )
        print(f"static numeric columns: {len(static_cols)}")
        print(f"dynamic numeric columns: {len(dynamic_cols)}")
        print(f"categorical columns: {len(categorical_cols)}")
        print("categorical columns:", categorical_cols)

    mapping_path = args.output_dir / "category_mapping.json"
    with pipeline_utils.timed_step("Build train category mappings"):
        if args.reuse_numpy and mapping_path.exists():
            category_mappings = pipeline_utils.load_json(mapping_path)
        else:
            category_mappings = build_category_mappings(train_files, categorical_cols)
            pipeline_utils.write_json(mapping_path, category_mappings)

    with pipeline_utils.timed_step("Build train NumPy dataset"):
        train_metadata = build_or_load_numpy_dataset(
            split_name="train",
            csv_files=train_files,
            output_dir=args.output_dir,
            static_cols=static_cols,
            dynamic_cols=dynamic_cols,
            categorical_cols=categorical_cols,
            category_mappings=category_mappings,
            usecols=usecols,
            window_size=args.window_size,
            moment_min_periods=args.moment_min_periods,
            moment_features=moment_features,
            delete_numpy_parts=args.delete_numpy_parts,
            reuse_numpy=args.reuse_numpy,
        )

    with pipeline_utils.timed_step("Build validation NumPy dataset"):
        validation_metadata = build_or_load_numpy_dataset(
            split_name="validation",
            csv_files=validation_files,
            output_dir=args.output_dir,
            static_cols=static_cols,
            dynamic_cols=dynamic_cols,
            categorical_cols=categorical_cols,
            category_mappings=category_mappings,
            usecols=usecols,
            window_size=args.window_size,
            moment_min_periods=args.moment_min_periods,
            moment_features=moment_features,
            delete_numpy_parts=args.delete_numpy_parts,
            reuse_numpy=args.reuse_numpy,
        )

    with pipeline_utils.timed_step("Load NumPy memmaps"):
        X_train, y_train, _ = case5_train.load_xy(train_metadata)
        X_validation, y_validation, validation_groups = case5_train.load_xy(
            validation_metadata
        )

    scale_pos_weight = case5_train.positive_weight_from_y(y_train)
    selected_xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate,
        "max_depth": args.max_depth,
        "min_child_weight": args.min_child_weight,
        "gamma": args.gamma,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "reg_lambda": args.reg_lambda,
        "reg_alpha": args.reg_alpha,
        "scale_pos_weight": scale_pos_weight,
        "early_stopping_rounds": args.early_stopping_rounds,
        "tree_method": "hist",
        "device": args.device,
        "random_state": SEED,
    }

    with pipeline_utils.timed_step("Train XGBClassifier"):
        model: XGBClassifier = case5_train.build_classifier(args, scale_pos_weight)
        model.fit(
            X_train,
            y_train.astype(int),
            eval_set=[(X_validation, y_validation.astype(int))],
            verbose=True,
        )

    with pipeline_utils.timed_step("Predict validation probabilities"):
        validation_probability = case5_train.predict_probability(model, X_validation)

    with pipeline_utils.timed_step("Tune binary threshold"):
        threshold, threshold_summary = case5_train.tune_threshold(
            y_validation,
            validation_probability,
            args.threshold_trials,
            args.recall_target,
            args.output_dir,
        )

    with pipeline_utils.timed_step("Evaluate metrics"):
        metrics = {
            "default_threshold": case5_train.evaluate_binary(
                y_validation,
                validation_probability,
                case5_train.DEFAULT_THRESHOLD,
            ),
            "tuned_threshold": case5_train.evaluate_binary(
                y_validation,
                validation_probability,
                threshold,
            ),
            "threshold_optimization": threshold_summary,
            "stay_level": {
                "tuned_threshold": case5_train.evaluate_stay_level(
                    validation_groups,
                    y_validation,
                    validation_probability,
                    threshold,
                    args.output_dir,
                )
            },
        }

    with pipeline_utils.timed_step("Save metric plots"):
        case5_train.save_confusion_matrix_plot(
            args.output_dir / "confusion_matrix_default_threshold.png",
            metrics["default_threshold"],
            "Case6 Default Threshold Confusion Matrix",
        )
        case5_train.save_confusion_matrix_plot(
            args.output_dir / "confusion_matrix_tuned_threshold.png",
            metrics["tuned_threshold"],
            "Case6 Tuned Threshold Confusion Matrix",
        )
        case5_train.save_auc_curves(
            args.output_dir / "auc_roc_pr_curves.png",
            y_validation,
            validation_probability,
        )

    with pipeline_utils.timed_step("Save artifacts"):
        model_path = args.output_dir / "xgboost_tgt_unexp_death_case6.json"
        model.save_model(model_path)
        joblib.dump(
            {
                "model": model,
                "feature_names": train_metadata["feature_names"],
                "feature_index": train_metadata["feature_index"],
                "threshold": threshold,
                "target": TARGET_COL,
                "category_mappings": category_mappings,
            },
            args.output_dir / "xgboost_tgt_unexp_death_case6.joblib",
        )
        case5_train.save_validation_predictions(
            args.output_dir,
            validation_groups,
            y_validation,
            validation_probability,
            threshold,
        )

    run_metadata = {
        "case_name": "case6_tgt_unexp_death_xgbclassifier_categorical_missing_labeling",
        "design_doc": "codex_md/xgboost_case5_v17_unexp_death_large_split_design.md",
        "target": TARGET_COL,
        "model_type": "XGBClassifier",
        "input_train_dir": str(args.train_dir),
        "input_validation_dir": str(args.validation_dir),
        "n_trials_scope": N_TRIALS,
        "train_file_count": len(train_files),
        "validation_file_count": len(validation_files),
        "train_rows": int(train_metadata["merged"]["rows"]),
        "validation_rows": int(validation_metadata["merged"]["rows"]),
        "feature_count": int(train_metadata["merged"]["features"]),
        "moment_features": [item.name.lower() for item in moment_features],
        "dynamic_numeric_feature_count": len(dynamic_cols),
        "static_numeric_feature_count": len(static_cols),
        "categorical_feature_count": len(categorical_cols),
        "categorical_columns": categorical_cols,
        "train_positive_rows": int(train_metadata["positive_rows"]),
        "validation_positive_rows": int(validation_metadata["positive_rows"]),
        "scale_pos_weight": scale_pos_weight,
        "selected_xgb_params": selected_xgb_params,
        "threshold": threshold,
        "model_json": str(model_path),
        "category_mapping": str(mapping_path),
        "log_file": str(log_path),
    }
    pipeline_utils.write_json(args.output_dir / "metrics.json", metrics)
    pipeline_utils.write_json(args.output_dir / "run_metadata.json", run_metadata)
    pipeline_utils.write_json(
        args.output_dir / "feature_metadata.json",
        {
            "feature_names": train_metadata["feature_names"],
            "feature_index": train_metadata["feature_index"],
            "moment_offsets": train_metadata["moment_offsets"],
            "static_numeric_columns": static_cols,
            "dynamic_numeric_columns": dynamic_cols,
            "categorical_columns": categorical_cols,
            "categorical_encoding": train_metadata["categorical_encoding"],
            "category_cardinality": train_metadata["category_cardinality"],
        },
    )

    print("Training complete")
    print(json.dumps(run_metadata, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
