#!/usr/bin/env python3
"""
Standalone Optuna-free Case11 test script.

This file intentionally does not import train_xgboost_tgt_unexp_death_case11.py.
It builds Case11 part NumPy artifacts and trains one fixed XGBClassifier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import warnings
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

try:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        fbeta_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except ImportError:  # pragma: no cover
    average_precision_score = None
    balanced_accuracy_score = None
    confusion_matrix = None
    f1_score = None
    fbeta_score = None
    precision_score = None
    recall_score = None
    roc_auc_score = None


CASE_NAME = "case11_test_no_optuna"
OUTPUT_DIR = Path("outputs/case11_test_outputs")
TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
CSV_PATTERN = "v17_part_*.csv"
ARTIFACT_DIR_NAME = "numpy_dataset"
MODEL_DIR_NAME = "model_no_optuna"

GROUP_COL = "stay_id"
WINDOW_START_COL = "window_start"
TIME_COL = "window_end"
SOURCE_TARGET_COL = "tgt_unexp_death"
TARGET_COL = "tgt_unexp_death_tplus6"
LABEL_MODE = "tgt_unexp_death_tplus6_anchor"
TARGET_DEFINITION_VERSION = 1
INPUT_WINDOW = "[t-23h,t]"
EFFECTIVE_WINDOW = "target row at t+6h"
ANCHOR_FORWARD_STEPS = 6
ANCHOR_SHIFT_HOURS = 6.0
WINDOW_SIZE = 24
MOMENT_MIN_PERIODS = 4
MOMENT_FEATURES = ("mean", "var", "skew", "kurt", "latest", "delta")

RANDOM_SEED = 42
N_ESTIMATORS = 1000
EARLY_STOPPING_ROUNDS = 100
XGB_N_JOBS = 16
DEFAULT_THRESHOLD = 0.5

MODEL_FILE_NAME = "xgboost_tgt_unexp_death_case11_test.json"
RUN_METADATA_FILE_NAME = "run_metadata.json"
METRICS_FILE_NAME = "metrics.json"
VALIDATION_PREDICTIONS_FILE_NAME = "validation_predictions.csv"

STATIC_CURRENT_COLS = [
    "hours_since_icu_admission",
    "hours_since_hospital_admission",
    "age",
    "gender",
    "admission_type_elective",
    "icu_readmission",
    "service_change",
    "patient_weight",
    "hours_before_icu",
    "surgical_flag",
]

CATEGORICAL_ONEHOT_COLS = ["first_careunit", "cur_service"]

DYNAMIC_ROLLING_COLS = [
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "respiratory_rate",
    "spo2",
    "temperature",
    "map_calculated",
    "hours_since_last_lab",
    "lab_lactate",
    "lab_wbc",
    "lab_creatinine",
    "lab_bilirubin_total",
    "lab_platelet",
    "lab_pao2",
    "lab_paco2",
    "lab_ph",
    "lab_hemoglobin",
    "lab_glucose",
    "lab_potassium",
    "lab_sodium",
    "lab_ica",
    "lab_troponin",
    "lab_bnp",
    "lab_procalcitonin",
    "lab_crp",
    "lab_inr",
    "lab_albumin",
    "lab_bun",
    "lab_alt",
    "lab_ast",
]

EXCEPT_COLS: list[str] = []

CATEGORY_LEVELS = {
    "first_careunit": [
        "Cardiac Vascular Intensive Care Unit (CVICU)",
        "Coronary Care Unit (CCU)",
        "Intensive Care Unit (ICU)",
        "Med/Surg",
        "Medical Intensive Care Unit (MICU)",
        "Medical/Surgical Intensive Care Unit (MICU/SICU)",
        "Medicine",
        "Medicine/Cardiology Intermediate",
        "Neuro Intermediate",
        "Neuro Stepdown",
        "Neuro Surgical Intensive Care Unit (Neuro SICU)",
        "Neurology",
        "PACU",
        "Surgery/Trauma",
        "Surgery/Vascular/Intermediate",
        "Surgical Intensive Care Unit (SICU)",
        "Trauma SICU (TSICU)",
    ],
    "cur_service": [
        "CMED",
        "CSURG",
        "DENT",
        "ENT",
        "GU",
        "GYN",
        "MED",
        "NMED",
        "NSURG",
        "OBS",
        "OMED",
        "ORTHO",
        "PSURG",
        "SURG",
        "TRAUM",
        "TSURG",
        "UNKNOWN",
        "VSURG",
    ],
}

FIXED_XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "n_estimators": N_ESTIMATORS,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_child_weight": 30.0,
    "gamma": 2.0,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_lambda": 10.0,
    "reg_alpha": 1.0,
    "random_state": RANDOM_SEED,
    "n_jobs": XGB_N_JOBS,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone Case11 no-Optuna test.")
    parser.add_argument("--mode", choices=("all", "build", "train", "evaluate"), default="all")
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-pattern", default=CSV_PATTERN)
    parser.add_argument("--split", choices=("both", "train", "validation"), default="both")
    parser.add_argument("--max-files", type=int, default=1)
    parser.add_argument("--reuse-numpy", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--merge-parts", action="store_true")
    parser.add_argument("--early-stopping-rounds", type=int, default=EARLY_STOPPING_ROUNDS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--xgb-n-jobs", type=int, default=XGB_N_JOBS)
    return parser.parse_args()


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_timed_step(desc: str, fn, *args, **kwargs):
    start = perf_counter()
    result = fn(*args, **kwargs)
    print(f"[done] {desc}: {perf_counter() - start:.1f}s")
    return result


def case_definition(output_dir: Path) -> dict[str, Any]:
    return {
        "case_name": CASE_NAME,
        "output_dir": str(output_dir),
        "target_col": TARGET_COL,
        "source_target_col": SOURCE_TARGET_COL,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "input_window": INPUT_WINDOW,
        "effective_window": EFFECTIVE_WINDOW,
        "window_size": WINDOW_SIZE,
        "moment_min_periods": MOMENT_MIN_PERIODS,
        "moment_features": list(MOMENT_FEATURES),
        "anchor_forward_steps": ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": ANCHOR_SHIFT_HOURS,
        "static_current_cols": STATIC_CURRENT_COLS,
        "dynamic_rolling_cols": DYNAMIC_ROLLING_COLS,
        "categorical_onehot_cols": CATEGORICAL_ONEHOT_COLS,
        "except_cols": EXCEPT_COLS,
        "category_levels": CATEGORY_LEVELS,
        "optuna_used": False,
    }


def feature_policy_hash(output_dir: Path) -> str:
    encoded = json.dumps(case_definition(output_dir), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def metadata_path(output_dir: Path, split_name: str) -> Path:
    return output_dir / ARTIFACT_DIR_NAME / split_name / f"{split_name}_case11_test_metadata.json"


def required_columns() -> list[str]:
    cols = [
        GROUP_COL,
        WINDOW_START_COL,
        TIME_COL,
        SOURCE_TARGET_COL,
        *STATIC_CURRENT_COLS,
        *CATEGORICAL_ONEHOT_COLS,
        *DYNAMIC_ROLLING_COLS,
    ]
    return list(dict.fromkeys(cols))


def model_input_columns() -> set[str]:
    return set(STATIC_CURRENT_COLS) | set(CATEGORICAL_ONEHOT_COLS) | set(DYNAMIC_ROLLING_COLS)


def protected_non_feature_columns() -> set[str]:
    return {GROUP_COL, WINDOW_START_COL, TIME_COL, SOURCE_TARGET_COL}


def infer_except_cols(columns: list[str]) -> list[str]:
    allowed = model_input_columns() | protected_non_feature_columns()
    return sorted(col for col in columns if col not in allowed)


def validate_required_columns(csv_path: Path) -> list[str]:
    columns = pd.read_csv(csv_path, nrows=0).columns.tolist()
    missing = sorted(set(required_columns()) - set(columns))
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")
    return columns


def list_csv_files(data_dir: Path, pattern: str, max_files: int | None) -> list[Path]:
    files = sorted(data_dir.glob(pattern))
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No CSV files found: {data_dir}/{pattern}")
    return files


def validate_stay_ids_do_not_cross_files(csv_files: list[Path]) -> dict[str, Any]:
    owner_by_stay: dict[int, str] = {}
    total_rows = 0
    for csv_path in csv_files:
        ids = pd.read_csv(csv_path, usecols=[GROUP_COL], low_memory=False)[GROUP_COL]
        total_rows += int(len(ids))
        for stay_id in pd.unique(ids.dropna()):
            key = int(stay_id)
            previous = owner_by_stay.get(key)
            if previous is not None and previous != csv_path.name:
                raise ValueError(
                    f"stay_id crosses files: {key}, {previous}, {csv_path.name}"
                )
            owner_by_stay[key] = csv_path.name
    return {"total_rows": total_rows, "unique_stay_count": len(owner_by_stay)}


def dynamic_feature_names() -> list[str]:
    return [
        f"{col}_{moment}_24h"
        for col in DYNAMIC_ROLLING_COLS
        for moment in MOMENT_FEATURES
    ]


def static_feature_names() -> list[str]:
    return [f"{col}_current" for col in STATIC_CURRENT_COLS]


def categorical_feature_names() -> list[str]:
    names = []
    for col in CATEGORICAL_ONEHOT_COLS:
        for level in CATEGORY_LEVELS[col]:
            names.append(f"{col}__{level}")
    return names


def feature_names() -> list[str]:
    return dynamic_feature_names() + static_feature_names() + categorical_feature_names()


# 라벨 생성: 같은 stay의 정확히 t+6h row에 있는 source target을 y로 사용한다.
def build_tplus6_target(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    source_target = pd.to_numeric(df[SOURCE_TARGET_COL], errors="coerce")
    groups = pd.to_numeric(df[GROUP_COL], errors="raise")
    times = pd.to_datetime(df[TIME_COL], errors="raise")
    y = np.zeros(len(df), dtype=np.int8)
    keep_mask = np.zeros(len(df), dtype=bool)
    dropped_rows_without_anchor = 0
    dropped_rows_time_mismatch = 0
    dropped_rows_missing_anchor_target = 0
    positive_rows = 0

    row_positions = pd.Series(np.arange(len(df), dtype=np.int64), index=df.index)
    for _, group_index in row_positions.groupby(groups, sort=False):
        positions = group_index.to_numpy(dtype=np.int64)
        if len(positions) <= ANCHOR_FORWARD_STEPS:
            dropped_rows_without_anchor += len(positions)
            continue
        current_positions = positions[:-ANCHOR_FORWARD_STEPS]
        anchor_positions = positions[ANCHOR_FORWARD_STEPS:]
        hour_deltas = (
            times.iloc[anchor_positions].to_numpy()
            - times.iloc[current_positions].to_numpy()
        ) / np.timedelta64(1, "h")
        exact_anchor_mask = np.isclose(hour_deltas.astype(float), ANCHOR_SHIFT_HOURS)
        matched_current_positions = current_positions[exact_anchor_mask]
        matched_anchor_positions = anchor_positions[exact_anchor_mask]
        anchor_targets = source_target.iloc[matched_anchor_positions].to_numpy()
        valid_target_mask = ~pd.isna(anchor_targets)
        valid_current_positions = matched_current_positions[valid_target_mask]
        valid_anchor_targets = anchor_targets[valid_target_mask]
        invalid_mask = ~np.isin(valid_anchor_targets, [0, 1])
        if invalid_mask.any():
            invalid_values = sorted(set(valid_anchor_targets[invalid_mask].tolist()))
            raise ValueError(f"{SOURCE_TARGET_COL} must be binary: {invalid_values[:10]}")
        y_values = valid_anchor_targets.astype(np.int8)
        keep_mask[valid_current_positions] = True
        y[valid_current_positions] = y_values
        positive_rows += int(y_values.sum())
        dropped_rows_time_mismatch += int((~exact_anchor_mask).sum())
        dropped_rows_missing_anchor_target += int((~valid_target_mask).sum())
        dropped_rows_without_anchor += ANCHOR_FORWARD_STEPS

    stats = {
        "source_target_col": SOURCE_TARGET_COL,
        "target_col": TARGET_COL,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "input_window": INPUT_WINDOW,
        "effective_window": EFFECTIVE_WINDOW,
        "anchor_forward_steps": ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": ANCHOR_SHIFT_HOURS,
        "input_output_alignment": f"X(t) -> {SOURCE_TARGET_COL}(t+6h)",
        "label_formula": "y(t) = source target row at same stay and window_end = t + 6h",
        "kept_rows": int(keep_mask.sum()),
        "dropped_rows_without_anchor": int(dropped_rows_without_anchor),
        "dropped_rows_time_mismatch": int(dropped_rows_time_mismatch),
        "dropped_rows_missing_anchor_target": int(dropped_rows_missing_anchor_target),
        "positive_rows_after_filter": int(positive_rows),
    }
    return y, keep_mask, stats


def build_rolling_moment_features(values: pd.DataFrame) -> np.ndarray:
    numeric = values.apply(pd.to_numeric, errors="coerce").astype(np.float32)
    rolling_any = numeric.rolling(window=WINDOW_SIZE, min_periods=1)
    arrays: dict[str, np.ndarray] = {
        "mean": rolling_any.mean().to_numpy(dtype=np.float32),
        "var": rolling_any.var(ddof=0).to_numpy(dtype=np.float32),
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        rolling_moment = numeric.rolling(window=WINDOW_SIZE, min_periods=MOMENT_MIN_PERIODS)
        arrays["skew"] = rolling_moment.skew().to_numpy(dtype=np.float32)
        arrays["kurt"] = rolling_moment.kurt().to_numpy(dtype=np.float32)
    latest = numeric.to_numpy(dtype=np.float32)
    arrays["latest"] = latest
    earliest_positions = np.maximum(np.arange(len(numeric)) - WINDOW_SIZE + 1, 0)
    arrays["delta"] = latest - latest[earliest_positions]
    stacked = np.empty((len(numeric), numeric.shape[1] * len(MOMENT_FEATURES)), dtype=np.float32)
    for moment_idx, moment in enumerate(MOMENT_FEATURES):
        stacked[:, moment_idx :: len(MOMENT_FEATURES)] = arrays[moment]
    return stacked


def build_dynamic_matrix(df: pd.DataFrame) -> np.ndarray:
    X_dynamic = np.empty(
        (len(df), len(DYNAMIC_ROLLING_COLS) * len(MOMENT_FEATURES)),
        dtype=np.float32,
    )
    for _, group in df.groupby(GROUP_COL, sort=False):
        X_dynamic[group.index.to_numpy(dtype=np.int64)] = build_rolling_moment_features(
            group[DYNAMIC_ROLLING_COLS]
        )
    return X_dynamic


def build_static_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[STATIC_CURRENT_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)


def build_categorical_matrix(df: pd.DataFrame) -> np.ndarray:
    X_cat = np.zeros(
        (len(df), sum(len(CATEGORY_LEVELS[col]) for col in CATEGORICAL_ONEHOT_COLS)),
        dtype=np.float32,
    )
    offset = 0
    for col in CATEGORICAL_ONEHOT_COLS:
        values = df[col].astype("object").astype(str)
        for idx, level in enumerate(CATEGORY_LEVELS[col]):
            X_cat[:, offset + idx] = (values == level).to_numpy(dtype=np.float32)
        offset += len(CATEGORY_LEVELS[col])
    return X_cat


def merge_npy_parts(part_metadata: list[dict[str, Any]], output_dir: Path, feature_count: int) -> dict[str, Any]:
    total_rows = int(sum(int(item["rows"]) for item in part_metadata))
    paths = {
        "X": output_dir / "X.npy",
        "y": output_dir / "y.npy",
        "groups": output_dir / "groups.npy",
    }
    X_final = np.lib.format.open_memmap(paths["X"], mode="w+", dtype=np.float32, shape=(total_rows, feature_count))
    y_final = np.lib.format.open_memmap(paths["y"], mode="w+", dtype=np.int8, shape=(total_rows,))
    groups_final = np.lib.format.open_memmap(paths["groups"], mode="w+", dtype=np.int64, shape=(total_rows,))
    cursor = 0
    for item in part_metadata:
        X_part = np.load(item["x_path"], mmap_mode="r")
        y_part = np.load(item["y_path"], mmap_mode="r")
        groups_part = np.load(item["groups_path"], mmap_mode="r")
        next_cursor = cursor + len(y_part)
        X_final[cursor:next_cursor] = X_part
        y_final[cursor:next_cursor] = y_part
        groups_final[cursor:next_cursor] = groups_part
        cursor = next_cursor
    X_final.flush()
    y_final.flush()
    groups_final.flush()
    return {
        "X": str(paths["X"]),
        "y": str(paths["y"]),
        "groups": str(paths["groups"]),
        "rows": total_rows,
        "features": feature_count,
    }


class Case11TestDatasetBuilder:
    def __init__(
        self,
        *,
        output_dir: Path,
        except_cols: list[str],
    ) -> None:
        self.output_dir = output_dir
        self.except_cols = except_cols
        self.feature_names = feature_names()
        self.part_metadata: list[dict[str, Any]] = []

    def process_csv_files(self, csv_files: list[Path]) -> None:
        for part_idx, csv_path in enumerate(csv_files, start=1):
            self.part_metadata.append(self.process_one_file(csv_path, part_idx))

    def process_one_file(self, csv_path: Path, part_idx: int) -> dict[str, Any]:
        print(f"[{part_idx:03d}] load {csv_path}")
        columns = validate_required_columns(csv_path)
        file_except_cols = infer_except_cols(columns)
        if file_except_cols != self.except_cols:
            raise ValueError(f"EXCEPT_COLS mismatch in {csv_path}")
        df = pd.read_csv(csv_path, usecols=required_columns(), low_memory=False)
        df[WINDOW_START_COL] = pd.to_datetime(df[WINDOW_START_COL], errors="raise")
        df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="raise")
        df = df.sort_values([GROUP_COL, TIME_COL], kind="mergesort").reset_index(drop=True)
        y_full, keep_mask, label_stats = build_tplus6_target(df)
        X = np.hstack(
            [build_dynamic_matrix(df), build_static_matrix(df), build_categorical_matrix(df)]
        ).astype(np.float32, copy=False)
        groups = pd.to_numeric(df[GROUP_COL], errors="raise").astype(np.int64).to_numpy()
        X = X[keep_mask]
        y = y_full[keep_mask]
        groups = groups[keep_mask]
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
            "source_rows": int(len(df)),
            "rows": int(len(y)),
            "positive_rows": int((y == 1).sum()),
            "negative_rows": int((y == 0).sum()),
            "excluded_rows": int((~keep_mask).sum()),
            **label_stats,
            "x_path": str(x_path),
            "y_path": str(y_path),
            "groups_path": str(groups_path),
        }

    def metadata(self, merged: dict[str, Any] | None, output_dir: Path) -> dict[str, Any]:
        rows = int(sum(int(item["rows"]) for item in self.part_metadata))
        positives = int(sum(int(item["positive_rows"]) for item in self.part_metadata))
        return {
            "case": CASE_NAME,
            "case_definition": case_definition(output_dir),
            "feature_policy_hash": feature_policy_hash(output_dir),
            "target_col": TARGET_COL,
            "source_target_col": SOURCE_TARGET_COL,
            "input_dataset_mode": "case11_test_allowlist_rolling24h_current_onehot",
            "artifact_format": "part_numpy" if merged is None else "part_numpy_with_merged_numpy",
            "feature_names": self.feature_names,
            "dynamic_rolling_feature_names": dynamic_feature_names(),
            "static_current_feature_names": static_feature_names(),
            "categorical_onehot_feature_names": categorical_feature_names(),
            "static_current_cols": STATIC_CURRENT_COLS,
            "dynamic_rolling_cols": DYNAMIC_ROLLING_COLS,
            "categorical_onehot_cols": CATEGORICAL_ONEHOT_COLS,
            "except_cols": self.except_cols,
            "category_levels": CATEGORY_LEVELS,
            "part_metadata": self.part_metadata,
            "label_transform_metadata": {
                "label_mode": LABEL_MODE,
                "target_definition_version": TARGET_DEFINITION_VERSION,
                "effective_window": EFFECTIVE_WINDOW,
                "positive_rows_after_filter": positives,
            },
            "merged": merged,
            "rows": rows,
            "features": len(self.feature_names),
            "positive_rows": positives,
            "negative_rows": int(rows - positives),
        }


def build_or_load_split(
    *,
    split_name: str,
    data_dir: Path,
    output_dir: Path,
    csv_pattern: str,
    max_files: int | None,
    reuse_numpy: bool,
    overwrite: bool,
    merge_parts: bool,
) -> dict[str, Any]:
    split_output_dir = output_dir / ARTIFACT_DIR_NAME / split_name
    meta_path = metadata_path(output_dir, split_name)
    if meta_path.exists():
        metadata = load_json(meta_path)
        if reuse_numpy:
            return metadata
        if not overwrite:
            raise FileExistsError(f"Existing metadata found: {meta_path}")
        if split_output_dir.exists():
            shutil.rmtree(split_output_dir)
    csv_files = run_timed_step("list csv files", list_csv_files, data_dir, csv_pattern, max_files)
    first_columns = validate_required_columns(csv_files[0])
    except_cols = infer_except_cols(first_columns)
    stay_file_stats = run_timed_step(
        "validate stay_id ownership",
        validate_stay_ids_do_not_cross_files,
        csv_files,
    )
    split_output_dir.mkdir(parents=True, exist_ok=True)
    builder = Case11TestDatasetBuilder(output_dir=split_output_dir, except_cols=except_cols)
    run_timed_step("build numpy parts", builder.process_csv_files, csv_files)
    merged = None
    if merge_parts:
        merged = run_timed_step(
            "merge numpy parts",
            merge_npy_parts,
            builder.part_metadata,
            split_output_dir,
            len(builder.feature_names),
        )
    metadata = {
        "split": split_name,
        "data_dir": str(data_dir),
        "csv_pattern": csv_pattern,
        "file_count": len(csv_files),
        "csv_files": [str(path) for path in csv_files],
        "stay_file_validation": stay_file_stats,
        "merge_parts": bool(merge_parts),
        **builder.metadata(merged, output_dir),
    }
    write_json(meta_path, metadata)
    return metadata


def print_summary(metadata: dict[str, Any]) -> None:
    print(
        json.dumps(
            {
                "case": CASE_NAME,
                "split": metadata["split"],
                "rows": metadata["rows"],
                "positive_rows": metadata["positive_rows"],
                "negative_rows": metadata["negative_rows"],
                "feature_count": metadata["features"],
                "artifact_format": metadata["artifact_format"],
                "part_count": len(metadata.get("part_metadata", [])),
                "merged_artifact": metadata.get("merged") is not None,
                "feature_policy_hash": metadata["feature_policy_hash"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )

# TODO: 디버그 break point
def load_split_arrays(output_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    metadata = load_json(metadata_path(output_dir, split_name))
    if metadata.get("merged") is not None:
        merged = metadata["merged"]
        return (
            np.load(merged["X"], mmap_mode="r"),
            np.load(merged["y"], mmap_mode="r"),
            np.load(merged["groups"], mmap_mode="r"),
        )
    parts = metadata["part_metadata"]
    return (
        np.concatenate([np.load(item["x_path"], mmap_mode="r") for item in parts], axis=0),
        np.concatenate([np.load(item["y_path"], mmap_mode="r") for item in parts], axis=0),
        np.concatenate([np.load(item["groups_path"], mmap_mode="r") for item in parts], axis=0),
    )


def load_train_validation_data(
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_metadata = load_json(metadata_path(output_dir, "train"))
    validation_metadata = load_json(metadata_path(output_dir, "validation"))
    if train_metadata["feature_names"] != validation_metadata["feature_names"]:
        raise ValueError("Train/validation feature mismatch.")
    X_train, y_train, train_groups = load_split_arrays(output_dir, "train")
    X_validation, y_validation, validation_groups = load_split_arrays(output_dir, "validation")
    return (
        train_metadata,
        validation_metadata,
        X_train,
        y_train,
        train_groups,
        X_validation,
        y_validation,
        validation_groups,
    )


def ensure_training_dependencies() -> None:
    missing = []
    if XGBClassifier is None:
        missing.append("xgboost")
    if average_precision_score is None:
        missing.append("scikit-learn")
    if missing:
        raise ImportError(f"Missing training dependencies: {', '.join(missing)}")


def compute_scale_pos_weight(y: np.ndarray) -> float:
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    if positives == 0:
        raise ValueError("No positive train rows.")
    return float(negatives / positives)


def build_classifier(params: dict[str, Any], early_stopping_rounds: int):
    if XGBClassifier is None:
        raise ImportError("xgboost is not installed.")
    return XGBClassifier(**params, early_stopping_rounds=early_stopping_rounds)


def predict_probability(model, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError(f"Expected binary predict_proba, got {proba.shape}")
    return np.asarray(proba[:, 1], dtype=float)


def binary_predictions(probability: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(probability) >= threshold).astype(np.int8)


def evaluate_binary(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = binary_predictions(probability, threshold)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    auroc = None if len(np.unique(y_true)) < 2 else float(roc_auc_score(y_true, probability))
    auprc = None if int(np.sum(y_true == 1)) == 0 else float(average_precision_score(y_true, probability))
    return {
        "threshold": float(threshold),
        "auroc": auroc,
        "auprc": auprc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "alert_rate": float(np.mean(y_pred == 1)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def save_validation_predictions(
    output_dir: Path,
    groups: np.ndarray,
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> Path:
    path = output_dir / VALIDATION_PREDICTIONS_FILE_NAME
    pd.DataFrame(
        {
            GROUP_COL: groups.astype(np.int64),
            "y_true": y_true.astype(np.int8),
            "y_probability": probability.astype(float),
            "y_pred": binary_predictions(probability, threshold),
        }
    ).to_csv(path, index=False)
    return path


def train_without_optuna(args: argparse.Namespace) -> dict[str, Any]:
    ensure_training_dependencies()
    model_dir = args.output_dir / MODEL_DIR_NAME
    model_dir.mkdir(parents=True, exist_ok=True)
    (
        train_metadata,
        validation_metadata,
        X_train,
        y_train,
        _train_groups,
        X_validation,
        y_validation,
        validation_groups,
    ) = load_train_validation_data(args.output_dir)
    scale_pos_weight = compute_scale_pos_weight(y_train)
    params = {
        **FIXED_XGB_PARAMS,
        "scale_pos_weight": scale_pos_weight,
        "n_jobs": args.xgb_n_jobs,
    }
    model = build_classifier(params, args.early_stopping_rounds)
    model.fit(
        X_train,
        y_train.astype(int),
        eval_set=[(X_validation, y_validation.astype(int))],
        verbose=True,
    )
    probability = predict_probability(model, X_validation)
    metrics = {"validation": evaluate_binary(y_validation, probability, args.threshold)}
    prediction_path = save_validation_predictions(
        model_dir,
        validation_groups,
        y_validation,
        probability,
        args.threshold,
    )
    model_path = model_dir / MODEL_FILE_NAME
    model.save_model(model_path)
    run_metadata = {
        "case_name": CASE_NAME,
        "optuna_used": False,
        "model_type": "XGBClassifier",
        "target_col": TARGET_COL,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "train_rows": int(train_metadata["rows"]),
        "validation_rows": int(validation_metadata["rows"]),
        "train_positive_rows": int(train_metadata["positive_rows"]),
        "validation_positive_rows": int(validation_metadata["positive_rows"]),
        "feature_count": int(train_metadata["features"]),
        "scale_pos_weight": float(scale_pos_weight),
        "selected_xgb_params": params,
        "early_stopping_rounds": int(args.early_stopping_rounds),
        "threshold": float(args.threshold),
        "model_json": str(model_path),
        "validation_predictions": str(prediction_path),
    }
    write_json(model_dir / METRICS_FILE_NAME, metrics)
    write_json(model_dir / RUN_METADATA_FILE_NAME, run_metadata)
    print(json.dumps(run_metadata, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return run_metadata


def evaluate_existing_model(args: argparse.Namespace) -> dict[str, Any]:
    ensure_training_dependencies()
    model_dir = args.output_dir / MODEL_DIR_NAME
    model_path = model_dir / MODEL_FILE_NAME
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    X_validation, y_validation, validation_groups = load_split_arrays(args.output_dir, "validation")
    model = XGBClassifier()
    model.load_model(model_path)
    probability = predict_probability(model, X_validation)
    metrics = {"validation": evaluate_binary(y_validation, probability, args.threshold)}
    prediction_path = save_validation_predictions(
        model_dir,
        validation_groups,
        y_validation,
        probability,
        args.threshold,
    )
    result = {
        "case_name": CASE_NAME,
        "optuna_used": False,
        "model_json": str(model_path),
        "validation_predictions": str(prediction_path),
        "metrics": metrics,
    }
    write_json(model_dir / METRICS_FILE_NAME, metrics)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def build_requested_splits(args: argparse.Namespace) -> None:
    split_specs = []
    if args.split in ("both", "train"):
        split_specs.append(("train", args.train_dir))
    if args.split in ("both", "validation"):
        split_specs.append(("validation", args.validation_dir))
    for split_name, data_dir in split_specs:
        metadata = build_or_load_split(
            split_name=split_name,
            data_dir=data_dir,
            output_dir=args.output_dir,
            csv_pattern=args.csv_pattern,
            max_files=args.max_files,
            reuse_numpy=args.reuse_numpy,
            overwrite=args.overwrite,
            merge_parts=args.merge_parts,
        )
        print_summary(metadata)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("all", "build"):
        build_requested_splits(args)
        if args.mode == "build":
            return
    if args.mode in ("all", "train"):
        train_without_optuna(args)
    elif args.mode == "evaluate":
        evaluate_existing_model(args)


if __name__ == "__main__":
    main()
