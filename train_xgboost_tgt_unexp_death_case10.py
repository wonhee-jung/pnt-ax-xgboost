#!/usr/bin/env python3
"""
Standalone Case10 training script.

Definition:
  X(t): rolling 24h input ending at current row t
  y(t): tgt_unexp_death from the same stay exactly 6 hours later

Because tgt_unexp_death is itself a 24h death-window target, this means:
  X(t) -> tgt_unexp_death(t+6h)
       -> death in (t+6h, t+30h]

This file intentionally keeps the Case10 label, feature, dataset, training, and
metadata logic in one place instead of reusing previous experiment scripts.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import sys
import warnings
from contextlib import contextmanager
from enum import IntEnum
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import DMatrix, XGBClassifier

try:
    import optuna
except ImportError:
    optuna = None


N_TRIALS: int | str = 5

SEED = 42
CSV_PATTERN = "v17_part_*.csv"
TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
OUTPUT_DIR = Path("outputs/outputs_xgboost_tgt_unexp_death_case10_xgbclassifier_tplus6_target_row")
ARTIFACT_DIR_NAME = "numpy_dataset"

GROUP_COL = "stay_id"
TIME_COL = "window_end"
SOURCE_TARGET_COL = "tgt_unexp_death"
TARGET_COL = "tgt_unexp_death_tplus6_target_row"
ANCHOR_FORWARD_STEPS = 6
ANCHOR_SHIFT_HOURS = 6.0
SOURCE_TARGET_HORIZON_HOURS = 24.0
EFFECTIVE_DEATH_WINDOW = "(t+6h, t+30h]"
LABEL_MODE = "case10_tplus6_target_row_source_target"
TARGET_DEFINITION_VERSION = 3
DEFAULT_THRESHOLD = 0.5
CLASS_LABELS = [0, 1]
WINDOW_SIZE = 24

ID_AND_TIME_COLS = {
    "stay_id",
    "hadm_id",
    "subject_id",
    "window_start",
    "window_end",
}

STATIC_NUMERIC_COLS = {
    "age",
    "gender",
    "admission_type_elective",
    "hours_before_icu",
    "icu_readmission",
    "active_dx_count",
    "dx_cardiac",
    "dx_respiratory",
    "dx_renal",
    "dx_liver",
    "dx_diabetes",
    "dx_sepsis_history",
    "charlson_comorbidity",
    "surgical_flag",
    "surgery_cardiac",
    "surgery_abdominal",
    "surgery_orthopedic",
    "service_change",
}

STRICT_MASKING_COLS = {
    "procedure_count",
    "fio2",
    "o2_device_category",
    "niv_active",
    "hfnc_active",
    "ventilator_mode",
    "lab_order_frequency_24h",
    "baseline_creatinine",
    "vaso_norepinephrine_rate",
    "vaso_vasopressin_rate",
    "vaso_epinephrine_rate",
    "vaso_dopamine_rate",
    "vaso_dobutamine_rate",
    "vaso_phenylephrine_rate",
    "vasopressor_count",
    "mechanical_ventilation",
    "vasopressor_rate_change_4h",
    "vasopressor_rate_change_2h",
    "vasopressor_escalating",
    "vasopressor_weaning",
    "transfusion_recent",
    "vasopressor_fluid_interaction",
    "sofa_respiratory",
    "sofa_coagulation",
    "sofa_liver",
    "sofa_cardiovascular",
    "sofa_cns",
    "sofa_renal",
    "sofa_total",
    "sofa_delta",
    "fio2_change_4h",
    "fio2_escalating",
    "map_vasopressor_efficiency",
    "map_response_to_vasopressor_4h",
    "spo2_fio2_efficiency",
    "treatment_intensity_score",
    "total_active_infusions",
    "renal_support_dependency",
    "o2_escalation",
    "o2_support_level",
    "cv_map_low",
    "cv_map_sustained",
    "resp_spo2_low",
    "resp_fio2_escalating",
    "resp_high_o2_support",
    "ren_oliguria",
    "ren_aki_stage",
    "ren_aki_progression",
    "global_sofa_moderate",
    "global_gcs_low",
    "global_map_low",
    "global_sofa_high",
    "global_lactate_high",
    "global_mv_vaso",
    "global_sofa_critical",
    "global_map_vaso_critical",
    "domains_grade2_plus",
    "cur_rg_cns",
    "cur_rg_coag",
    "cur_rg_cv",
    "cur_rg_liver",
    "cur_rg_ren",
    "cur_rg_resp",
    "censoring_type",
    "tgt_ews",
    "tgt_fut_arr",
    "tgt_fut_crit_event",
    "tgt_fut_crrt",
    "tgt_fut_death",
    "tgt_fut_intub",
    "tgt_fut_lethal_arr",
    "tgt_fut_rg_clinical",
    "tgt_fut_rg_cns",
    "tgt_fut_rg_coag",
    "tgt_fut_rg_cv",
    "tgt_fut_rg_liver",
    "tgt_fut_rg_organ",
    "tgt_fut_rg_ren",
    "tgt_fut_rg_resp",
    "tgt_fut_vaso",
    "tgt_fut_vaso_esc",
    "tgt_sepsis",
    "tgt_unexp_death",
    "ref_tte_ad",
    "ref_tte_ce",
    "ref_tte_crrt",
    "ref_tte_death",
    "ref_tte_ews",
    "ref_tte_intub",
    "ref_tte_lethal_arr",
    "ref_tte_sepsis",
    "ref_tte_sofa_rise",
    "ref_tte_vaso",
    "ref_tte_vaso_esc",
    "ref_urg_ad",
    "ref_urg_ce",
    "ref_urg_death",
    "ref_urg_intub",
    "ref_urg_sofa_rise",
    "ref_urg_vaso",
}

CASE10_EXCLUDED_PROXY_COLS = {
    "cur_sofa_cv",
    "cur_sofa_resp",
    "cur_sofa_ren",
    "cur_sofa_liver",
    "cur_sofa_coag",
    "cur_sofa_cns",
    "cur_sofa_total",
    "news2_score",
    "qsofa",
}


class MomentFeature(IntEnum):
    MEAN = 0
    VAR = 1
    SKEW = 2
    KURT = 3
    LATEST = 4
    DELTA = 5


DEFAULT_MOMENT_FEATURES = tuple(MomentFeature)


class TeeStream:
    def __init__(self, stream, log_file) -> None:
        self.stream = stream
        self.log_file = log_file

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", "utf-8")

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.log_file.write(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return self.stream.isatty()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train standalone Case10 XGBClassifier for tgt_unexp_death(t+6h)."
    )
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-pattern", default=CSV_PATTERN)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--moment-min-periods", type=int, default=4)
    parser.add_argument("--moment-features", default="mean,var,skew,kurt,latest,delta")
    parser.add_argument("--delete-numpy-parts", action="store_true")
    parser.add_argument("--max-train-files", type=int, default=None)
    parser.add_argument("--max-validation-files", type=int, default=None)
    parser.add_argument("--all-files", action="store_true")
    parser.add_argument("--reuse-numpy", action="store_true")
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Load saved joblib + validation NumPy artifacts and regenerate metrics/plots.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional saved joblib path for --evaluate-only / --shap.",
    )
    parser.add_argument(
        "--shap",
        action="store_true",
        help=(
            "Load saved joblib + validation features and write XGBoost built-in "
            "TreeSHAP (pred_contribs) contribution CSV/plots. No retraining."
        ),
    )
    parser.add_argument(
        "--shap-sample-size",
        type=int,
        default=20000,
        help="Validation rows sampled for global SHAP. Use 0 or negative for all rows.",
    )
    parser.add_argument(
        "--shap-max-windows-per-group",
        type=int,
        default=100,
        help=(
            "Representative rows per outcome group (correct/error x class0/1) for "
            "individual SHAP plots. At most one window per stay_id."
        ),
    )
    parser.add_argument(
        "--shap-max-heatmap-stays",
        type=int,
        default=40,
        help="Maximum stay_id columns to include in the by-stay SHAP heatmap.",
    )
    parser.add_argument(
        "--shap-top-n",
        type=int,
        default=20,
        help="Number of highest mean|contribution| features in global SHAP plots.",
    )
    parser.add_argument(
        "--shap-bottom-n",
        type=int,
        default=20,
        help="Number of lowest mean|contribution| features in global SHAP plots.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-estimators", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.100)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-child-weight", type=float, default=36.48411770751211)
    parser.add_argument("--gamma", type=float, default=4.0)
    parser.add_argument("--subsample", type=float, default=0.7964990280935975)
    parser.add_argument("--colsample-bytree", type=float, default=0.6032491132471975)
    parser.add_argument("--reg-lambda", type=float, default=14.188343661095114)
    parser.add_argument("--reg-alpha", type=float, default=4.062017388531853)
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--threshold-trials", type=int, default=1001)
    parser.add_argument("--recall-target", type=float, default=0.80)
    parser.add_argument("--use-optuna", action="store_true")
    parser.add_argument("--optuna-trials", type=int, default=30)
    parser.add_argument("--optuna-timeout", type=int, default=None)
    parser.add_argument(
        "--optuna-study-name",
        default="case10_tgt_unexp_death_xgbclassifier_tplus6_target_row",
    )
    parser.add_argument("--optuna-metric", default="auprc", choices=["auprc", "roc_auc"])
    return parser.parse_args()


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def setup_run_logging(output_dir: Path, args: argparse.Namespace) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training.log"
    log_file = log_path.open("a", encoding="utf-8", buffering=1)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = TeeStream(original_stdout, log_file)
    sys.stderr = TeeStream(original_stderr, log_file)

    def close_log_file() -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()

    atexit.register(close_log_file)
    safe_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    print("\n" + "=" * 80)
    print(f"[log] file: {log_path}")
    print(json.dumps({"args": safe_args}, ensure_ascii=False, indent=2))
    return log_path


def prepare_matplotlib() -> None:
    matplotlib_config_dir = Path("/tmp/matplotlib-xgboost")
    matplotlib_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config_dir))


@contextmanager
def timed_step(name: str):
    start = perf_counter()
    print(f"[start] {name}")
    try:
        yield
    finally:
        print(f"[done] {name}: {perf_counter() - start:.1f}s")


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


def list_csv_files(data_dir: Path, pattern: str, max_files: int | None) -> list[Path]:
    files = sorted(data_dir.glob(pattern))
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No CSV files found: {data_dir}/{pattern}")
    return files


def parse_moment_features(value: str) -> tuple[MomentFeature, ...]:
    valid = {item.name.lower(): item for item in MomentFeature}
    parsed = []
    for raw_name in value.split(","):
        name = raw_name.strip().lower()
        if not name:
            continue
        if name not in valid:
            raise ValueError(f"Unknown moment feature '{raw_name}'. Valid: {sorted(valid)}")
        parsed.append(valid[name])
    if not parsed:
        raise ValueError("At least one moment feature is required.")
    return tuple(parsed)


def excluded_columns(columns: list[str]) -> set[str]:
    excluded = set(ID_AND_TIME_COLS)
    excluded |= STRICT_MASKING_COLS
    excluded |= CASE10_EXCLUDED_PROXY_COLS
    excluded |= {col for col in columns if col.startswith("tgt_")}
    excluded |= {col for col in columns if col.startswith("ref_")}
    excluded |= {col for col in columns if col.startswith("cur_rg_")}
    excluded |= {col for col in columns if col.startswith("cur_sofa_")}
    excluded.add("censoring_type")
    return excluded


def infer_feature_columns(first_csv: Path) -> tuple[list[str], list[str], list[str]]:
    sample = pd.read_csv(first_csv, nrows=5000, low_memory=False)
    columns = sample.columns.tolist()
    required = {GROUP_COL, TIME_COL, SOURCE_TARGET_COL}
    missing = sorted(required - set(columns))
    if missing:
        raise ValueError(f"Missing required columns in {first_csv}: {missing}")

    excluded = excluded_columns(columns)
    numeric_candidates = []
    for col in columns:
        if col in excluded:
            continue
        converted = pd.to_numeric(sample[col], errors="coerce")
        if converted.notna().sum() > 0:
            numeric_candidates.append(col)

    static_cols = [
        col for col in columns if col in STATIC_NUMERIC_COLS and col in numeric_candidates
    ]
    dynamic_cols = [col for col in numeric_candidates if col not in static_cols]
    usecols = [GROUP_COL, TIME_COL, SOURCE_TARGET_COL] + static_cols + dynamic_cols
    return static_cols, dynamic_cols, usecols


def moment_feature_names(
    static_cols: list[str],
    dynamic_cols: list[str],
    moment_features: tuple[MomentFeature, ...],
) -> list[str]:
    feature_names = []
    for col in dynamic_cols:
        for moment in moment_features:
            feature_names.append(f"{col}_{moment.name.lower()}_24h")
    for col in static_cols:
        feature_names.append(f"{col}_first")
    return feature_names


def build_rolling_moment_features(
    values: pd.DataFrame,
    window_size: int,
    *,
    moment_min_periods: int,
    moment_features: tuple[MomentFeature, ...],
    float_dtype=np.float32,
) -> np.ndarray:
    numeric = values.apply(pd.to_numeric, errors="coerce").astype(float_dtype)
    rolling_any = numeric.rolling(window=window_size, min_periods=1)
    arrays: dict[MomentFeature, np.ndarray] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        if MomentFeature.MEAN in moment_features:
            arrays[MomentFeature.MEAN] = rolling_any.mean().to_numpy(dtype=float_dtype)
        if MomentFeature.VAR in moment_features:
            arrays[MomentFeature.VAR] = rolling_any.var(ddof=0).to_numpy(dtype=float_dtype)
        if MomentFeature.SKEW in moment_features or MomentFeature.KURT in moment_features:
            rolling_moment = numeric.rolling(window=window_size, min_periods=moment_min_periods)
            if MomentFeature.SKEW in moment_features:
                arrays[MomentFeature.SKEW] = rolling_moment.skew().to_numpy(dtype=float_dtype)
            if MomentFeature.KURT in moment_features:
                arrays[MomentFeature.KURT] = rolling_moment.kurt().to_numpy(dtype=float_dtype)

    latest = None
    if MomentFeature.LATEST in moment_features or MomentFeature.DELTA in moment_features:
        latest = numeric.to_numpy(dtype=float_dtype)
    if MomentFeature.LATEST in moment_features:
        arrays[MomentFeature.LATEST] = latest
    if MomentFeature.DELTA in moment_features:
        earliest_positions = np.maximum(np.arange(len(numeric)) - window_size + 1, 0)
        arrays[MomentFeature.DELTA] = latest - latest[earliest_positions]

    stacked = np.empty((len(numeric), numeric.shape[1] * len(moment_features)), dtype=float_dtype)
    for moment_idx, moment in enumerate(moment_features):
        stacked[:, moment_idx :: len(moment_features)] = arrays[moment]
    return stacked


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
    anchor_row_count = 0

    row_positions = pd.Series(np.arange(len(df)), index=df.index)
    for _, group_index in row_positions.groupby(groups, sort=False):
        positions = group_index.to_numpy(dtype=int)
        if len(positions) <= ANCHOR_FORWARD_STEPS:
            dropped_rows_without_anchor += len(positions)
            continue

        current_positions = positions[:-ANCHOR_FORWARD_STEPS]
        anchor_positions = positions[ANCHOR_FORWARD_STEPS:]
        hour_deltas = (
            times.iloc[anchor_positions].to_numpy() - times.iloc[current_positions].to_numpy()
        ) / np.timedelta64(1, "h")
        exact_anchor_mask = np.isclose(
            hour_deltas.astype(float),
            ANCHOR_SHIFT_HOURS,
        )

        matched_current_positions = current_positions[exact_anchor_mask]
        matched_anchor_positions = anchor_positions[exact_anchor_mask]
        anchor_targets = source_target.iloc[matched_anchor_positions].to_numpy()
        valid_target_mask = ~pd.isna(anchor_targets)
        valid_current_positions = matched_current_positions[valid_target_mask]
        valid_anchor_targets = anchor_targets[valid_target_mask]

        invalid_mask = ~np.isin(valid_anchor_targets, [0, 1])
        if invalid_mask.any():
            invalid_values = sorted(set(valid_anchor_targets[invalid_mask].tolist()))
            raise ValueError(f"{SOURCE_TARGET_COL} must be binary; found {invalid_values[:10]}")

        keep_mask[valid_current_positions] = True
        positive = valid_anchor_targets.astype(np.int8)
        y[valid_current_positions] = positive

        anchor_row_count += int(len(valid_current_positions))
        positive_rows += int(positive.sum())
        dropped_rows_time_mismatch += int((~exact_anchor_mask).sum())
        dropped_rows_missing_anchor_target += int((~valid_target_mask).sum())
        dropped_rows_without_anchor += ANCHOR_FORWARD_STEPS

    stats = {
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "source_target_col": SOURCE_TARGET_COL,
        "target_col": TARGET_COL,
        "anchor_forward_steps": ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": ANCHOR_SHIFT_HOURS,
        "source_target_horizon_hours": SOURCE_TARGET_HORIZON_HOURS,
        "effective_death_window": EFFECTIVE_DEATH_WINDOW,
        "target_window": f"{SOURCE_TARGET_COL} at t+{ANCHOR_SHIFT_HOURS:g}h target row",
        "input_output_alignment": (
            f"X(t) rolling 24h ending at t -> y = {SOURCE_TARGET_COL}(t+{ANCHOR_SHIFT_HOURS:g}h)"
        ),
        "label_formula": "y(t) = source_target(row at same stay, window_end = t + 6h)",
        "kept_rows": int(keep_mask.sum()),
        "dropped_rows_without_anchor": int(dropped_rows_without_anchor),
        "dropped_rows_time_mismatch": int(dropped_rows_time_mismatch),
        "dropped_rows_missing_anchor_target": int(dropped_rows_missing_anchor_target),
        "anchor_row_count": int(anchor_row_count),
        "positive_rows_after_filter": int(positive_rows),
    }
    return y, keep_mask, stats


class Case10NumpyDatasetBuilder:
    def __init__(
        self,
        *,
        output_dir: Path,
        static_cols: list[str],
        dynamic_cols: list[str],
        usecols: list[str],
        window_size: int,
        moment_min_periods: int,
        moment_features: tuple[MomentFeature, ...],
        delete_parts_after_merge: bool,
    ) -> None:
        self.output_dir = output_dir
        self.static_cols = static_cols
        self.dynamic_cols = dynamic_cols
        self.usecols = usecols
        self.window_size = window_size
        self.moment_min_periods = moment_min_periods
        self.moment_features = moment_features
        self.delete_parts_after_merge = delete_parts_after_merge
        self.feature_names = moment_feature_names(static_cols, dynamic_cols, moment_features)
        self.feature_count = len(self.feature_names)
        self.carry_by_group: dict[int, pd.DataFrame] = {}
        self.static_first_by_group: dict[int, np.ndarray] = {}
        self.part_metadata: list[dict[str, Any]] = []

    def process_csv_files(self, csv_files: list[Path]) -> None:
        for part_idx, csv_path in enumerate(csv_files, start=1):
            self.part_metadata.append(self.process_one_file(csv_path, part_idx))

    def process_one_file(self, csv_path: Path, part_idx: int) -> dict[str, Any]:
        print(f"[{part_idx:03d}] load {csv_path}")
        df = pd.read_csv(csv_path, usecols=self.usecols, low_memory=False)
        df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="raise")
        df = df.sort_values([GROUP_COL, TIME_COL], kind="mergesort").reset_index(drop=True)
        y_full, keep_mask, label_stats = build_tplus6_target(df)

        X = np.empty((len(df), self.feature_count), dtype=np.float32)
        groups_full = pd.to_numeric(df[GROUP_COL], errors="raise").astype(np.int64).to_numpy()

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
                    .to_numpy(dtype=np.float32)
                )

            dynamic_features = build_rolling_moment_features(
                work_group[self.dynamic_cols],
                self.window_size,
                moment_min_periods=self.moment_min_periods,
                moment_features=self.moment_features,
            )
            features_current = dynamic_features[-current_count:]
            row_end = row_start + current_count
            X[row_start:row_end, : features_current.shape[1]] = features_current
            if self.static_cols:
                X[row_start:row_end, features_current.shape[1] :] = (
                    self.static_first_by_group[group_key]
                )
            tail_cols = [GROUP_COL, TIME_COL] + self.dynamic_cols + self.static_cols
            self.carry_by_group[group_key] = work_group[tail_cols].tail(
                self.window_size - 1
            ).copy()
            row_start = row_end

        if row_start != len(df):
            raise RuntimeError(f"Internal row assembly mismatch in {csv_path}")

        X = X[keep_mask]
        y = y_full[keep_mask]
        groups = groups_full[keep_mask]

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
            "excluded_rows": int((~keep_mask).sum()),
            **label_stats,
            "x_path": str(x_path),
            "y_path": str(y_path),
            "groups_path": str(groups_path),
        }

    def merge_parts(self) -> dict[str, Any]:
        total_rows = int(sum(int(item["rows"]) for item in self.part_metadata))
        x_path = self.output_dir / "X.npy"
        y_path = self.output_dir / "y.npy"
        groups_path = self.output_dir / "groups.npy"
        X_final = np.lib.format.open_memmap(
            x_path,
            mode="w+",
            dtype=np.float32,
            shape=(total_rows, self.feature_count),
        )
        y_final = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.int8, shape=(total_rows,))
        groups_final = np.lib.format.open_memmap(
            groups_path,
            mode="w+",
            dtype=np.int64,
            shape=(total_rows,),
        )
        cursor = 0
        for item in self.part_metadata:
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
        if self.delete_parts_after_merge:
            for item in self.part_metadata:
                for key in ("x_path", "y_path", "groups_path"):
                    Path(str(item[key])).unlink(missing_ok=True)
        return {
            "X": str(x_path),
            "y": str(y_path),
            "groups": str(groups_path),
            "rows": total_rows,
            "features": self.feature_count,
        }

    def metadata(self, merged: dict[str, Any]) -> dict[str, Any]:
        label_totals = {
            "label_mode": LABEL_MODE,
            "target_definition_version": TARGET_DEFINITION_VERSION,
            "source_target_col": SOURCE_TARGET_COL,
            "target_col": TARGET_COL,
            "anchor_forward_steps": ANCHOR_FORWARD_STEPS,
            "anchor_shift_hours": ANCHOR_SHIFT_HOURS,
            "source_target_horizon_hours": SOURCE_TARGET_HORIZON_HOURS,
            "effective_death_window": EFFECTIVE_DEATH_WINDOW,
            "target_window": f"{SOURCE_TARGET_COL} at t+{ANCHOR_SHIFT_HOURS:g}h target row",
            "input_output_alignment": (
                f"X(t) rolling 24h ending at t -> y = {SOURCE_TARGET_COL}(t+{ANCHOR_SHIFT_HOURS:g}h)"
            ),
            "label_formula": "y(t) = source_target(row at same stay, window_end = t + 6h)",
            "kept_rows": int(sum(int(item["kept_rows"]) for item in self.part_metadata)),
            "dropped_rows_without_anchor": int(
                sum(int(item["dropped_rows_without_anchor"]) for item in self.part_metadata)
            ),
            "dropped_rows_time_mismatch": int(
                sum(int(item["dropped_rows_time_mismatch"]) for item in self.part_metadata)
            ),
            "dropped_rows_missing_anchor_target": int(
                sum(int(item["dropped_rows_missing_anchor_target"]) for item in self.part_metadata)
            ),
            "anchor_row_count": int(
                sum(int(item["anchor_row_count"]) for item in self.part_metadata)
            ),
            "positive_rows_after_filter": int(
                sum(int(item["positive_rows_after_filter"]) for item in self.part_metadata)
            ),
        }
        positive_rows = int(sum(int(item["positive_rows"]) for item in self.part_metadata))
        excluded_rows = int(sum(int(item["excluded_rows"]) for item in self.part_metadata))
        return {
            "target_col": TARGET_COL,
            "group_col": GROUP_COL,
            "time_col": TIME_COL,
            "window_size": self.window_size,
            "moment_min_periods": self.moment_min_periods,
            "selected_moment_features": [item.name.lower() for item in self.moment_features],
            "feature_names": self.feature_names,
            "static_numeric_columns": self.static_cols,
            "dynamic_numeric_columns": self.dynamic_cols,
            "label_transform_metadata": label_totals,
            "part_metadata": self.part_metadata,
            "merged": merged,
            "positive_rows": positive_rows,
            "negative_rows": int(merged["rows"] - positive_rows),
            "excluded_rows": excluded_rows,
        }


def build_or_load_numpy_dataset(
    *,
    split_name: str,
    csv_files: list[Path],
    output_dir: Path,
    static_cols: list[str],
    dynamic_cols: list[str],
    usecols: list[str],
    window_size: int,
    moment_min_periods: int,
    moment_features: tuple[MomentFeature, ...],
    delete_numpy_parts: bool,
    reuse_numpy: bool,
) -> dict[str, Any]:
    split_output_dir = output_dir / ARTIFACT_DIR_NAME / split_name
    metadata_path = split_output_dir / f"{split_name}_numpy_dataset_metadata.json"
    if reuse_numpy and metadata_path.exists():
        metadata = load_json(metadata_path)
        label_meta = metadata.get("label_transform_metadata") or {}
        if (
            metadata.get("target_col") == TARGET_COL
            and label_meta.get("label_mode") == LABEL_MODE
            and label_meta.get("target_definition_version") == TARGET_DEFINITION_VERSION
        ):
            return metadata
        raise ValueError("Existing Case10 NumPy artifacts do not match this target definition.")

    split_output_dir.mkdir(parents=True, exist_ok=True)
    builder = Case10NumpyDatasetBuilder(
        output_dir=split_output_dir,
        static_cols=static_cols,
        dynamic_cols=dynamic_cols,
        usecols=usecols,
        window_size=window_size,
        moment_min_periods=moment_min_periods,
        moment_features=moment_features,
        delete_parts_after_merge=delete_numpy_parts,
    )
    builder.process_csv_files(csv_files)
    merged = builder.merge_parts()
    metadata = {
        "case": "case10_xgbclassifier_tplus6_target_row_standalone",
        "split": split_name,
        "data_dir": str(csv_files[0].parent) if csv_files else "",
        "csv_pattern": CSV_PATTERN,
        "file_count": len(csv_files),
        "csv_files": [str(path) for path in csv_files],
        "case10_excluded_proxy_columns": sorted(CASE10_EXCLUDED_PROXY_COLS),
        **builder.metadata(merged),
    }
    write_json(metadata_path, metadata)
    return metadata


def load_xy(metadata: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    merged = metadata["merged"]
    return (
        np.load(merged["X"], mmap_mode="r"),
        np.load(merged["y"], mmap_mode="r"),
        np.load(merged["groups"], mmap_mode="r"),
    )


def load_validation_metadata_for_evaluation(output_dir: Path) -> dict[str, Any]:
    metadata_path = output_dir / ARTIFACT_DIR_NAME / "validation" / "validation_numpy_dataset_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Validation NumPy metadata not found: {metadata_path}. "
            "Run dataset generation/training first, or rerun without --evaluate-only."
        )
    metadata = load_json(metadata_path)
    label_meta = metadata.get("label_transform_metadata") or {}
    expected = {
        "target_col": TARGET_COL,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
    }
    actual = {
        "target_col": metadata.get("target_col"),
        "label_mode": label_meta.get("label_mode"),
        "target_definition_version": label_meta.get("target_definition_version"),
    }
    if actual != expected:
        raise ValueError(
            "Validation artifact label definition mismatch. "
            f"expected={expected}, actual={actual}"
        )
    return metadata


def positive_weight_from_y(y: np.ndarray) -> float:
    positive_count = int(np.sum(y == 1))
    negative_count = int(np.sum(y == 0))
    if positive_count == 0:
        raise ValueError("No positive rows in training target.")
    return float(negative_count / positive_count)


def build_classifier(args: argparse.Namespace, scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        min_child_weight=args.min_child_weight,
        gamma=args.gamma,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        reg_lambda=args.reg_lambda,
        reg_alpha=args.reg_alpha,
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=args.early_stopping_rounds,
        tree_method="hist",
        device=args.device,
        random_state=SEED,
        n_jobs=-1,
    )


def build_classifier_from_params(
    params: dict[str, float | int],
    *,
    device: str,
    scale_pos_weight: float,
    early_stopping_rounds: int,
) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        max_depth=int(params["max_depth"]),
        min_child_weight=float(params["min_child_weight"]),
        gamma=float(params["gamma"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        reg_lambda=float(params["reg_lambda"]),
        reg_alpha=float(params["reg_alpha"]),
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=early_stopping_rounds,
        tree_method="hist",
        device=device,
        random_state=SEED,
        n_jobs=-1,
    )


def predict_probability(model: XGBClassifier, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError(f"Expected binary predict_proba output, got {proba.shape}")
    return np.asarray(proba[:, 1], dtype=float)


def binary_predictions(y_probability: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(y_probability, dtype=float) >= threshold).astype(int)


def safe_roc_auc(y_true: np.ndarray, y_probability: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_probability))


def safe_auprc(y_true: np.ndarray, y_probability: np.ndarray) -> float | None:
    if int(np.sum(y_true == 1)) == 0:
        return None
    return float(average_precision_score(y_true, y_probability))


def threshold_scores(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    y_pred = binary_predictions(y_probability, threshold)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "alert_rate": float(np.mean(y_pred)),
    }


def tune_threshold(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    n_trials: int,
    recall_target: float,
    output_dir: Path,
) -> tuple[float, dict[str, Any]]:
    thresholds = np.linspace(0.0, 1.0, n_trials)
    trials = threshold_scores_for_grid(y_true, y_probability, thresholds)
    best_f2_row = trials.sort_values(
        ["f2", "precision", "threshold"],
        ascending=[False, False, False],
    ).iloc[0]
    recall_candidates = trials[trials["recall"] >= recall_target]
    if len(recall_candidates):
        recall_row = recall_candidates.sort_values(
            ["precision", "f2", "threshold"],
            ascending=[False, False, False],
        ).iloc[0]
    else:
        recall_row = trials.sort_values(
            ["recall", "precision", "threshold"],
            ascending=[False, False, False],
        ).iloc[0]
    summary = {
        "default_threshold": DEFAULT_THRESHOLD,
        "selected_threshold": float(best_f2_row["threshold"]),
        "selection_rule": "max_f2_then_precision",
        "best_f2": best_f2_row.to_dict(),
        "recall_target": float(recall_target),
        "best_recall_constrained": recall_row.to_dict(),
    }
    trials.to_csv(output_dir / "threshold_optimization_trials.csv", index=False)
    write_json(output_dir / "threshold_optimization.json", summary)
    return float(summary["selected_threshold"]), summary


def threshold_scores_for_grid(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(y_probability, dtype=float)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]

    total = len(y_sorted)
    total_pos = int(np.sum(y_sorted == 1))
    total_neg = total - total_pos
    cumulative_pos = np.concatenate([[0], np.cumsum(y_sorted == 1)])

    rows = []
    for threshold in thresholds:
        first_positive_pred = int(np.searchsorted(p_sorted, threshold, side="left"))
        predicted_positive = total - first_positive_pred
        pos_before = int(cumulative_pos[first_positive_pred])
        tp = total_pos - pos_before
        fp = predicted_positive - tp
        fn = total_pos - tp
        tn = first_positive_pred - pos_before

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / total_pos if total_pos else 0.0
        specificity = tn / total_neg if total_neg else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        beta2 = 4.0
        f2 = (
            (1 + beta2) * precision * recall / (beta2 * precision + recall)
            if (beta2 * precision + recall)
            else 0.0
        )
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "f2": float(f2),
                "balanced_accuracy": float((recall + specificity) / 2),
                "accuracy": float((tp + tn) / total) if total else 0.0,
                "alert_rate": float(predicted_positive / total) if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def evaluate_binary(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = binary_predictions(y_probability, threshold)
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    tn, fp, fn, tp = matrix.ravel()
    return {
        "target": TARGET_COL,
        "threshold": float(threshold),
        "positive_row_count": int(np.sum(y_true == 1)),
        "negative_row_count": int(np.sum(y_true == 0)),
        "positive_rate": float(np.mean(y_true == 1)),
        "roc_auc": safe_roc_auc(y_true, y_probability),
        "auprc": safe_auprc(y_true, y_probability),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "alert_rate": float(np.mean(y_pred)),
        "confusion_matrix_labels": CLASS_LABELS,
        "confusion_matrix": matrix.tolist(),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "negative_predictive_value": float(tn / (tn + fn)) if (tn + fn) else None,
    }


def save_confusion_matrix_plot(path: Path, metrics: dict[str, Any], title: str) -> None:
    prepare_matplotlib()
    import matplotlib.pyplot as plt

    matrix = np.array(metrics["confusion_matrix"])
    labels = metrics["confusion_matrix_labels"]
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            ax.text(
                col_idx,
                row_idx,
                str(matrix[row_idx, col_idx]),
                ha="center",
                va="center",
            )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_auc_curves(path: Path, y_true: np.ndarray, y_probability: np.ndarray) -> None:
    prepare_matplotlib()
    import matplotlib.pyplot as plt
    from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if len(np.unique(y_true)) == 2:
        RocCurveDisplay.from_predictions(y_true, y_probability, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_true, y_probability, ax=axes[1])
    axes[0].set_title("ROC Curve")
    axes[1].set_title("Precision-Recall Curve")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_stay_level(
    groups: np.ndarray,
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
    output_dir: Path,
) -> dict[str, Any]:
    frame = pd.DataFrame(
        {
            GROUP_COL: np.asarray(groups, dtype=np.int64),
            "y_true": np.asarray(y_true, dtype=np.int8),
            "y_probability": np.asarray(y_probability, dtype=float),
        }
    )
    stay_predictions = (
        frame.groupby(GROUP_COL, sort=True)
        .agg(
            y_true_stay=("y_true", "max"),
            max_probability=("y_probability", "max"),
            mean_probability=("y_probability", "mean"),
            row_count=("y_true", "size"),
        )
        .reset_index()
    )
    stay_predictions["y_pred"] = (
        stay_predictions["max_probability"] >= threshold
    ).astype(int)
    stay_predictions.to_csv(output_dir / "stay_level_predictions.csv", index=False)
    y_stay = stay_predictions["y_true_stay"].to_numpy(dtype=int)
    p_stay = stay_predictions["max_probability"].to_numpy(dtype=float)
    pred_stay = stay_predictions["y_pred"].to_numpy(dtype=int)
    return {
        "threshold": float(threshold),
        "positive_stay_count": int(np.sum(y_stay == 1)),
        "negative_stay_count": int(np.sum(y_stay == 0)),
        "roc_auc": safe_roc_auc(y_stay, p_stay),
        "auprc": safe_auprc(y_stay, p_stay),
        "precision": float(precision_score(y_stay, pred_stay, zero_division=0)),
        "recall": float(recall_score(y_stay, pred_stay, zero_division=0)),
        "f1": float(f1_score(y_stay, pred_stay, zero_division=0)),
        "f2": float(fbeta_score(y_stay, pred_stay, beta=2, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_stay, pred_stay)),
        "accuracy": float(accuracy_score(y_stay, pred_stay)),
    }


def save_validation_predictions(
    output_dir: Path,
    groups: np.ndarray,
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> None:
    frame = pd.DataFrame(
        {
            GROUP_COL: np.asarray(groups, dtype=np.int64),
            "y_true": np.asarray(y_true, dtype=np.int8),
            "y_probability": np.asarray(y_probability, dtype=float),
            "y_pred_default": binary_predictions(y_probability, DEFAULT_THRESHOLD),
            "y_pred_tuned": binary_predictions(y_probability, threshold),
        }
    )
    frame.to_csv(output_dir / "validation_predictions.csv", index=False)


def evaluate_saved_model_artifacts(args: argparse.Namespace, log_path: Path) -> None:
    metadata = load_validation_metadata_for_evaluation(args.output_dir)
    X_validation, y_validation, validation_groups = load_xy(metadata)
    model_path = args.model_path or args.output_dir / "xgboost_tgt_unexp_death_case10.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Saved joblib model not found: {model_path}")

    payload = joblib.load(model_path)
    model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    threshold = (
        float(payload.get("threshold", DEFAULT_THRESHOLD))
        if isinstance(payload, dict)
        else DEFAULT_THRESHOLD
    )

    with timed_step("Predict validation probabilities from saved model"):
        validation_probability = predict_probability(model, X_validation)

    with timed_step("Evaluate saved model metrics"):
        metrics = {
            "default_threshold": evaluate_binary(
                y_validation,
                validation_probability,
                DEFAULT_THRESHOLD,
            ),
            "tuned_threshold": evaluate_binary(
                y_validation,
                validation_probability,
                threshold,
            ),
            "threshold_source": {
                "threshold": threshold,
                "source": str(model_path),
            },
            "stay_level": {
                "tuned_threshold": evaluate_stay_level(
                    validation_groups,
                    y_validation,
                    validation_probability,
                    threshold,
                    args.output_dir,
                )
            },
        }

    with timed_step("Save saved-model metric plots"):
        save_confusion_matrix_plot(
            args.output_dir / "confusion_matrix_default_threshold.png",
            metrics["default_threshold"],
            "Case10 Default Threshold Confusion Matrix",
        )
        save_confusion_matrix_plot(
            args.output_dir / "confusion_matrix_tuned_threshold.png",
            metrics["tuned_threshold"],
            "Case10 Tuned Threshold Confusion Matrix",
        )
        save_auc_curves(
            args.output_dir / "auc_roc_pr_curves.png",
            y_validation,
            validation_probability,
        )

    save_validation_predictions(
        args.output_dir,
        validation_groups,
        y_validation,
        validation_probability,
        threshold,
    )

    label_meta = metadata["label_transform_metadata"]
    evaluation_metadata = {
        "mode": "evaluate_only",
        "model_path": str(model_path),
        "log_file": str(log_path),
        "target": TARGET_COL,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "target_window": label_meta["target_window"],
        "input_output_alignment": label_meta["input_output_alignment"],
        "effective_death_window": EFFECTIVE_DEATH_WINDOW,
        "validation_rows": int(metadata["merged"]["rows"]),
        "validation_positive_rows": int(metadata["positive_rows"]),
        "threshold": threshold,
    }
    write_json(args.output_dir / "metrics.json", metrics)
    write_json(args.output_dir / "evaluation_metadata.json", evaluation_metadata)
    print("Evaluation complete")
    print(json.dumps(evaluation_metadata, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


SHAP_OUTCOME_GROUPS = (
    "correct_class_0",
    "correct_class_1",
    "error_true_0_pred_1",
    "error_true_1_pred_0",
)


def shap_outcome_group(y_true: int, y_pred: int) -> str:
    if y_true == y_pred:
        return f"correct_class_{y_true}"
    return f"error_true_{y_true}_pred_{y_pred}"


def safe_filename_value(value: Any) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value)).strip("_")


def select_shap_sample_indices(
    y_true: np.ndarray | None,
    row_count: int,
    sample_size: int,
    random_state: int,
) -> np.ndarray:
    """Stratified (positive-balanced) row sample for the global SHAP summary."""
    if sample_size <= 0 or sample_size >= row_count:
        return np.arange(row_count, dtype=np.int64)

    rng = np.random.default_rng(random_state)
    if y_true is None or len(y_true) != row_count or len(np.unique(y_true)) < 2:
        return np.sort(rng.choice(row_count, size=sample_size, replace=False))

    y_array = np.asarray(y_true).astype(int)
    positive_indices = np.flatnonzero(y_array == 1)
    negative_indices = np.flatnonzero(y_array == 0)
    positive_target = min(len(positive_indices), max(1, sample_size // 2))
    negative_target = min(len(negative_indices), sample_size - positive_target)
    sampled_positive = (
        rng.choice(positive_indices, size=positive_target, replace=False)
        if positive_target
        else np.array([], dtype=np.int64)
    )
    sampled_negative = (
        rng.choice(negative_indices, size=negative_target, replace=False)
        if negative_target
        else np.array([], dtype=np.int64)
    )
    sampled = np.concatenate([sampled_positive, sampled_negative])
    if len(sampled) < sample_size:
        remaining_pool = np.setdiff1d(
            np.arange(row_count, dtype=np.int64),
            sampled,
            assume_unique=False,
        )
        extra = rng.choice(
            remaining_pool,
            size=min(sample_size - len(sampled), len(remaining_pool)),
            replace=False,
        )
        sampled = np.concatenate([sampled, extra])
    return np.sort(sampled)


def build_shap_window_frame(
    groups: np.ndarray,
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    y_true_array = np.asarray(y_true, dtype=int)
    y_probability_array = np.asarray(y_probability, dtype=float)
    y_pred_array = binary_predictions(y_probability_array, threshold)
    frame = pd.DataFrame(
        {
            "row_index": np.arange(len(y_true_array), dtype=np.int64),
            GROUP_COL: np.asarray(groups, dtype=np.int64),
            "y_true": y_true_array,
            "y_probability": y_probability_array,
            "y_pred": y_pred_array,
            "abs_error": np.abs(y_pred_array - y_true_array),
        }
    )
    frame["group"] = [
        shap_outcome_group(int(true), int(pred))
        for true, pred in zip(y_true_array, y_pred_array)
    ]
    return frame


def select_shap_windows(
    window_frame: pd.DataFrame,
    max_windows_per_group: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pick representative rows per outcome group, at most one row per stay_id."""
    selected_groups = []
    selection_summary: dict[str, Any] = {}
    for group_idx, group_name in enumerate(SHAP_OUTCOME_GROUPS):
        candidates = window_frame[window_frame["group"] == group_name].copy()
        candidate_count = int(len(candidates))
        candidate_stay_count = int(candidates[GROUP_COL].nunique())

        if candidate_count == 0:
            selected = candidates
            selection_rule = "no_candidate"
        elif candidate_count <= max_windows_per_group:
            selected = candidates
            selection_rule = "all_candidates_under_limit"
        else:
            selected_rows = []
            shuffled_stays = (
                candidates[GROUP_COL]
                .drop_duplicates()
                .sample(frac=1.0, random_state=SEED + group_idx)
                .tolist()
            )
            for stay_order, stay_id in enumerate(shuffled_stays):
                stay_candidates = candidates[candidates[GROUP_COL] == stay_id]
                selected_rows.append(
                    stay_candidates.sample(
                        n=1,
                        random_state=SEED + group_idx * 1000 + stay_order,
                    )
                )
                if len(selected_rows) >= max_windows_per_group:
                    break
            selected = (
                pd.concat(selected_rows, ignore_index=True)
                if selected_rows
                else candidates.iloc[0:0].copy()
            )
            selection_rule = "one_window_per_stay"

        selected_count = int(len(selected))
        selection_summary[group_name] = {
            "candidate_count": candidate_count,
            "candidate_stay_count": candidate_stay_count,
            "selected_count": selected_count,
            "shortage_count": max(0, max_windows_per_group - selected_count),
            "selection_rule": selection_rule,
        }
        if selected_count:
            selected_groups.append(selected)

    selected_windows = (
        pd.concat(selected_groups, ignore_index=True)
        if selected_groups
        else window_frame.iloc[0:0].copy()
    )
    return selected_windows, selection_summary


def shap_window_plot_paths(output_dir: Path, row: pd.Series) -> tuple[Path, Path]:
    y_true = int(row["y_true"])
    y_pred = int(row["y_pred"])
    if y_true == y_pred:
        directory = output_dir / "pred_success_shap" / f"class{y_true}"
    else:
        directory = output_dir / "pred_failed_shap" / "diff_1" / f"class{y_true}_class{y_pred}"
    stem = (
        f"stay_{safe_filename_value(row[GROUP_COL])}_"
        f"row_{int(row['row_index'])}_"
        f"true_{y_true}_pred_{y_pred}"
    )
    return directory / f"{stem}_top30.png", directory / f"{stem}_bottom30.png"


def draw_contribution_bar_plot(path: Path, subset: pd.DataFrame, title: str) -> None:
    prepare_matplotlib()
    import matplotlib.pyplot as plt

    subset = subset.sort_values("contribution")
    colors = np.where(subset["contribution"] >= 0, "#c0392b", "#2f6f8f")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, max(7, 0.22 * max(1, len(subset)))))
    ax.barh(subset["feature"], subset["contribution"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Contribution to death log-odds")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def draw_case_contribution_plot(
    path: Path,
    row: pd.Series,
    subset: pd.DataFrame,
    title_suffix: str,
) -> None:
    draw_contribution_bar_plot(
        path,
        subset,
        (
            f"SHAP contribution ({title_suffix}) "
            f"stay={row[GROUP_COL]} "
            f"true={int(row['y_true'])} pred={int(row['y_pred'])}"
        ),
    )


def save_single_shap_plot(
    top_path: Path,
    bottom_path: Path,
    row: pd.Series,
    feature_names: list[str],
    contributions: np.ndarray,
    top_n: int = 30,
    bottom_n: int = 30,
) -> None:
    """Two separate per-case plots: top_n most positive and bottom_n most negative."""
    contribution_df = pd.DataFrame(
        {
            "feature": feature_names,
            "contribution": contributions,
        }
    ).sort_values("contribution", ascending=False)
    draw_case_contribution_plot(
        top_path,
        row,
        contribution_df.head(top_n),
        f"top{top_n}",
    )
    draw_case_contribution_plot(
        bottom_path,
        row,
        contribution_df.tail(bottom_n),
        f"bottom{bottom_n}",
    )


def save_selected_shap_windows(
    selected_windows: pd.DataFrame,
    feature_contribs: np.ndarray,
    shap_indices: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
) -> dict[str, Any]:
    if not len(selected_windows):
        return {"selected_window_count": 0, "plots": []}

    index_lookup = {int(row_index): pos for pos, row_index in enumerate(shap_indices)}
    plots = []
    for _, row in selected_windows.iterrows():
        contrib_position = index_lookup.get(int(row["row_index"]))
        if contrib_position is None:
            continue
        top_path, bottom_path = shap_window_plot_paths(output_dir, row)
        save_single_shap_plot(
            top_path,
            bottom_path,
            row,
            feature_names,
            feature_contribs[contrib_position],
        )
        plots.append(
            {
                "group": str(row["group"]),
                GROUP_COL: int(row[GROUP_COL]),
                "row_index": int(row["row_index"]),
                "y_true": int(row["y_true"]),
                "y_pred": int(row["y_pred"]),
                "y_probability": float(row["y_probability"]),
                "top_plot_png": str(top_path),
                "bottom_plot_png": str(bottom_path),
            }
        )
    return {"selected_window_count": len(plots), "plots": plots}


def save_group_global_shap_plots(
    feature_contribs: np.ndarray,
    sampled_group_labels: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
    top_n: int,
    bottom_n: int,
) -> dict[str, Any]:
    """Per-outcome-group global mean-contribution top/bottom feature plots.

    Aggregates the sampled rows belonging to each of the four outcome groups
    (correct/error x class0/1) and draws two plots per group: the features with
    the highest positive mean contribution (push toward death) and the lowest
    (most negative) mean contribution.
    """
    results: dict[str, Any] = {}
    for group_name in SHAP_OUTCOME_GROUPS:
        mask = sampled_group_labels == group_name
        row_count = int(mask.sum())
        if row_count == 0:
            results[group_name] = {"row_count": 0, "reason": "no sampled rows"}
            continue
        group_contribs = feature_contribs[mask]
        group_importance = (
            pd.DataFrame(
                {
                    "feature": feature_names,
                    "contribution": group_contribs.mean(axis=0),
                    "mean_abs_contribution": np.abs(group_contribs).mean(axis=0),
                }
            )
            .sort_values("contribution", ascending=False)
            .reset_index(drop=True)
        )
        directory = output_dir / "group_global_shap" / group_name
        top_path = directory / f"{group_name}_global_top{top_n}.png"
        bottom_path = directory / f"{group_name}_global_bottom{bottom_n}.png"
        csv_path = directory / f"{group_name}_global_mean_contribution.csv"
        directory.mkdir(parents=True, exist_ok=True)
        group_importance.to_csv(csv_path, index=False)
        draw_contribution_bar_plot(
            top_path,
            group_importance.head(top_n),
            f"Global mean SHAP top{top_n} - {group_name} (n={row_count})",
        )
        draw_contribution_bar_plot(
            bottom_path,
            group_importance.tail(bottom_n),
            f"Global mean SHAP bottom{bottom_n} - {group_name} (n={row_count})",
        )
        results[group_name] = {
            "row_count": row_count,
            "top_plot_png": str(top_path),
            "bottom_plot_png": str(bottom_path),
            "mean_contribution_csv": str(csv_path),
        }
    return results


def save_shap_summary(
    model: XGBClassifier,
    X: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
    *,
    groups: np.ndarray,
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
    sample_size: int,
    max_windows_per_group: int,
    max_heatmap_stays: int,
    global_top_n: int,
    global_bottom_n: int,
    random_state: int = SEED,
) -> dict[str, Any]:
    """XGBoost built-in TreeSHAP (pred_contribs) global + per-case contributions."""
    prepare_matplotlib()
    import matplotlib.pyplot as plt

    row_count = int(X.shape[0])
    if row_count == 0:
        return {"enabled": False, "reason": "empty input"}
    if not (row_count == len(groups) == len(y_true) == len(y_probability)):
        return {
            "enabled": False,
            "reason": (
                "length mismatch: "
                f"X={row_count}, groups={len(groups)}, "
                f"y_true={len(y_true)}, y_probability={len(y_probability)}"
            ),
        }
    if len(feature_names) != int(X.shape[1]):
        return {
            "enabled": False,
            "reason": (
                f"feature name count {len(feature_names)} != feature columns {X.shape[1]}"
            ),
        }

    window_frame = build_shap_window_frame(groups, y_true, y_probability, threshold)
    selected_windows, selection_summary = select_shap_windows(
        window_frame,
        max_windows_per_group,
    )
    sample_indices = select_shap_sample_indices(
        y_true,
        row_count,
        sample_size,
        random_state,
    )
    shap_indices = np.union1d(
        sample_indices.astype(np.int64),
        selected_windows["row_index"].to_numpy(dtype=np.int64),
    )

    X_for_shap = np.asarray(X[shap_indices], dtype=np.float32)
    dmatrix = DMatrix(X_for_shap, feature_names=list(feature_names))
    contribs = np.asarray(model.get_booster().predict(dmatrix, pred_contribs=True))
    feature_contribs = contribs[:, :-1]
    bias_values = contribs[:, -1]

    importance = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_contribution": np.abs(feature_contribs).mean(axis=0),
                "mean_contribution": feature_contribs.mean(axis=0),
            }
        )
        .sort_values("mean_abs_contribution", ascending=False)
        .reset_index(drop=True)
    )
    importance_path = output_dir / "xgboost_pred_contribs_importance.csv"
    importance.to_csv(importance_path, index=False)

    top_features = importance.head(global_top_n).iloc[::-1]
    top_plot_path = output_dir / f"xgboost_pred_contribs_top{global_top_n}.png"
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top_features["feature"], top_features["mean_abs_contribution"])
    ax.set_title("XGBoost Built-in TreeSHAP Contributions")
    ax.set_xlabel("Mean absolute contribution to death log-odds")
    fig.tight_layout()
    fig.savefig(top_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    bottom_features = importance.tail(global_bottom_n)
    bottom_plot_path = output_dir / f"xgboost_pred_contribs_bottom{global_bottom_n}.png"
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(bottom_features["feature"], bottom_features["mean_abs_contribution"])
    ax.set_title("XGBoost Built-in TreeSHAP Contributions, Bottom Features")
    ax.set_xlabel("Mean absolute contribution to death log-odds")
    fig.tight_layout()
    fig.savefig(bottom_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    sample = pd.DataFrame(feature_contribs, columns=feature_names)
    sample.insert(0, "row_index", shap_indices)
    sample.insert(1, GROUP_COL, np.asarray(groups)[shap_indices])
    sample.insert(2, "y_true", np.asarray(y_true)[shap_indices].astype(int))
    sample.insert(3, "y_probability", np.asarray(y_probability)[shap_indices].astype(float))
    sample.insert(
        4,
        "y_pred",
        binary_predictions(np.asarray(y_probability)[shap_indices], threshold),
    )
    sample["bias"] = bias_values
    sample_path = output_dir / "xgboost_pred_contribs_sample.csv"
    sample.to_csv(sample_path, index=False)

    contrib_frame = pd.DataFrame(feature_contribs, columns=feature_names)
    contrib_frame[GROUP_COL] = np.asarray(groups)[shap_indices]
    stay_rows = []
    for stay_id, stay_group in contrib_frame.groupby(GROUP_COL, sort=True):
        stay_feature_contribs = stay_group.drop(columns=[GROUP_COL])
        stay_rows.append(
            pd.DataFrame(
                {
                    GROUP_COL: stay_id,
                    "feature": stay_feature_contribs.columns,
                    "mean_abs_contribution": np.abs(stay_feature_contribs.to_numpy()).mean(axis=0),
                    "mean_contribution": stay_feature_contribs.mean(axis=0),
                    "row_count": int(len(stay_group)),
                }
            )
        )
    by_stay = (
        pd.concat(stay_rows, ignore_index=True)
        .sort_values([GROUP_COL, "mean_abs_contribution"], ascending=[True, False])
        .reset_index(drop=True)
    )
    by_stay_path = output_dir / "xgboost_pred_contribs_by_stay.csv"
    by_stay.to_csv(by_stay_path, index=False)

    heatmap_path = output_dir / f"xgboost_pred_contribs_by_stay_top{global_top_n}_heatmap.png"
    top_features_for_heatmap = importance.head(global_top_n)["feature"].tolist()
    if len(selected_windows):
        heatmap_stays = selected_windows[GROUP_COL].drop_duplicates().tolist()
    else:
        heatmap_stays = []
    if max_heatmap_stays > 0 and len(heatmap_stays) > max_heatmap_stays:
        heatmap_stays = heatmap_stays[:max_heatmap_stays]
    if not heatmap_stays:
        stay_ranking = (
            by_stay.groupby(GROUP_COL)["mean_abs_contribution"]
            .mean()
            .sort_values(ascending=False)
        )
        if max_heatmap_stays > 0:
            heatmap_stays = stay_ranking.head(max_heatmap_stays).index.tolist()
        else:
            heatmap_stays = stay_ranking.index.tolist()
    heatmap_data = (
        by_stay[
            by_stay["feature"].isin(top_features_for_heatmap)
            & by_stay[GROUP_COL].isin(heatmap_stays)
        ]
        .pivot(index="feature", columns=GROUP_COL, values="mean_abs_contribution")
        .reindex(top_features_for_heatmap)
    )
    heatmap_data = heatmap_data.reindex(columns=heatmap_stays)
    fig_width = max(10, min(24, 0.35 * max(1, heatmap_data.shape[1])))
    fig_height = max(8, 0.28 * max(1, heatmap_data.shape[0]))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    image = ax.imshow(heatmap_data.fillna(0.0), aspect="auto", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="mean |contribution|")
    ax.set_title("XGBoost Built-in TreeSHAP Contributions by stay_id")
    ax.set_xlabel(GROUP_COL)
    ax.set_ylabel("feature")
    ax.set_xticks(np.arange(heatmap_data.shape[1]), heatmap_data.columns, rotation=90)
    ax.set_yticks(np.arange(heatmap_data.shape[0]), heatmap_data.index)
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    selected_window_output = save_selected_shap_windows(
        selected_windows,
        feature_contribs,
        shap_indices,
        feature_names,
        output_dir,
    )

    sampled_group_labels = window_frame["group"].to_numpy()[shap_indices]
    group_global_output = save_group_global_shap_plots(
        feature_contribs,
        sampled_group_labels,
        feature_names,
        output_dir,
        global_top_n,
        global_bottom_n,
    )

    return {
        "enabled": True,
        "method": "xgboost_booster_predict_pred_contribs",
        "selection_unit": GROUP_COL,
        "row_count": row_count,
        "sampled_row_count": int(len(shap_indices)),
        "sample_size": int(sample_size),
        "max_windows_per_group": int(max_windows_per_group),
        "max_heatmap_stays": int(max_heatmap_stays),
        "global_top_n": int(global_top_n),
        "global_bottom_n": int(global_bottom_n),
        "mean_abs_contribution_csv": str(importance_path),
        "top_plot_png": str(top_plot_path),
        "bottom_plot_png": str(bottom_plot_path),
        "sample_contributions_csv": str(sample_path),
        "by_stay_contribution_csv": str(by_stay_path),
        "by_stay_top_heatmap_png": str(heatmap_path),
        "heatmap_stay_count": int(len(heatmap_stays)),
        "selected_windows": selected_window_output,
        "group_global_shap": group_global_output,
        "group_selection_summary": selection_summary,
        "bias_mean": float(np.mean(bias_values)),
    }


def generate_shap_artifacts(args: argparse.Namespace, log_path: Path) -> None:
    """Load the trained joblib model + validation features and write SHAP artifacts."""
    moment_features = parse_moment_features(args.moment_features)

    with timed_step("List validation CSV files"):
        validation_files = list_csv_files(
            args.validation_dir,
            args.csv_pattern,
            max_files_from_n_trials(args.max_validation_files, args.all_files),
        )
        print(f"validation files: {len(validation_files)}")

    with timed_step("Infer standalone Case10 numeric feature columns"):
        static_cols, dynamic_cols, usecols = infer_feature_columns(validation_files[0])
        print(f"static numeric columns: {len(static_cols)}")
        print(f"dynamic numeric columns: {len(dynamic_cols)}")

    with timed_step("Build or load validation NumPy dataset"):
        validation_metadata = build_or_load_numpy_dataset(
            split_name="validation",
            csv_files=validation_files,
            output_dir=args.output_dir,
            static_cols=static_cols,
            dynamic_cols=dynamic_cols,
            usecols=usecols,
            window_size=args.window_size,
            moment_min_periods=args.moment_min_periods,
            moment_features=moment_features,
            delete_numpy_parts=args.delete_numpy_parts,
            reuse_numpy=args.reuse_numpy,
        )

    with timed_step("Load validation NumPy memmaps"):
        X_validation, y_validation, validation_groups = load_xy(validation_metadata)

    model_path = args.model_path or args.output_dir / "xgboost_tgt_unexp_death_case10.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Saved joblib model not found: {model_path}")

    with timed_step("Load trained model"):
        payload = joblib.load(model_path)
        model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        threshold = (
            float(payload.get("threshold", DEFAULT_THRESHOLD))
            if isinstance(payload, dict)
            else DEFAULT_THRESHOLD
        )
        feature_names = (
            payload.get("feature_names") if isinstance(payload, dict) else None
        ) or validation_metadata["feature_names"]
        print(f"model: {model_path}")
        print(f"threshold: {threshold}")
        print(f"features: {len(feature_names)}")

    with timed_step("Predict validation probabilities"):
        validation_probability = predict_probability(model, X_validation)

    with timed_step("Compute and save TreeSHAP contributions"):
        shap_output = save_shap_summary(
            model,
            X_validation,
            feature_names,
            args.output_dir,
            groups=validation_groups,
            y_true=y_validation,
            y_probability=validation_probability,
            threshold=threshold,
            sample_size=args.shap_sample_size,
            max_windows_per_group=args.shap_max_windows_per_group,
            max_heatmap_stays=args.shap_max_heatmap_stays,
            global_top_n=args.shap_top_n,
            global_bottom_n=args.shap_bottom_n,
        )

    shap_metadata = {
        "mode": "shap",
        "model_path": str(model_path),
        "log_file": str(log_path),
        "target": TARGET_COL,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "threshold": threshold,
        "validation_rows": int(validation_metadata["merged"]["rows"]),
        "validation_positive_rows": int(validation_metadata["positive_rows"]),
        "shap": shap_output,
    }
    write_json(args.output_dir / "shap_metadata.json", shap_metadata)
    print("SHAP complete")
    print(json.dumps(shap_metadata, ensure_ascii=False, indent=2))


def sample_optuna_xgb_params(trial) -> dict[str, float | int]:
    return {
        "n_estimators": 1000,
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 4),
        "min_child_weight": trial.suggest_float("min_child_weight", 10.0, 80.0),
        "gamma": trial.suggest_float("gamma", 0.5, 8.0),
        "subsample": trial.suggest_float("subsample", 0.65, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.85),
        "reg_lambda": trial.suggest_float("reg_lambda", 3.0, 50.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
    }


def run_optuna(
    *,
    args: argparse.Namespace,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    scale_pos_weight: float,
    output_dir: Path,
) -> tuple[dict[str, float | int], dict[str, Any]]:
    if optuna is None:
        raise ImportError("Optuna is not installed. Rerun without --use-optuna.")

    def objective(trial) -> float:
        params = sample_optuna_xgb_params(trial)
        model = build_classifier_from_params(
            params,
            device=args.device,
            scale_pos_weight=scale_pos_weight,
            early_stopping_rounds=args.early_stopping_rounds,
        )
        model.fit(
            X_train,
            y_train.astype(int),
            eval_set=[(X_validation, y_validation.astype(int))],
            verbose=False,
        )
        probability = predict_probability(model, X_validation)
        auprc = safe_auprc(y_validation, probability)
        roc_auc = safe_roc_auc(y_validation, probability)
        default_metrics = threshold_scores(y_validation, probability, DEFAULT_THRESHOLD)
        trial.set_user_attr("auprc", auprc)
        trial.set_user_attr("roc_auc", roc_auc)
        trial.set_user_attr("precision_at_0_5", default_metrics["precision"])
        trial.set_user_attr("recall_at_0_5", default_metrics["recall"])
        trial.set_user_attr("f2_at_0_5", default_metrics["f2"])
        best_iteration = getattr(model, "best_iteration", None)
        if best_iteration is not None:
            trial.set_user_attr("best_iteration", int(best_iteration))
        score = roc_auc if args.optuna_metric == "roc_auc" else auprc
        if score is None:
            raise ValueError(f"Optuna metric '{args.optuna_metric}' is undefined.")
        return float(score)

    study = optuna.create_study(direction="maximize", study_name=args.optuna_study_name)
    study.optimize(
        objective,
        n_trials=args.optuna_trials,
        timeout=args.optuna_timeout,
        show_progress_bar=False,
    )
    trials_rows = []
    for trial in study.trials:
        row = {"number": trial.number, "state": str(trial.state), "value": trial.value}
        row.update(trial.params)
        row.update({f"user_{key}": value for key, value in trial.user_attrs.items()})
        trials_rows.append(row)
    pd.DataFrame(trials_rows).to_csv(output_dir / "optuna_trials.csv", index=False)
    best_params = dict(study.best_trial.params)
    best_params["n_estimators"] = 1000
    best_summary = {
        "study_name": args.optuna_study_name,
        "metric": args.optuna_metric,
        "direction": "maximize",
        "n_trials": int(len(study.trials)),
        "best_trial_number": int(study.best_trial.number),
        "best_value": float(study.best_value),
        "best_params": best_params,
        "best_trial_user_attrs": dict(study.best_trial.user_attrs),
    }
    write_json(output_dir / "optuna_best_params.json", best_params)
    write_json(output_dir / "optuna_study_summary.json", best_summary)
    return best_params, best_summary


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = setup_run_logging(args.output_dir, args)
    if args.evaluate_only:
        evaluate_saved_model_artifacts(args, log_path)
        return
    if args.shap:
        generate_shap_artifacts(args, log_path)
        return

    moment_features = parse_moment_features(args.moment_features)

    with timed_step("List split CSV files"):
        train_files = list_csv_files(
            args.train_dir,
            args.csv_pattern,
            max_files_from_n_trials(args.max_train_files, args.all_files),
        )
        validation_files = list_csv_files(
            args.validation_dir,
            args.csv_pattern,
            max_files_from_n_trials(args.max_validation_files, args.all_files),
        )
        print(f"train files: {len(train_files)}")
        print(f"validation files: {len(validation_files)}")

    with timed_step("Infer standalone Case10 numeric feature columns"):
        static_cols, dynamic_cols, usecols = infer_feature_columns(train_files[0])
        print(f"static numeric columns: {len(static_cols)}")
        print(f"dynamic numeric columns: {len(dynamic_cols)}")

    with timed_step("Build train NumPy dataset"):
        train_metadata = build_or_load_numpy_dataset(
            split_name="train",
            csv_files=train_files,
            output_dir=args.output_dir,
            static_cols=static_cols,
            dynamic_cols=dynamic_cols,
            usecols=usecols,
            window_size=args.window_size,
            moment_min_periods=args.moment_min_periods,
            moment_features=moment_features,
            delete_numpy_parts=args.delete_numpy_parts,
            reuse_numpy=args.reuse_numpy,
        )

    with timed_step("Build validation NumPy dataset"):
        validation_metadata = build_or_load_numpy_dataset(
            split_name="validation",
            csv_files=validation_files,
            output_dir=args.output_dir,
            static_cols=static_cols,
            dynamic_cols=dynamic_cols,
            usecols=usecols,
            window_size=args.window_size,
            moment_min_periods=args.moment_min_periods,
            moment_features=moment_features,
            delete_numpy_parts=args.delete_numpy_parts,
            reuse_numpy=args.reuse_numpy,
        )

    with timed_step("Load NumPy memmaps"):
        X_train, y_train, _ = load_xy(train_metadata)
        X_validation, y_validation, validation_groups = load_xy(validation_metadata)

    scale_pos_weight = positive_weight_from_y(y_train)
    optuna_summary = None
    if args.use_optuna:
        with timed_step("Run Optuna hyperparameter search"):
            best_params, optuna_summary = run_optuna(
                args=args,
                X_train=X_train,
                y_train=y_train,
                X_validation=X_validation,
                y_validation=y_validation,
                scale_pos_weight=scale_pos_weight,
                output_dir=args.output_dir,
            )
        model = build_classifier_from_params(
            best_params,
            device=args.device,
            scale_pos_weight=scale_pos_weight,
            early_stopping_rounds=args.early_stopping_rounds,
        )
        selected_xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            **best_params,
            "scale_pos_weight": scale_pos_weight,
            "early_stopping_rounds": args.early_stopping_rounds,
            "tree_method": "hist",
            "device": args.device,
            "random_state": SEED,
        }
    else:
        model = build_classifier(args, scale_pos_weight)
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

    with timed_step("Train XGBClassifier"):
        model.fit(
            X_train,
            y_train.astype(int),
            eval_set=[(X_validation, y_validation.astype(int))],
            verbose=True,
        )

    with timed_step("Predict validation probabilities"):
        validation_probability = predict_probability(model, X_validation)

    with timed_step("Tune binary threshold"):
        threshold, threshold_summary = tune_threshold(
            y_validation,
            validation_probability,
            args.threshold_trials,
            args.recall_target,
            args.output_dir,
        )

    with timed_step("Evaluate metrics"):
        metrics = {
            "default_threshold": evaluate_binary(
                y_validation,
                validation_probability,
                DEFAULT_THRESHOLD,
            ),
            "tuned_threshold": evaluate_binary(y_validation, validation_probability, threshold),
            "threshold_optimization": threshold_summary,
            "stay_level": {
                "tuned_threshold": evaluate_stay_level(
                    validation_groups,
                    y_validation,
                    validation_probability,
                    threshold,
                    args.output_dir,
                )
            },
        }

    with timed_step("Save metric plots"):
        save_confusion_matrix_plot(
            args.output_dir / "confusion_matrix_default_threshold.png",
            metrics["default_threshold"],
            "Case10 Default Threshold Confusion Matrix",
        )
        save_confusion_matrix_plot(
            args.output_dir / "confusion_matrix_tuned_threshold.png",
            metrics["tuned_threshold"],
            "Case10 Tuned Threshold Confusion Matrix",
        )
        save_auc_curves(
            args.output_dir / "auc_roc_pr_curves.png",
            y_validation,
            validation_probability,
        )

    train_label_meta = train_metadata["label_transform_metadata"]
    validation_label_meta = validation_metadata["label_transform_metadata"]
    with timed_step("Save artifacts"):
        model_path = args.output_dir / "xgboost_tgt_unexp_death_case10.json"
        model.save_model(model_path)
        joblib.dump(
            {
                "model": model,
                "feature_names": train_metadata["feature_names"],
                "threshold": threshold,
                "target": TARGET_COL,
                "source_target_col": SOURCE_TARGET_COL,
                "label_mode": LABEL_MODE,
                "target_definition_version": TARGET_DEFINITION_VERSION,
                "input_output_alignment": validation_label_meta["input_output_alignment"],
                "effective_death_window": EFFECTIVE_DEATH_WINDOW,
            },
            args.output_dir / "xgboost_tgt_unexp_death_case10.joblib",
        )
        save_validation_predictions(
            args.output_dir,
            validation_groups,
            y_validation,
            validation_probability,
            threshold,
        )

    run_metadata = {
        "case_name": "case10_tgt_unexp_death_xgbclassifier_tplus6_target_row_standalone",
        "target": TARGET_COL,
        "source_target_col": SOURCE_TARGET_COL,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "anchor_forward_steps": ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": ANCHOR_SHIFT_HOURS,
        "source_target_horizon_hours": SOURCE_TARGET_HORIZON_HOURS,
        "effective_death_window": EFFECTIVE_DEATH_WINDOW,
        "target_window": validation_label_meta["target_window"],
        "input_output_alignment": validation_label_meta["input_output_alignment"],
        "label_formula": validation_label_meta["label_formula"],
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
        "excluded_proxy_columns": sorted(CASE10_EXCLUDED_PROXY_COLS),
        "train_positive_rows": int(train_metadata["positive_rows"]),
        "validation_positive_rows": int(validation_metadata["positive_rows"]),
        "train_label_transform": train_label_meta,
        "validation_label_transform": validation_label_meta,
        "scale_pos_weight": scale_pos_weight,
        "optuna_used": bool(args.use_optuna),
        "optuna_metric": args.optuna_metric if args.use_optuna else None,
        "optuna_trials": args.optuna_trials if args.use_optuna else None,
        "optuna_timeout": args.optuna_timeout if args.use_optuna else None,
        "optuna_study_name": args.optuna_study_name if args.use_optuna else None,
        "optuna_summary": optuna_summary,
        "selected_xgb_params": selected_xgb_params,
        "threshold": threshold,
        "model_json": str(model_path),
        "log_file": str(log_path),
    }
    feature_metadata = {
        "feature_names": train_metadata["feature_names"],
        "static_numeric_columns": static_cols,
        "dynamic_numeric_columns": dynamic_cols,
        "excluded_proxy_columns": sorted(CASE10_EXCLUDED_PROXY_COLS),
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "target_window": validation_label_meta["target_window"],
        "input_output_alignment": validation_label_meta["input_output_alignment"],
        "effective_death_window": EFFECTIVE_DEATH_WINDOW,
    }
    write_json(args.output_dir / "metrics.json", metrics)
    write_json(args.output_dir / "run_metadata.json", run_metadata)
    write_json(args.output_dir / "feature_metadata.json", feature_metadata)
    print("Training complete")
    print(json.dumps(run_metadata, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
