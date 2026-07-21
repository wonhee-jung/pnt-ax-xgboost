#!/usr/bin/env python3
"""
Case11 XGBClassifier trainer.

Case11 keeps the Case10 target alignment:
  X(t) -> tgt_unexp_death(t+6h)

The input feature policy is intentionally narrow:
  - static/current columns from codex_md/xgboost_case11_except_colomns.md
  - dynamic 24h rolling moments for vitals/labs
  - one-hot encoding for nominal care unit/service columns

Dataset construction is delegated to icu_data_loader.py's Case11-specific
builder so the train/evaluate/SHAP pipeline can reuse a shared loader entrypoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

import icu_data_loader as icu_loader

try:
    import optuna
except ImportError:  # pragma: no cover - handled by training dependency guard.
    optuna = None

try:
    from xgboost import DMatrix, XGBClassifier
except ImportError:  # pragma: no cover - handled by training dependency guard.
    DMatrix = None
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
except ImportError:  # pragma: no cover - handled by training dependency guard.
    average_precision_score = None
    balanced_accuracy_score = None
    confusion_matrix = None
    f1_score = None
    fbeta_score = None
    precision_score = None
    recall_score = None
    roc_auc_score = None


# ---------------------------------------------------------------------------
# 1. Experiment definition constants and guards
# ---------------------------------------------------------------------------

CASE_NAME = "case11"
OUTPUT_DIR = Path("outputs/case11_outputs")

CSV_PATTERN = "v17_part_*.csv"
TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
ARTIFACT_DIR_NAME = "numpy_dataset"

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

SPLIT_TO_BUILD = "both"
MAX_FILES = None
REUSE_NUMPY = False
OVERWRITE_NUMPY = False
DELETE_PARTS = False
MERGE_PARTS = False

MODE = "all"
N_TRIALS = 30
OPTUNA_TIMEOUT = None
OPTUNA_STUDY_NAME = "case11_tgt_unexp_death_tplus6_auprc"
RANDOM_SEED = 42
N_ESTIMATORS = 1000
EARLY_STOPPING_ROUNDS = 100
XGB_N_JOBS = 16
DEFAULT_THRESHOLD = 0.5
MODEL_DIR_NAME = "model"
MODEL_FILE_NAME = "xgboost_tgt_unexp_death_case11.json"
RUN_METADATA_FILE_NAME = "run_metadata.json"
METRICS_FILE_NAME = "metrics.json"
VALIDATION_PREDICTIONS_FILE_NAME = "validation_predictions.csv"

BASE_XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "n_estimators": N_ESTIMATORS,
    "random_state": RANDOM_SEED,
    "n_jobs": XGB_N_JOBS,
}


# ---------------------------------------------------------------------------
# 2. Dataset construction columns
# 입력 특징으로 구성될 컬럼만 명시
# 타겟 변수도 정의
# ---------------------------------------------------------------------------

STATIC_CURRENT_COLS = [
    # 인구통계/입원 변수
    "hours_since_icu_admission",
    "hours_since_hospital_admission",
    "age",
    "gender",
    "admission_type_elective",
    "icu_readmission",
    "service_change",
    "patient_weight",
    "hours_before_icu",

    # 수술 정보
    "surgical_flag",
]

# gender 제외 범주형 변수는 one-hot encoding으로 변환
CATEGORICAL_ONEHOT_COLS = [
    "first_careunit",
    "cur_service",
]

DYNAMIC_ROLLING_COLS = [
    # 바이탈 사인
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "respiratory_rate",
    "spo2",
    "temperature",
    "map_calculated",

    # 실험실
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

# Case11 is allowlist-first. EXCEPT_COLS is materialized from each CSV header as
# all columns that are not model inputs or required label/time/group columns.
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


def case11_definition(output_dir: Path) -> dict[str, Any]:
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
    }


def feature_policy_hash(output_dir: Path) -> str:
    encoded = json.dumps(
        case11_definition(output_dir),
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Case11 NumPy artifacts and train XGBClassifier."
    )
    parser.add_argument("--mode", choices=("all", "build", "train", "evaluate"), default=MODE)
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-pattern", default=CSV_PATTERN)
    parser.add_argument("--split", choices=("both", "train", "validation"), default=SPLIT_TO_BUILD)
    parser.add_argument("--max-files", type=int, default=MAX_FILES)
    parser.add_argument("--reuse-numpy", action="store_true", default=REUSE_NUMPY)
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE_NUMPY)
    parser.add_argument("--delete-parts", action="store_true", default=DELETE_PARTS)
    parser.add_argument("--merge-parts", action="store_true", default=MERGE_PARTS)
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    parser.add_argument("--optuna-timeout", type=int, default=OPTUNA_TIMEOUT)
    parser.add_argument("--optuna-study-name", default=OPTUNA_STUDY_NAME)
    parser.add_argument("--early-stopping-rounds", type=int, default=EARLY_STOPPING_ROUNDS)
    parser.add_argument("--xgb-n-jobs", type=int, default=XGB_N_JOBS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--skip-shap",
        action="store_true",
        help="Skip the TreeSHAP contribution step at the end of training.",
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
    return parser.parse_args()


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_matplotlib() -> None:
    matplotlib_config_dir = Path("/tmp/matplotlib-xgboost")
    matplotlib_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config_dir))


def run_timed_step(desc: str, fn, *args, **kwargs):
    start = perf_counter()
    result = fn(*args, **kwargs)
    elapsed = perf_counter() - start
    print(f"[done] {desc}: {elapsed:.1f}s")
    return result


def metadata_path(output_dir: Path, split_name: str) -> Path:
    return (
        output_dir
        / ARTIFACT_DIR_NAME
        / split_name
        / f"{split_name}_case11_metadata.json"
    )


def validate_metadata(metadata: dict[str, Any], output_dir: Path) -> None:
    expected_definition = case11_definition(output_dir)
    actual_definition = metadata.get("case11_definition")
    expected_hash = feature_policy_hash(output_dir)
    actual_hash = metadata.get("feature_policy_hash")
    if actual_definition != expected_definition or actual_hash != expected_hash:
        raise ValueError(
            "Existing Case11 artifact definition mismatch. "
            f"expected_definition={expected_definition}, actual_definition={actual_definition}, "
            f"expected_hash={expected_hash}, actual_hash={actual_hash}"
        )


def build_or_load_split(
    *,
    split_name: str,
    data_dir: Path,
    output_dir: Path,
    csv_pattern: str,
    max_files: int | None,
    reuse_numpy: bool,
    overwrite: bool,
    delete_parts: bool,
    merge_parts: bool,
) -> dict[str, Any]:
    return icu_loader.build_or_load_case11_split(
        split_name=split_name,
        data_dir=data_dir,
        output_dir=output_dir,
        csv_pattern=csv_pattern,
        max_files=max_files,
        reuse_numpy=reuse_numpy,
        overwrite=overwrite,
        delete_parts=delete_parts,
        merge_parts=merge_parts,
    )


def print_summary(metadata: dict[str, Any]) -> None:
    label_meta = metadata.get("label_transform_metadata") or {}
    definition = metadata.get("case11_definition") or {}
    merged = metadata.get("merged") or {}
    rows = int(metadata.get("rows", merged.get("rows", 0)))
    features = int(metadata.get("features", merged.get("features", len(metadata.get("feature_names", [])))))
    summary = {
        "case": CASE_NAME,
        "split": metadata["split"],
        "rows": rows,
        "positive_rows": metadata["positive_rows"],
        "negative_rows": metadata["negative_rows"],
        "feature_count": features,
        "static_current_feature_count": len(metadata.get("static_current_feature_names", [])),
        "dynamic_rolling_feature_count": len(metadata.get("dynamic_rolling_feature_names", [])),
        "categorical_onehot_feature_count": len(
            metadata.get("categorical_onehot_feature_names", [])
        ),
        "label_mode": label_meta.get("label_mode"),
        "target_definition_version": label_meta.get("target_definition_version"),
        "effective_window": label_meta.get("effective_window"),
        "dropped_rows_without_anchor": label_meta.get("dropped_rows_without_anchor"),
        "dropped_rows_time_mismatch": label_meta.get("dropped_rows_time_mismatch"),
        "dropped_rows_missing_anchor_target": label_meta.get(
            "dropped_rows_missing_anchor_target"
        ),
        "output_dir": definition.get("output_dir"),
        "artifact_format": metadata.get("artifact_format"),
        "part_count": len(metadata.get("part_metadata", [])),
        "merged_artifact": metadata.get("merged") is not None,
        "feature_policy_hash": metadata.get("feature_policy_hash"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# TODO: 데이터 컬럼 확인용 디버그 break point
def load_split_arrays(output_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    metadata = load_json(metadata_path(output_dir, split_name))
    merged = metadata["merged"]
    if merged is not None:
        return (
            np.load(merged["X"], mmap_mode="r"),
            np.load(merged["y"], mmap_mode="r"),
            np.load(merged["groups"], mmap_mode="r"),
        )

    part_metadata = metadata.get("part_metadata") or []
    if not part_metadata:
        raise ValueError(f"No part metadata found for split '{split_name}'.")
    X_parts = [np.load(item["x_path"], mmap_mode="r") for item in part_metadata]
    y_parts = [np.load(item["y_path"], mmap_mode="r") for item in part_metadata]
    group_parts = [np.load(item["groups_path"], mmap_mode="r") for item in part_metadata]
    return (
        np.concatenate(X_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        np.concatenate(group_parts, axis=0),
    )


def ensure_training_dependencies(*, require_optuna: bool) -> None:
    missing = []
    if XGBClassifier is None:
        missing.append("xgboost")
    if average_precision_score is None:
        missing.append("scikit-learn")
    if require_optuna and optuna is None:
        missing.append("optuna")
    if missing:
        raise ImportError(
            "Training dependencies are not installed: "
            f"{', '.join(missing)}. Dataset build mode does not require them."
        )


def load_split_metadata(output_dir: Path, split_name: str) -> dict[str, Any]:
    metadata = load_json(metadata_path(output_dir, split_name))
    validate_metadata(metadata, output_dir)
    return metadata


def load_train_validation_data(
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_metadata = load_split_metadata(output_dir, "train")
    validation_metadata = load_split_metadata(output_dir, "validation")
    if train_metadata["feature_names"] != validation_metadata["feature_names"]:
        raise ValueError("Train/validation feature name mismatch.")
    if train_metadata["feature_policy_hash"] != validation_metadata["feature_policy_hash"]:
        raise ValueError("Train/validation feature policy hash mismatch.")

    X_train, y_train, train_groups = load_split_arrays(output_dir, "train")
    X_validation, y_validation, validation_groups = load_split_arrays(output_dir, "validation")
    if X_train.shape[1] != X_validation.shape[1]:
        raise ValueError(
            f"Train/validation feature count mismatch: {X_train.shape[1]} vs {X_validation.shape[1]}"
        )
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


def compute_scale_pos_weight(y: np.ndarray) -> float:
    positive_count = int(np.sum(y == 1))
    negative_count = int(np.sum(y == 0))
    if positive_count == 0:
        raise ValueError("No positive rows in training target.")
    return float(negative_count / positive_count)


def suggest_xgb_params(trial, scale_pos_weight: float, n_jobs: int) -> dict[str, Any]:
    return {
        **BASE_XGB_PARAMS,
        "max_depth": trial.suggest_int("max_depth", 2, 4),
        "min_child_weight": trial.suggest_float("min_child_weight", 10.0, 80.0),
        "gamma": trial.suggest_float("gamma", 0.5, 8.0),
        "subsample": trial.suggest_float("subsample", 0.65, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.85),
        "reg_lambda": trial.suggest_float("reg_lambda", 3.0, 50.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
        "scale_pos_weight": scale_pos_weight,
        "n_jobs": n_jobs,
        "early_stopping_rounds": trial.suggest_int("early_stopping_rounds", 50, 100),
    }


def build_classifier(params: dict[str, Any], early_stopping_rounds: int):
    if XGBClassifier is None:
        raise ImportError("xgboost is not installed.")
    model_params = dict(params)
    model_early_stopping_rounds = int(
        model_params.pop("early_stopping_rounds", early_stopping_rounds)
    )
    return XGBClassifier(
        **model_params,
        early_stopping_rounds=model_early_stopping_rounds,
    )


def predict_probability(model, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError(f"Expected binary predict_proba output, got {proba.shape}")
    return np.asarray(proba[:, 1], dtype=float)


def binary_predictions(y_probability: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(y_probability, dtype=float) >= threshold).astype(np.int8)


def safe_roc_auc(y_true: np.ndarray, y_probability: np.ndarray) -> float | None:
    if roc_auc_score is None:
        raise ImportError("scikit-learn is not installed.")
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_probability))


def safe_auprc(y_true: np.ndarray, y_probability: np.ndarray) -> float | None:
    if average_precision_score is None:
        raise ImportError("scikit-learn is not installed.")
    if int(np.sum(y_true == 1)) == 0:
        return None
    return float(average_precision_score(y_true, y_probability))


def evaluate_binary(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = binary_predictions(y_probability, threshold)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(value) for value in cm.ravel()]
    return {
        "threshold": float(threshold),
        "auroc": safe_roc_auc(y_true, y_probability),
        "auprc": safe_auprc(y_true, y_probability),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "alert_rate": float(np.mean(y_pred == 1)),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def save_validation_predictions(
    output_dir: Path,
    groups: np.ndarray,
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> Path:
    path = output_dir / VALIDATION_PREDICTIONS_FILE_NAME
    frame = pd.DataFrame(
        {
            GROUP_COL: groups.astype(np.int64),
            "y_true": y_true.astype(np.int8),
            "y_probability": y_probability.astype(float),
            "y_pred": binary_predictions(y_probability, threshold),
        }
    )
    frame.to_csv(path, index=False)
    return path


def run_optuna(
    *,
    args: argparse.Namespace,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    scale_pos_weight: float,
    model_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if args.n_trials <= 0:
        raise ValueError("--n-trials must be a positive integer.")
    if optuna is None:
        raise ImportError("optuna is not installed.")

    def objective(trial) -> float:
        params = suggest_xgb_params(trial, scale_pos_weight, args.xgb_n_jobs)
        model = build_classifier(params, args.early_stopping_rounds)
        model.fit(
            X_train,
            y_train.astype(int),
            eval_set=[(X_validation, y_validation.astype(int))],
            verbose=False,
        )
        probability = predict_probability(model, X_validation)
        auprc = safe_auprc(y_validation, probability)
        auroc = safe_roc_auc(y_validation, probability)
        threshold_metrics = evaluate_binary(y_validation, probability, DEFAULT_THRESHOLD)
        trial.set_user_attr("auprc", auprc)
        trial.set_user_attr("auroc", auroc)
        trial.set_user_attr("precision_at_0_5", threshold_metrics["precision"])
        trial.set_user_attr("recall_at_0_5", threshold_metrics["recall"])
        trial.set_user_attr("f2_at_0_5", threshold_metrics["f2"])
        best_iteration = getattr(model, "best_iteration", None)
        if best_iteration is not None:
            trial.set_user_attr("best_iteration", int(best_iteration))
        if auprc is None:
            raise ValueError("Validation AUPRC is undefined.")
        return float(auprc)

    study = optuna.create_study(direction="maximize", study_name=args.optuna_study_name)
    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.optuna_timeout,
        show_progress_bar=False,
    )

    trials_rows = []
    for trial in study.trials:
        row = {"number": trial.number, "state": str(trial.state), "value": trial.value}
        row.update(trial.params)
        row.update({f"user_{key}": value for key, value in trial.user_attrs.items()})
        trials_rows.append(row)
    pd.DataFrame(trials_rows).to_csv(model_dir / "optuna_trials.csv", index=False)

    best_params = {**BASE_XGB_PARAMS, **dict(study.best_trial.params)}
    best_params["scale_pos_weight"] = scale_pos_weight
    best_params["n_jobs"] = args.xgb_n_jobs
    best_summary = {
        "study_name": args.optuna_study_name,
        "metric": "auprc",
        "direction": "maximize",
        "n_trials": int(len(study.trials)),
        "best_trial_number": int(study.best_trial.number),
        "best_value": float(study.best_value),
        "best_params": best_params,
        "best_trial_user_attrs": dict(study.best_trial.user_attrs),
    }
    write_json(model_dir / "optuna_best_params.json", best_params)
    write_json(model_dir / "optuna_study_summary.json", best_summary)
    return best_params, best_summary


# ---------------------------------------------------------------------------
# SHAP (XGBoost built-in TreeSHAP / pred_contribs) contribution artifacts.
# Logic ported from the Case10 trainer; no cross-module import is used.
# ---------------------------------------------------------------------------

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
                .sample(frac=1.0, random_state=RANDOM_SEED + group_idx)
                .tolist()
            )
            for stay_order, stay_id in enumerate(shuffled_stays):
                stay_candidates = candidates[candidates[GROUP_COL] == stay_id]
                selected_rows.append(
                    stay_candidates.sample(
                        n=1,
                        random_state=RANDOM_SEED + group_idx * 1000 + stay_order,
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
    model,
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
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """XGBoost built-in TreeSHAP (pred_contribs) global + per-case contributions."""
    if DMatrix is None:
        return {"enabled": False, "reason": "xgboost is not installed"}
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


def generate_case11_shap(
    args: argparse.Namespace,
    model,
    output_dir: Path,
    feature_names_list: list[str],
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    validation_groups: np.ndarray,
    validation_probability: np.ndarray,
) -> dict[str, Any]:
    """Compute and persist SHAP artifacts into the model result directory."""
    if getattr(args, "skip_shap", False):
        return {"enabled": False, "reason": "skipped by --skip-shap"}
    try:
        shap_output = run_timed_step(
            "compute TreeSHAP contributions",
            save_shap_summary,
            model,
            X_validation,
            feature_names_list,
            output_dir,
            groups=validation_groups,
            y_true=y_validation,
            y_probability=validation_probability,
            threshold=args.threshold,
            sample_size=args.shap_sample_size,
            max_windows_per_group=args.shap_max_windows_per_group,
            max_heatmap_stays=args.shap_max_heatmap_stays,
            global_top_n=args.shap_top_n,
            global_bottom_n=args.shap_bottom_n,
        )
    except Exception as exc:  # pragma: no cover - SHAP must not break the pipeline.
        shap_output = {"enabled": False, "reason": repr(exc)}
    write_json(
        output_dir / "shap_metadata.json",
        {
            "case_name": CASE_NAME,
            "target_col": TARGET_COL,
            "threshold": float(args.threshold),
            "shap": shap_output,
        },
    )
    return shap_output


def train_and_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    ensure_training_dependencies(require_optuna=True)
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

    best_params, optuna_summary = run_optuna(
        args=args,
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        scale_pos_weight=scale_pos_weight,
        model_dir=model_dir,
    )

    model = build_classifier(best_params, args.early_stopping_rounds)
    model.fit(
        X_train,
        y_train.astype(int),
        eval_set=[(X_validation, y_validation.astype(int))],
        verbose=True,
    )

    validation_probability = predict_probability(model, X_validation)
    metrics = {
        "validation": evaluate_binary(y_validation, validation_probability, args.threshold)
    }
    prediction_path = save_validation_predictions(
        model_dir,
        validation_groups,
        y_validation,
        validation_probability,
        args.threshold,
    )

    model_path = model_dir / MODEL_FILE_NAME
    model.save_model(model_path)

    shap_output = generate_case11_shap(
        args,
        model,
        model_dir,
        train_metadata["feature_names"],
        X_validation,
        y_validation,
        validation_groups,
        validation_probability,
    )

    train_label_meta = train_metadata.get("label_transform_metadata") or {}
    validation_label_meta = validation_metadata.get("label_transform_metadata") or {}
    train_merged = train_metadata.get("merged") or {}
    validation_merged = validation_metadata.get("merged") or {}
    run_metadata = {
        "case_name": CASE_NAME,
        "model_type": "XGBClassifier",
        "target_col": TARGET_COL,
        "source_target_col": SOURCE_TARGET_COL,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "input_window": INPUT_WINDOW,
        "effective_window": EFFECTIVE_WINDOW,
        "input_output_alignment": validation_label_meta.get("input_output_alignment"),
        "label_formula": validation_label_meta.get("label_formula"),
        "output_dir": str(args.output_dir),
        "model_dir": str(model_dir),
        "model_json": str(model_path),
        "validation_predictions": str(prediction_path),
        "train_rows": int(train_metadata.get("rows", train_merged.get("rows", 0))),
        "validation_rows": int(validation_metadata.get("rows", validation_merged.get("rows", 0))),
        "train_positive_rows": int(train_metadata["positive_rows"]),
        "validation_positive_rows": int(validation_metadata["positive_rows"]),
        "feature_count": int(train_metadata.get("features", train_merged.get("features", 0))),
        "feature_policy_hash": train_metadata["feature_policy_hash"],
        "scale_pos_weight": float(scale_pos_weight),
        "threshold": float(args.threshold),
        "optuna_used": True,
        "optuna_trials": int(args.n_trials),
        "optuna_timeout": args.optuna_timeout,
        "optuna_summary": optuna_summary,
        "selected_xgb_params": best_params,
        "train_label_transform": train_label_meta,
        "validation_label_transform": validation_label_meta,
        "shap": shap_output,
    }
    write_json(model_dir / METRICS_FILE_NAME, metrics)
    write_json(model_dir / RUN_METADATA_FILE_NAME, run_metadata)
    write_json(
        model_dir / "feature_metadata.json",
        {
            "feature_names": train_metadata["feature_names"],
            "static_current_cols": STATIC_CURRENT_COLS,
            "dynamic_rolling_cols": DYNAMIC_ROLLING_COLS,
            "categorical_onehot_cols": CATEGORICAL_ONEHOT_COLS,
            "category_levels": CATEGORY_LEVELS,
            "feature_policy_hash": train_metadata["feature_policy_hash"],
        },
    )
    print(json.dumps(run_metadata, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return run_metadata


def evaluate_existing_model(args: argparse.Namespace) -> dict[str, Any]:
    ensure_training_dependencies(require_optuna=False)
    model_dir = args.output_dir / MODEL_DIR_NAME
    model_path = model_dir / MODEL_FILE_NAME
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    validation_metadata = load_split_metadata(args.output_dir, "validation")
    X_validation, y_validation, validation_groups = load_split_arrays(
        args.output_dir,
        "validation",
    )
    model = XGBClassifier()
    model.load_model(model_path)
    validation_probability = predict_probability(model, X_validation)
    metrics = {
        "validation": evaluate_binary(y_validation, validation_probability, args.threshold)
    }
    prediction_path = save_validation_predictions(
        model_dir,
        validation_groups,
        y_validation,
        validation_probability,
        args.threshold,
    )
    validation_merged = validation_metadata.get("merged") or {}
    result = {
        "case_name": CASE_NAME,
        "model_json": str(model_path),
        "validation_predictions": str(prediction_path),
        "validation_rows": int(validation_metadata.get("rows", validation_merged.get("rows", 0))),
        "validation_positive_rows": int(validation_metadata["positive_rows"]),
        "feature_policy_hash": validation_metadata["feature_policy_hash"],
        "threshold": float(args.threshold),
        "metrics": metrics,
    }
    write_json(model_dir / METRICS_FILE_NAME, metrics)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def print_loaded_summary(output_dir: Path, split_names: list[str]) -> None:
    rows: list[dict[str, Any]] = []
    for split_name in split_names:
        metadata = load_json(metadata_path(output_dir, split_name))
        merged = metadata.get("merged") or {}
        row_count = int(metadata.get("rows", merged.get("rows", 0)))
        feature_count = int(metadata.get("features", merged.get("features", 0)))
        rows.append(
            {
                "case": CASE_NAME,
                "split": split_name,
                "X_shape": [row_count, feature_count],
                "y_shape": [row_count],
                "groups_shape": [row_count],
                "positive_rows": int(metadata["positive_rows"]),
                "artifact_format": metadata.get("artifact_format"),
                "part_count": len(metadata.get("part_metadata", [])),
                "merged_artifact": metadata.get("merged") is not None,
                "feature_policy_hash": metadata.get("feature_policy_hash"),
            }
        )
    print(json.dumps({"loaded_arrays": rows}, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split_specs = []
    if args.mode in ("all", "build"):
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
                delete_parts=args.delete_parts,
                merge_parts=args.merge_parts,
            )
            print_summary(metadata)

        print_loaded_summary(args.output_dir, [split_name for split_name, _ in split_specs])

        if args.mode == "build":
            return

    if args.mode in ("all", "train"):
        train_and_evaluate(args)
    elif args.mode == "evaluate":
        evaluate_existing_model(args)


if __name__ == "__main__":
    main()
