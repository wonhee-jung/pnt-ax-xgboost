#!/usr/bin/env python3
"""
Train Case5 XGBClassifier for tgt_unexp_death from v17 train/validation folders.

This script follows codex_md/xgboost_case5_v17_unexp_death_large_split_design.md
but uses the scikit-learn XGBClassifier wrapper requested for this experiment.
It builds numeric rolling-moment NumPy artifacts from whole CSV part files under
sample/v17/train and sample/v17/validation, then trains a binary classifier.

N_TRIALS controls the smoke-test scope, not Optuna trials:
  5     -> use the first 5 train files and first 5 validation files
  "ALL" -> use every file in both folders
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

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

import prepare_xgboost_case5_numpy_dataset as case5_numpy
import xgboost_pipeline_utils as pipeline_utils

try:
    import optuna
except ImportError:
    optuna = None


N_TRIALS: int | str = 5

TARGET_COL = "tgt_unexp_death"
GROUP_COL = "stay_id"
CSV_PATTERN = "v17_part_*.csv"
SEED = 42
DEFAULT_THRESHOLD = 0.5
CLASS_LABELS = [0, 1]

TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
OUTPUT_DIR = Path("outputs/outputs_xgboost_tgt_unexp_death_case5_xgbclassifier")
ARTIFACT_DIR_NAME = "numpy_dataset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Case5 XGBClassifier on sample/v17 train/validation folders."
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
            "Comma-separated rolling features to materialize. "
            "Use e.g. mean,latest,delta for low-disk runs."
        ),
    )
    parser.add_argument(
        "--delete-numpy-parts",
        action="store_true",
        help="Delete per-CSV part .npy files after merged X/y/groups arrays are written.",
    )
    parser.add_argument(
        "--max-train-files",
        type=int,
        default=None,
        help="Override N_TRIALS for train files. Omit to use N_TRIALS.",
    )
    parser.add_argument(
        "--max-validation-files",
        type=int,
        default=None,
        help="Override N_TRIALS for validation files. Omit to use N_TRIALS.",
    )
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
    parser.add_argument(
        "--use-optuna",
        action="store_true",
        help="Tune XGBoost hyperparameters with Optuna before final training.",
    )
    parser.add_argument(
        "--optuna-trials",
        type=int,
        default=30,
        help="Number of Optuna trials when --use-optuna is enabled.",
    )
    parser.add_argument(
        "--optuna-timeout",
        type=int,
        default=None,
        help="Optional Optuna timeout in seconds.",
    )
    parser.add_argument(
        "--optuna-study-name",
        default="case5_tgt_unexp_death_xgbclassifier",
        help="Optuna study name used in logs and saved metadata.",
    )
    parser.add_argument(
        "--optuna-metric",
        default="auprc",
        choices=["auprc", "roc_auc"],
        help="Validation metric that Optuna maximizes.",
    )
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


def list_split_files(data_dir: Path, csv_pattern: str, max_files: int | None) -> list[Path]:
    return pipeline_utils.list_csv_files(data_dir, csv_pattern, max_files)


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
    moment_features: tuple[pipeline_utils.MomentOffset, ...],
    delete_numpy_parts: bool,
    reuse_numpy: bool,
) -> dict:
    split_output_dir = output_dir / ARTIFACT_DIR_NAME / split_name
    metadata_path = split_output_dir / f"{split_name}_numpy_dataset_metadata.json"
    if reuse_numpy and metadata_path.exists():
        return pipeline_utils.load_json(metadata_path)

    split_output_dir.mkdir(parents=True, exist_ok=True)
    builder = pipeline_utils.SequentialNumpyDatasetBuilder(
        output_dir=split_output_dir,
        group_col=case5_numpy.GROUP_COL,
        time_col=case5_numpy.TIME_COL,
        target_col=TARGET_COL,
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
        "case": "case5_xgbclassifier",
        "split": split_name,
        "data_dir": str(csv_files[0].parent) if csv_files else "",
        "csv_pattern": CSV_PATTERN,
        "file_count": len(csv_files),
        "csv_files": [str(path) for path in csv_files],
        **builder.metadata(merged),
    }
    pipeline_utils.write_json(metadata_path, metadata)
    return metadata


def load_xy(metadata: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    merged = metadata["merged"]
    X = np.load(merged["X"], mmap_mode="r")
    y = np.load(merged["y"], mmap_mode="r")
    groups = np.load(merged["groups"], mmap_mode="r")
    return X, y, groups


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
) -> tuple[float, dict]:
    thresholds = np.linspace(0.0, 1.0, n_trials)
    trials = pd.DataFrame(
        [threshold_scores(y_true, y_probability, threshold) for threshold in thresholds]
    )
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
    pipeline_utils.write_json(output_dir / "threshold_optimization.json", summary)
    return float(summary["selected_threshold"]), summary


def evaluate_binary(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> dict:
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


def evaluate_stay_level(
    groups: np.ndarray,
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
    output_dir: Path,
) -> dict:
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
    matrix = confusion_matrix(y_stay, pred_stay, labels=CLASS_LABELS)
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
        "confusion_matrix_labels": CLASS_LABELS,
        "confusion_matrix": matrix.tolist(),
    }


def save_confusion_matrix_plot(path: Path, metrics: dict, title: str) -> None:
    pipeline_utils.prepare_matplotlib()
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
    pipeline_utils.prepare_matplotlib()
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
            "y_pred_default_0_5": binary_predictions(y_probability, DEFAULT_THRESHOLD),
            "y_pred_tuned": binary_predictions(y_probability, threshold),
        }
    )
    frame.to_csv(output_dir / "validation_predictions.csv", index=False)


def select_shap_sample_indices(
    y_true: np.ndarray | None,
    row_count: int,
    sample_size: int,
    random_state: int,
) -> np.ndarray:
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


def binary_shap_group_names() -> list[str]:
    return [
        "correct_class_0",
        "correct_class_1",
        "error_true_0_pred_1",
        "error_true_1_pred_0",
    ]


def binary_shap_group_name(y_true: int, y_pred: int) -> str:
    if y_true == y_pred:
        return f"correct_class_{y_true}"
    return f"error_true_{y_true}_pred_{y_pred}"


def safe_filename_value(value) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value)).strip("_")


def selected_binary_shap_plot_path(output_dir: Path, row: pd.Series) -> Path:
    y_true = int(row["y_true"])
    y_pred = int(row["y_pred"])
    if y_true == y_pred:
        directory = output_dir / "pred_success_shap" / f"class{y_true}"
    else:
        directory = output_dir / "pred_failed_shap" / "diff_1" / (
            f"class{y_true}_class{y_pred}"
        )
    filename = (
        f"stay_{safe_filename_value(row[GROUP_COL])}_"
        f"row_{int(row['row_index'])}_"
        f"true_{y_true}_pred_{y_pred}_top20.png"
    )
    return directory / filename


def build_binary_shap_result_frame(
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
        binary_shap_group_name(int(true), int(pred))
        for true, pred in zip(y_true_array, y_pred_array)
    ]
    return frame


def select_binary_windows_for_shap(
    window_result: pd.DataFrame,
    max_windows_per_group: int,
) -> tuple[pd.DataFrame, dict]:
    selected_groups = []
    selection_summary = {}
    for group_idx, group_name in enumerate(binary_shap_group_names()):
        candidates = window_result[window_result["group"] == group_name].copy()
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
                selected_row = stay_candidates.sample(
                    n=1,
                    random_state=SEED + group_idx * 1000 + stay_order,
                )
                selected_rows.append(selected_row)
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
        else window_result.iloc[0:0].copy()
    )
    return selected_windows, selection_summary


def save_single_binary_shap_plot(
    path: Path,
    row: pd.Series,
    feature_names: list[str],
    contributions: np.ndarray,
    top_n: int = 20,
) -> None:
    pipeline_utils.prepare_matplotlib()
    import matplotlib.pyplot as plt

    contribution_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "contribution": contributions,
                "abs_contribution": np.abs(contributions),
            }
        )
        .sort_values("abs_contribution", ascending=False)
        .head(top_n)
        .iloc[::-1]
    )
    colors = np.where(contribution_df["contribution"] >= 0, "#c0392b", "#2f6f8f")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(contribution_df["feature"], contribution_df["contribution"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Contribution to death log-odds")
    ax.set_title(
        "SHAP contribution "
        f"stay={row[GROUP_COL]} "
        f"true={int(row['y_true'])} pred={int(row['y_pred'])}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_selected_binary_shap_outputs(
    selected_windows: pd.DataFrame,
    feature_contribs: np.ndarray,
    shap_indices: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
) -> dict:
    selected_windows_path = output_dir / "xgboost_selected_windows.csv"
    selected_columns = [
        "group",
        GROUP_COL,
        "row_index",
        "y_true",
        "y_probability",
        "y_pred",
        "abs_error",
    ]
    selected_windows[selected_columns].to_csv(selected_windows_path, index=False)

    row_position = {int(row_idx): pos for pos, row_idx in enumerate(shap_indices)}
    long_rows = []
    plot_paths = []
    for _, row in selected_windows.iterrows():
        row_index = int(row["row_index"])
        if row_index not in row_position:
            continue
        row_contribs = feature_contribs[row_position[row_index]]
        long_rows.append(
            pd.DataFrame(
                {
                    "group": row["group"],
                    GROUP_COL: row[GROUP_COL],
                    "row_index": row_index,
                    "y_true": int(row["y_true"]),
                    "y_probability": float(row["y_probability"]),
                    "y_pred": int(row["y_pred"]),
                    "abs_error": int(row["abs_error"]),
                    "feature": feature_names,
                    "contribution": row_contribs,
                    "abs_contribution": np.abs(row_contribs),
                }
            )
        )
        plot_path = selected_binary_shap_plot_path(output_dir, row)
        save_single_binary_shap_plot(plot_path, row, feature_names, row_contribs)
        plot_paths.append(str(plot_path))

    selected_contribs_path = output_dir / "xgboost_pred_contribs_selected_windows.csv"
    if long_rows:
        pd.concat(long_rows, ignore_index=True).to_csv(
            selected_contribs_path,
            index=False,
        )
    else:
        pd.DataFrame(
            columns=[
                "group",
                GROUP_COL,
                "row_index",
                "y_true",
                "y_probability",
                "y_pred",
                "abs_error",
                "feature",
                "contribution",
                "abs_contribution",
            ]
        ).to_csv(selected_contribs_path, index=False)

    return {
        "selected_window_count": int(len(selected_windows)),
        "selected_window_csv": str(selected_windows_path),
        "selected_window_contribution_csv": str(selected_contribs_path),
        "plot_root_success": str(output_dir / "pred_success_shap"),
        "plot_root_failed": str(output_dir / "pred_failed_shap"),
        "plot_count": int(len(plot_paths)),
        "plot_examples": plot_paths[:5],
    }


def save_shap_summary_binary(
    model: XGBClassifier,
    X: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
    *,
    groups: np.ndarray | None = None,
    y_true: np.ndarray | None = None,
    y_probability: np.ndarray | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    sample_size: int = 20000,
    max_windows_per_group: int = 10,
    max_heatmap_stays: int = 40,
    global_top_n: int = 20,
    global_bottom_n: int = 20,
    random_state: int = SEED,
) -> dict:
    pipeline_utils.prepare_matplotlib()
    import matplotlib.pyplot as plt

    row_count = int(X.shape[0])
    if row_count == 0:
        return {"enabled": False, "reason": "empty input"}
    if groups is None or y_true is None or y_probability is None:
        return {
            "enabled": False,
            "reason": "groups, y_true, and y_probability are required",
        }
    if not (row_count == len(groups) == len(y_true) == len(y_probability)):
        return {
            "enabled": False,
            "reason": (
                "length mismatch: "
                f"X={row_count}, groups={len(groups)}, "
                f"y_true={len(y_true)}, y_probability={len(y_probability)}"
            ),
        }
    try:
        window_result = build_binary_shap_result_frame(
            groups,
            y_true,
            y_probability,
            threshold,
        )
        selected_windows, selection_summary = select_binary_windows_for_shap(
            window_result,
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
        dmatrix = DMatrix(X_for_shap)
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
        ax.set_title("XGBoost Built-in SHAP Contributions")
        ax.set_xlabel("Mean absolute contribution to death log-odds")
        fig.tight_layout()
        fig.savefig(top_plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        bottom_features = importance.tail(global_bottom_n)
        bottom_plot_path = (
            output_dir / f"xgboost_pred_contribs_bottom{global_bottom_n}.png"
        )
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(bottom_features["feature"], bottom_features["mean_abs_contribution"])
        ax.set_title("XGBoost Built-in SHAP Contributions, Bottom Features")
        ax.set_xlabel("Mean absolute contribution to death log-odds")
        fig.tight_layout()
        fig.savefig(bottom_plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        sample_path = output_dir / "xgboost_pred_contribs_sample.csv"
        sample = pd.DataFrame(feature_contribs, columns=feature_names)
        sample.insert(0, "row_index", shap_indices)
        sample.insert(1, GROUP_COL, np.asarray(groups)[shap_indices])
        sample.insert(2, "y_true", np.asarray(y_true)[shap_indices].astype(int))
        sample.insert(
            3,
            "y_probability",
            np.asarray(y_probability)[shap_indices].astype(float),
        )
        sample.insert(
            4,
            "y_pred",
            binary_predictions(np.asarray(y_probability)[shap_indices], threshold),
        )
        sample["bias"] = bias_values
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
                        "mean_abs_contribution": np.abs(
                            stay_feature_contribs.to_numpy()
                        ).mean(axis=0),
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

        heatmap_path = (
            output_dir
            / f"xgboost_pred_contribs_by_stay_top{global_top_n}_heatmap.png"
        )
        top_features_for_heatmap = importance.head(global_top_n)["feature"].tolist()
        if len(selected_windows):
            heatmap_stays = (
                selected_windows[GROUP_COL]
                .drop_duplicates()
                .tolist()
            )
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
        ax.set_title("XGBoost Built-in SHAP Contributions by stay_id")
        ax.set_xlabel(GROUP_COL)
        ax.set_ylabel("feature")
        ax.set_xticks(np.arange(heatmap_data.shape[1]), heatmap_data.columns, rotation=90)
        ax.set_yticks(np.arange(heatmap_data.shape[0]), heatmap_data.index)
        fig.tight_layout()
        fig.savefig(heatmap_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        selected_window_output = save_selected_binary_shap_outputs(
            selected_windows,
            feature_contribs,
            shap_indices,
            feature_names,
            output_dir,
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
            "group_selection_summary": selection_summary,
            "bias_mean": float(np.mean(bias_values)),
        }
    except Exception as exc:
        return {"enabled": False, "reason": repr(exc)}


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


def optuna_objective(
    trial,
    *,
    args: argparse.Namespace,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    scale_pos_weight: float,
) -> float:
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
    validation_probability = predict_probability(model, X_validation)
    auprc = safe_auprc(y_validation, validation_probability)
    roc_auc = safe_roc_auc(y_validation, validation_probability)
    default_metrics = threshold_scores(
        y_validation,
        validation_probability,
        DEFAULT_THRESHOLD,
    )
    best_iteration = getattr(model, "best_iteration", None)
    if best_iteration is None:
        best_iteration = getattr(model, "best_iteration_", None)

    trial.set_user_attr("auprc", auprc)
    trial.set_user_attr("roc_auc", roc_auc)
    trial.set_user_attr("precision_at_0_5", default_metrics["precision"])
    trial.set_user_attr("recall_at_0_5", default_metrics["recall"])
    trial.set_user_attr("f2_at_0_5", default_metrics["f2"])
    if best_iteration is not None:
        trial.set_user_attr("best_iteration", int(best_iteration))

    if args.optuna_metric == "roc_auc":
        score = roc_auc
    else:
        score = auprc
    if score is None:
        raise ValueError(
            f"Optuna metric '{args.optuna_metric}' is undefined for this validation split."
        )
    return float(score)


def run_optuna(
    *,
    args: argparse.Namespace,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    scale_pos_weight: float,
    output_dir: Path,
) -> tuple[dict[str, float | int], dict[str, object]]:
    if optuna is None:
        raise ImportError(
            "Optuna is not installed. Install optuna or rerun without --use-optuna."
        )

    study = optuna.create_study(
        direction="maximize",
        study_name=args.optuna_study_name,
    )
    study.optimize(
        lambda trial: optuna_objective(
            trial,
            args=args,
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation,
            scale_pos_weight=scale_pos_weight,
        ),
        n_trials=args.optuna_trials,
        timeout=args.optuna_timeout,
        show_progress_bar=False,
    )

    trials_rows = []
    for trial in study.trials:
        row = {
            "number": trial.number,
            "state": str(trial.state),
            "value": trial.value,
        }
        row.update(trial.params)
        row.update({f"user_{key}": value for key, value in trial.user_attrs.items()})
        trials_rows.append(row)
    trials_df = pd.DataFrame(trials_rows)
    trials_df.to_csv(output_dir / "optuna_trials.csv", index=False)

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
    pipeline_utils.write_json(output_dir / "optuna_best_params.json", best_params)
    pipeline_utils.write_json(output_dir / "optuna_study_summary.json", best_summary)
    return best_params, best_summary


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
        train_files = list_split_files(args.train_dir, args.csv_pattern, max_train_files)
        validation_files = list_split_files(
            args.validation_dir,
            args.csv_pattern,
            max_validation_files,
        )
        print(f"train files: {len(train_files)}")
        print(f"validation files: {len(validation_files)}")

    with pipeline_utils.timed_step("Infer Case5 numeric feature columns"):
        static_cols, dynamic_cols, usecols = case5_numpy.infer_feature_columns(train_files[0])

    with pipeline_utils.timed_step("Build train NumPy dataset"):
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

    with pipeline_utils.timed_step("Build validation NumPy dataset"):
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

    with pipeline_utils.timed_step("Load NumPy memmaps"):
        X_train, y_train, _ = load_xy(train_metadata)
        X_validation, y_validation, validation_groups = load_xy(validation_metadata)

    scale_pos_weight = positive_weight_from_y(y_train)
    optuna_summary = None
    if args.use_optuna:
        with pipeline_utils.timed_step("Run Optuna hyperparameter search"):
            best_optuna_params, optuna_summary = run_optuna(
                args=args,
                X_train=X_train,
                y_train=y_train,
                X_validation=X_validation,
                y_validation=y_validation,
                scale_pos_weight=scale_pos_weight,
                output_dir=args.output_dir,
            )
        model = build_classifier_from_params(
            best_optuna_params,
            device=args.device,
            scale_pos_weight=scale_pos_weight,
            early_stopping_rounds=args.early_stopping_rounds,
        )
        selected_xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            **best_optuna_params,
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

    with pipeline_utils.timed_step("Train XGBClassifier"):
        model.fit(
            X_train,
            y_train.astype(int),
            eval_set=[(X_validation, y_validation.astype(int))],
            verbose=True,
        )

    with pipeline_utils.timed_step("Predict validation probabilities"):
        validation_probability = predict_probability(model, X_validation)

    with pipeline_utils.timed_step("Tune binary threshold"):
        threshold, threshold_summary = tune_threshold(
            y_validation,
            validation_probability,
            args.threshold_trials,
            args.recall_target,
            args.output_dir,
        )

    with pipeline_utils.timed_step("Evaluate metrics"):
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

    with pipeline_utils.timed_step("Save metric plots"):
        save_confusion_matrix_plot(
            args.output_dir / "confusion_matrix_default_threshold.png",
            metrics["default_threshold"],
            "Case5 Default Threshold Confusion Matrix",
        )
        save_confusion_matrix_plot(
            args.output_dir / "confusion_matrix_tuned_threshold.png",
            metrics["tuned_threshold"],
            "Case5 Tuned Threshold Confusion Matrix",
        )
        save_auc_curves(
            args.output_dir / "auc_roc_pr_curves.png",
            y_validation,
            validation_probability,
        )

    with pipeline_utils.timed_step("Save artifacts"):
        model_path = args.output_dir / "xgboost_tgt_unexp_death_case5.json"
        model.save_model(model_path)
        joblib.dump(
            {
                "model": model,
                "feature_names": train_metadata["feature_names"],
                "feature_index": train_metadata["feature_index"],
                "threshold": threshold,
                "target": TARGET_COL,
            },
            args.output_dir / "xgboost_tgt_unexp_death_case5.joblib",
        )
        save_validation_predictions(
            args.output_dir,
            validation_groups,
            y_validation,
            validation_probability,
            threshold,
        )

    run_metadata = {
        "case_name": "case5_tgt_unexp_death_xgbclassifier",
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
        "train_positive_rows": int(train_metadata["positive_rows"]),
        "validation_positive_rows": int(validation_metadata["positive_rows"]),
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
        },
    )

    print("Training complete")
    print(json.dumps(run_metadata, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
