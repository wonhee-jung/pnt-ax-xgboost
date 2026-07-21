#!/usr/bin/env python3
'''
sample/v16/icu_training_data_v16.csv 샘플 데이터로 XGBoost Case4 학습
주요 사항
- Case2 설계/실행 구조를 기준으로 사용
- Case3의 24시간 대표값 + 수치형 skew/kurt feature 사용
- tgt_unexp_death 24시간 사망 라벨을 이진분류 타겟으로 사용
- XGBClassifier(binary:logistic) 사용
- Optuna로 XGBoost 파라미터와 scale_pos_weight 탐색
- validation probability 고정 후 binary threshold 최적화

dasdas
'''

from __future__ import annotations

import argparse
import json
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
from sklearn.model_selection import train_test_split
from xgboost import DMatrix, XGBClassifier

import train_xgboost_tgt_fut_rg_clinical_case2 as case2
import train_xgboost_tgt_fut_rg_clinical_case3 as case3
import xgboost_pipeline_utils as pipeline_utils

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = case2.tqdm


TARGET_COL = "tgt_unexp_death"
CASE_NAME = "case4_tgt_unexp_death_classifier"
CASE_DESCRIPTION = (
    "Rolling masking + 24h representative summary + numeric skew/kurt moments "
    "+ XGBClassifier 24h death prediction"
)
SEED = 42
CLASS_LABELS = [0, 1]
DEFAULT_THRESHOLD = 0.5

CSV_PATH = Path("sample/v16/icu_training_data_v16.csv")
OUTPUT_DIR = Path("outputs/outputs_xgboost_tgt_unexp_death_case4")
SPLIT_TRAIN_PATH = Path("sample/v16/train_icu_training_data_v16_case4_death.csv")
SPLIT_VALIDATION_PATH = Path("sample/v16/validation_icu_training_data_v16_case4_death.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Case4 XGBClassifier for tgt_unexp_death."
    )
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--train-split-csv", type=Path, default=SPLIT_TRAIN_PATH)
    parser.add_argument("--validation-split-csv", type=Path, default=SPLIT_VALIDATION_PATH)
    parser.add_argument("--validation-size", type=float, default=0.20)
    parser.add_argument(
        "--no-optuna",
        action="store_true",
        help="Disable Optuna. Uses scale_pos_weight=negative/positive.",
    )
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--optuna-timeout", type=int, default=None)
    parser.add_argument(
        "--optuna-objective",
        choices=["auprc", "f2", "recall_precision"],
        default="auprc",
    )
    parser.add_argument("--threshold-trials", type=int, default=1001)
    parser.add_argument("--recall-target", type=float, default=0.80)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-shap", action="store_true")
    return parser.parse_args()


def configure_case4() -> None:
    case3.configure_case3()
    case2.TARGET_COL = TARGET_COL
    case2.CASE_NAME = CASE_NAME
    case2.CASE_DESCRIPTION = CASE_DESCRIPTION
    case2.OUTPUT_DIR = OUTPUT_DIR
    case2.CLASS_LABELS = CLASS_LABELS


def timed_step(name: str):
    return pipeline_utils.timed_step(name, writer=tqdm.write)


def load_dataset(csv_path: Path) -> pd.DataFrame:
    return pipeline_utils.load_dataset(csv_path, TARGET_COL)


def split_by_stay_id_stratified(
    df: pd.DataFrame,
    validation_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if validation_size <= 0 or validation_size >= 1:
        raise ValueError("validation_size must be greater than 0 and less than 1.")

    stay_target = df.groupby("stay_id", sort=True)[TARGET_COL].max().astype(int)
    positive_stays = stay_target[stay_target == 1].index.to_numpy()
    negative_stays = stay_target[stay_target == 0].index.to_numpy()

    if len(positive_stays) < 2:
        raise ValueError("Need at least two positive stays for stratified split.")

    validation_positive_count = max(1, int(round(len(positive_stays) * validation_size)))
    validation_positive_count = min(validation_positive_count, len(positive_stays) - 1)

    validation_negative_count = max(1, int(round(len(negative_stays) * validation_size)))
    validation_negative_count = min(validation_negative_count, len(negative_stays) - 1)

    train_pos, validation_pos = train_test_split(
        np.sort(positive_stays),
        test_size=validation_positive_count,
        random_state=SEED,
        shuffle=True,
    )
    train_neg, validation_neg = train_test_split(
        np.sort(negative_stays),
        test_size=validation_negative_count,
        random_state=SEED,
        shuffle=True,
    )

    train_stays = set(train_pos.tolist()) | set(train_neg.tolist())
    validation_stays = set(validation_pos.tolist()) | set(validation_neg.tolist())
    train_df = df[df["stay_id"].isin(train_stays)].copy()
    validation_df = df[df["stay_id"].isin(validation_stays)].copy()
    return train_df, validation_df


def load_or_create_split_datasets(
    csv_path: Path,
    train_split_csv: Path,
    validation_split_csv: Path,
    validation_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if train_split_csv.exists() and validation_split_csv.exists():
        with timed_step("Load existing train/validation split CSVs"):
            train_df = load_dataset(train_split_csv)
            validation_df = load_dataset(validation_split_csv)
        return train_df, validation_df, "existing_train_validation_csv"

    with timed_step("Load source CSV"):
        df = load_dataset(csv_path)

    with timed_step("Split train/validation by stay_id with death stratification"):
        train_df, validation_df = split_by_stay_id_stratified(df, validation_size)

    with timed_step("Write split CSV files"):
        train_df.to_csv(train_split_csv, index=False)
        validation_df.to_csv(validation_split_csv, index=False)

    return train_df, validation_df, "created_from_source_csv"


def xgb_classifier_option(scale_pos_weight: float, device: str) -> dict:
    return {
        "objective": "binary:logistic",
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "max_depth": 3,
        "min_child_weight": 20,
        "gamma": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_lambda": 10.0,
        "reg_alpha": 0.0,
        "scale_pos_weight": float(scale_pos_weight),
        "eval_metric": "aucpr",
        "early_stopping_rounds": 40,
        "tree_method": "hist",
        "device": device,
        "enable_categorical": True,
        "random_state": SEED,
        "n_jobs": -1,
    }


def positive_weight_from_counts(y: pd.Series) -> float:
    positive_count = int((y == 1).sum())
    negative_count = int((y == 0).sum())
    if positive_count == 0:
        raise ValueError("No positive rows in training target.")
    return float(negative_count / positive_count)


def build_xgb_classifier(params: dict, show_progress: bool) -> XGBClassifier:
    model_params = dict(params)
    n_estimators = int(model_params["n_estimators"])
    if show_progress:
        model_params["callbacks"] = [
            pipeline_utils.TqdmTrainingCallback(
                n_estimators,
                "Train XGBoost classifier rounds",
            )
        ]
    return XGBClassifier(**model_params)


def fit_classifier(
    params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    show_progress: bool,
) -> XGBClassifier:
    model = build_xgb_classifier(params, show_progress=show_progress)
    model.fit(
        X_train,
        y_train.astype(int),
        eval_set=[(X_validation, y_validation.astype(int))],
        verbose=False,
    )
    model.set_params(callbacks=None)
    return model


def predict_probability(model: XGBClassifier, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError(f"Expected binary predict_proba output, got {proba.shape}")
    return np.asarray(proba[:, 1], dtype=float)


def binary_predictions(y_probability: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(y_probability, dtype=float) >= threshold).astype(int)


def safe_roc_auc(y_true: pd.Series, y_probability: np.ndarray) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(roc_auc_score(y_true, y_probability))


def safe_auprc(y_true: pd.Series, y_probability: np.ndarray) -> float | None:
    if int((y_true == 1).sum()) == 0:
        return None
    return float(average_precision_score(y_true, y_probability))


def threshold_scores(
    y_true: pd.Series,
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


def search_binary_thresholds(
    y_true: pd.Series,
    y_probability: np.ndarray,
    n_trials: int,
    recall_target: float,
) -> tuple[float, pd.DataFrame, dict]:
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

    best_threshold = float(best_f2_row["threshold"])
    threshold_summary = {
        "default_threshold": DEFAULT_THRESHOLD,
        "selected_threshold": best_threshold,
        "selection_rule": "max_f2_then_precision",
        "best_f2": best_f2_row.to_dict(),
        "recall_target": float(recall_target),
        "best_recall_constrained": recall_row.to_dict(),
    }
    return best_threshold, trials, threshold_summary


def tune_binary_threshold(
    y_true: pd.Series,
    y_probability: np.ndarray,
    n_trials: int,
    recall_target: float,
    output_dir: Path,
) -> tuple[float, pd.DataFrame, dict]:
    best_threshold, trials, threshold_summary = search_binary_thresholds(
        y_true,
        y_probability,
        n_trials,
        recall_target,
    )
    trials.to_csv(output_dir / "threshold_optimization_trials.csv", index=False)
    pipeline_utils.write_json(output_dir / "threshold_optimization.json", threshold_summary)
    return best_threshold, trials, threshold_summary


def evaluate_binary(
    y_true: pd.Series,
    y_probability: np.ndarray,
    threshold: float,
) -> dict:
    y_pred = binary_predictions(y_probability, threshold)
    labels = CLASS_LABELS
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    metrics = {
        "target": TARGET_COL,
        "threshold": float(threshold),
        "positive_row_count": int((y_true == 1).sum()),
        "negative_row_count": int((y_true == 0).sum()),
        "positive_rate": float((y_true == 1).mean()),
        "roc_auc": safe_roc_auc(y_true, y_probability),
        "auprc": safe_auprc(y_true, y_probability),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "alert_rate": float(np.mean(y_pred)),
        "confusion_matrix_labels": labels,
        "confusion_matrix": matrix.tolist(),
    }
    tn, fp, fn, tp = matrix.ravel()
    metrics.update(
        {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
            "negative_predictive_value": float(tn / (tn + fn)) if (tn + fn) else None,
        }
    )
    return metrics


def build_stay_level_predictions(
    meta: pd.DataFrame,
    y_true: pd.Series,
    y_probability: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    frame = meta.reset_index(drop=True).copy()
    frame["y_true"] = y_true.reset_index(drop=True).astype(int)
    frame["y_probability"] = y_probability
    rows = []
    for stay_id, group in frame.groupby("stay_id", sort=True):
        sorted_group = group.sort_values("window_end")
        probs = sorted_group["y_probability"].to_numpy(dtype=float)
        top_k = min(3, len(probs))
        y_pred_rows = probs >= threshold
        first_alert = (
            sorted_group.loc[y_pred_rows, "window_end"].iloc[0]
            if bool(y_pred_rows.any())
            else pd.NaT
        )
        rows.append(
            {
                "stay_id": stay_id,
                "y_true_stay": int(sorted_group["y_true"].max()),
                "max_probability": float(np.max(probs)),
                "mean_top_k_probability": float(np.mean(np.sort(probs)[-top_k:])),
                "first_alert_window_end": first_alert,
                "alert_count": int(y_pred_rows.sum()),
                "row_count": int(len(sorted_group)),
            }
        )
    return pd.DataFrame(rows)


def evaluate_stay_level(stay_predictions: pd.DataFrame, threshold: float) -> dict:
    y_true = stay_predictions["y_true_stay"].astype(int)
    y_score = stay_predictions["max_probability"].astype(float)
    y_pred = (y_score >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    return {
        "threshold": float(threshold),
        "positive_stay_count": int((y_true == 1).sum()),
        "negative_stay_count": int((y_true == 0).sum()),
        "roc_auc": safe_roc_auc(y_true, y_score.to_numpy()),
        "auprc": safe_auprc(y_true, y_score.to_numpy()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "false_alert_stay_count": int(matrix[0, 1]),
        "missed_death_stay_count": int(matrix[1, 0]),
        "confusion_matrix_labels": CLASS_LABELS,
        "confusion_matrix": matrix.tolist(),
    }


def suggest_xgb_params(trial, device: str) -> dict:
    params = xgb_classifier_option(scale_pos_weight=1.0, device=device)
    params.update(
        {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1),
            "max_depth": trial.suggest_int("max_depth", 2, 4),
            "min_child_weight": trial.suggest_float("min_child_weight", 10.0, 80.0),
            "gamma": trial.suggest_float("gamma", 0.5, 8.0),
            "subsample": trial.suggest_float("subsample", 0.65, 0.9),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.85),
            "reg_lambda": trial.suggest_float("reg_lambda", 3.0, 50.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
            "early_stopping_rounds": trial.suggest_int(
                "early_stopping_rounds", 30, 50
            ),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight",
                5.0,
                75.0,
                log=True,
            ),
        }
    )
    return params


def optuna_score(
    y_true: pd.Series,
    y_probability: np.ndarray,
    objective_name: str,
    recall_target: float,
) -> float:
    if objective_name == "auprc":
        value = safe_auprc(y_true, y_probability)
        return float(value) if value is not None else 0.0

    _, _, summary = search_binary_thresholds(
        y_true,
        y_probability,
        n_trials=301,
        recall_target=recall_target,
    )
    if objective_name == "f2":
        return float(summary["best_f2"]["f2"])
    if objective_name == "recall_precision":
        return float(summary["best_recall_constrained"]["precision"])
    raise ValueError(f"Unsupported Optuna objective: {objective_name}")


def tune_xgb_params_with_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    n_trials: int,
    timeout: int | None,
    output_dir: Path,
    device: str,
    objective_name: str,
    recall_target: float,
) -> dict:
    import optuna

    def objective(trial) -> float:
        params = suggest_xgb_params(trial, device=device)
        model = fit_classifier(
            params,
            X_train,
            y_train,
            X_validation,
            y_validation,
            show_progress=False,
        )
        y_probability = predict_probability(model, X_validation)
        return optuna_score(y_validation, y_probability, objective_name, recall_target)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        study_name=f"xgboost_tgt_unexp_death_case4_{objective_name}",
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)

    best_params = xgb_classifier_option(scale_pos_weight=1.0, device=device)
    best_params.update(study.best_params)
    trial_suffix = f"trial_{n_trials}"
    pipeline_utils.write_json(
        output_dir / f"optuna_best_params_{trial_suffix}.json",
        {
            "best_trial_number": study.best_trial.number,
            f"best_value_{objective_name}": float(study.best_value),
            "best_params": best_params,
        },
    )
    study.trials_dataframe().to_csv(
        output_dir / f"optuna_trials_{trial_suffix}.csv",
        index=False,
    )
    return best_params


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
            ax.text(col_idx, row_idx, str(matrix[row_idx, col_idx]), ha="center", va="center")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_auc_curves(path: Path, y_true: pd.Series, y_probability: np.ndarray) -> None:
    pipeline_utils.prepare_matplotlib()
    import matplotlib.pyplot as plt
    from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if y_true.nunique() == 2:
        RocCurveDisplay.from_predictions(y_true, y_probability, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_true, y_probability, ax=axes[1])
    axes[0].set_title("ROC Curve")
    axes[1].set_title("Precision-Recall Curve")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_shap_summary_binary(
    model: XGBClassifier,
    X: pd.DataFrame,
    meta: pd.DataFrame,
    output_dir: Path,
) -> dict:
    pipeline_utils.prepare_matplotlib()
    import matplotlib.pyplot as plt

    if len(X) == 0:
        return {"enabled": False, "reason": "empty input"}
    try:
        X_for_shap = X.reset_index(drop=True)
        dmatrix = DMatrix(X_for_shap, enable_categorical=True)
        contribs = np.asarray(model.get_booster().predict(dmatrix, pred_contribs=True))
        feature_contribs = contribs[:, :-1]
        bias_values = contribs[:, -1]

        importance = (
            pd.DataFrame(
                {
                    "feature": X_for_shap.columns,
                    "mean_abs_contribution": np.abs(feature_contribs).mean(axis=0),
                    "mean_contribution": feature_contribs.mean(axis=0),
                }
            )
            .sort_values("mean_abs_contribution", ascending=False)
            .reset_index(drop=True)
        )
        importance_path = output_dir / "xgboost_pred_contribs_importance.csv"
        importance.to_csv(importance_path, index=False)

        top_features = importance.head(30).iloc[::-1]
        top30_plot_path = output_dir / "xgboost_pred_contribs_top30.png"
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(top_features["feature"], top_features["mean_abs_contribution"])
        ax.set_title("XGBoost Built-in SHAP Contributions")
        ax.set_xlabel("Mean absolute contribution to death log-odds")
        fig.tight_layout()
        fig.savefig(top30_plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        sample_path = output_dir / "xgboost_pred_contribs_sample.csv"
        sample = pd.DataFrame(feature_contribs, columns=X_for_shap.columns)
        meta_reset = meta.reset_index(drop=True)
        for meta_col in reversed([col for col in ["stay_id", "window_end"] if col in meta_reset]):
            sample.insert(0, meta_col, meta_reset[meta_col].to_numpy())
        sample["bias"] = bias_values
        sample.to_csv(sample_path, index=False)

        return {
            "enabled": True,
            "method": "xgboost_booster_predict_pred_contribs",
            "importance_csv": str(importance_path),
            "top30_plot_png": str(top30_plot_path),
            "sample_csv": str(sample_path),
        }
    except Exception as exc:
        return {"enabled": False, "reason": repr(exc)}


def main() -> None:
    configure_case4()
    args = parse_args()

    with timed_step("Create output directories"):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        args.train_split_csv.parent.mkdir(parents=True, exist_ok=True)
        args.validation_split_csv.parent.mkdir(parents=True, exist_ok=True)

    log_path = pipeline_utils.setup_run_logging(args.output_dir, args)

    train_df, validation_df, split_source = load_or_create_split_datasets(
        args.csv,
        args.train_split_csv,
        args.validation_split_csv,
        args.validation_size,
    )

    with timed_step("Build row-level feature frames"):
        train_row_frame, validation_row_frame, feature_metadata = case2.build_row_feature_frames(
            train_df,
            validation_df,
        )

    with timed_step("Infer dynamic feature columns"):
        dynamic_feature_cols = case2.infer_dynamic_feature_columns(train_row_frame)
        feature_metadata["dynamic_feature_columns"] = dynamic_feature_cols
        feature_metadata["static_current_columns"] = [
            col
            for col in feature_metadata["raw_feature_columns"]
            if col not in dynamic_feature_cols
        ]

    with timed_step("Build train summary frame"):
        X_train, y_train, train_meta = case2.build_case2_summary_frame(
            train_row_frame,
            desc="Build train summary features",
            dynamic_feature_cols=dynamic_feature_cols,
        )

    with timed_step("Build validation summary frame"):
        X_validation, y_validation, validation_meta = case2.build_case2_summary_frame(
            validation_row_frame,
            desc="Build validation summary features",
            dynamic_feature_cols=dynamic_feature_cols,
        )

    with timed_step("Build missing-rate report"):
        missing_report = {
            "summary_train_missing_rate_ge_90": (
                X_train.isna()
                .mean()
                .loc[lambda s: s >= 0.90]
                .sort_values(ascending=False)
                .to_dict()
            ),
            "summary_validation_missing_rate_ge_90": (
                X_validation.isna()
                .mean()
                .loc[lambda s: s >= 0.90]
                .sort_values(ascending=False)
                .to_dict()
            ),
        }

    reference_scale_pos_weight = positive_weight_from_counts(y_train)
    selected_xgb_params = xgb_classifier_option(
        scale_pos_weight=reference_scale_pos_weight,
        device=args.device,
    )
    optuna_output = None
    if not args.no_optuna:
        with timed_step("Tune XGBoost classifier hyperparameters with Optuna"):
            selected_xgb_params = tune_xgb_params_with_optuna(
                X_train,
                y_train,
                X_validation,
                y_validation,
                args.n_trials,
                args.optuna_timeout,
                args.output_dir,
                args.device,
                args.optuna_objective,
                args.recall_target,
            )
            trial_suffix = f"trial_{args.n_trials}"
            optuna_output = {
                "best_params_json": str(
                    args.output_dir / f"optuna_best_params_{trial_suffix}.json"
                ),
                "trials_csv": str(args.output_dir / f"optuna_trials_{trial_suffix}.csv"),
                "n_trials": args.n_trials,
                "timeout": args.optuna_timeout,
                "optimized_metric": args.optuna_objective,
            }

    with timed_step("Train XGBoost classifier"):
        model = fit_classifier(
            selected_xgb_params,
            X_train,
            y_train,
            X_validation,
            y_validation,
            show_progress=True,
        )

    with timed_step("Predict validation probabilities"):
        validation_probability = predict_probability(model, X_validation)

    with timed_step("Tune binary threshold"):
        threshold, _, threshold_summary = tune_binary_threshold(
            y_validation,
            validation_probability,
            args.threshold_trials,
            args.recall_target,
            args.output_dir,
        )

    with timed_step("Evaluate row-level metrics"):
        validation_pred_default = binary_predictions(
            validation_probability,
            DEFAULT_THRESHOLD,
        )
        validation_pred_tuned = binary_predictions(validation_probability, threshold)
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
        }

    with timed_step("Evaluate stay-level metrics"):
        stay_predictions = build_stay_level_predictions(
            validation_meta,
            y_validation,
            validation_probability,
            threshold,
        )
        stay_metrics = {
            "default_threshold": evaluate_stay_level(stay_predictions, DEFAULT_THRESHOLD),
            "tuned_threshold": evaluate_stay_level(stay_predictions, threshold),
        }
        metrics["stay_level"] = stay_metrics

    model_path = args.output_dir / "xgboost_target_unexp_death.json"
    with timed_step("Save model files"):
        model.save_model(model_path)
        joblib.dump(
            {
                "model": model,
                "feature_columns": X_train.columns.tolist(),
                "feature_metadata": feature_metadata,
                "threshold": threshold,
                "target": TARGET_COL,
            },
            args.output_dir / "xgboost_target_unexp_death.joblib",
        )

    with timed_step("Save validation predictions"):
        validation_predictions = validation_meta.copy()
        validation_predictions["y_true"] = y_validation.to_numpy(dtype=int)
        validation_predictions["y_probability"] = validation_probability
        validation_predictions["y_pred_default_0_5"] = validation_pred_default
        validation_predictions["y_pred_tuned"] = validation_pred_tuned
        validation_predictions.to_csv(
            args.output_dir / "validation_predictions.csv",
            index=False,
        )
        stay_predictions.to_csv(args.output_dir / "stay_level_predictions.csv", index=False)

    with timed_step("Save plots"):
        save_confusion_matrix_plot(
            args.output_dir / "confusion_matrix.png",
            metrics["tuned_threshold"],
            "Case4 Tuned Threshold Confusion Matrix",
        )
        save_auc_curves(
            args.output_dir / "auc_roc_pr_curves.png",
            y_validation,
            validation_probability,
        )

    shap_output = {"enabled": False, "reason": "skipped"}
    if not args.skip_shap:
        with timed_step("Save SHAP summary"):
            shap_output = save_shap_summary_binary(
                model,
                X_validation,
                validation_meta,
                args.output_dir,
            )

    feature_metadata.update(
        {
            "case_name": CASE_NAME,
            "case_description": CASE_DESCRIPTION,
            "target": TARGET_COL,
            "model_type": "XGBClassifier",
            "objective": "binary:logistic",
            "reference_scale_pos_weight": reference_scale_pos_weight,
            "scale_pos_weight_strategy": (
                "fixed_negative_positive_ratio"
                if args.no_optuna
                else "optuna_tuned"
            ),
            "base_design_doc": (
                "codex_md/XGBoost_tgt_fut_rg_clinical_모델_설계_case2.md"
            ),
            "case4_design_doc": (
                "codex_md/xgboost_case4_death_prediction_pipeline_design.md"
            ),
        }
    )

    run_metadata = {
        "input_csv": str(args.csv),
        "case_name": CASE_NAME,
        "case_description": CASE_DESCRIPTION,
        "target": TARGET_COL,
        "seed": SEED,
        "split_source": split_source,
        "train_rows_raw": int(len(train_df)),
        "validation_rows_raw": int(len(validation_df)),
        "train_stay_count": int(train_df["stay_id"].nunique()),
        "validation_stay_count": int(validation_df["stay_id"].nunique()),
        "train_positive_rows": int((y_train == 1).sum()),
        "validation_positive_rows": int((y_validation == 1).sum()),
        "train_positive_stays": int(train_meta.loc[y_train == 1, "stay_id"].nunique()),
        "validation_positive_stays": int(
            validation_meta.loc[y_validation == 1, "stay_id"].nunique()
        ),
        "train_summary_rows": int(len(X_train)),
        "validation_summary_rows": int(len(X_validation)),
        "summary_feature_count": int(X_train.shape[1]),
        "dynamic_feature_count": int(len(dynamic_feature_cols)),
        "static_current_feature_count": int(
            len(feature_metadata["static_current_columns"])
        ),
        "summary_stats": list(case2.SUMMARY_STATS),
        "model_json": str(model_path),
        "threshold": float(threshold),
        "reference_scale_pos_weight": reference_scale_pos_weight,
        "selected_xgb_params": selected_xgb_params,
        "use_optuna": not args.no_optuna,
        "optuna_objective": args.optuna_objective,
        "log_file": str(log_path),
        "shap": shap_output,
    }
    if optuna_output is not None:
        run_metadata["optuna"] = optuna_output

    pipeline_utils.write_json(args.output_dir / "metrics.json", metrics)
    pipeline_utils.write_json(args.output_dir / "run_metadata.json", run_metadata)
    pipeline_utils.write_json(args.output_dir / "feature_metadata.json", feature_metadata)
    pipeline_utils.write_json(args.output_dir / "missing_report.json", missing_report)
    pipeline_utils.write_json(
        args.output_dir / "auc_roc_pr_metrics.json",
        {
            "row_level": {
                "roc_auc": metrics["tuned_threshold"]["roc_auc"],
                "auprc": metrics["tuned_threshold"]["auprc"],
            },
            "stay_level": {
                "roc_auc": stay_metrics["tuned_threshold"]["roc_auc"],
                "auprc": stay_metrics["tuned_threshold"]["auprc"],
            },
        },
    )

    print("Training complete")
    print(json.dumps(run_metadata, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
