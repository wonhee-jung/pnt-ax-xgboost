#!/usr/bin/env python3
'''
sample/v16/icu_training_data_v16.csv 샘플 데이터로 XGBoost 학습
주요 사항
- 입력 변수 100개 가량 제외
- 기본적으로 XGBoost 구조와 알고리즘 3개 사용
- 사용 성능 평가 지표 : marco F1 / accuracy / confusion matrix / Recall / Precision

'''

from __future__ import annotations

import argparse
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from xgboost.callback import TrainingCallback

try:
    from tqdm.auto import tqdm
except ImportError:
    class _TqdmFallback:
        def __init__(self, iterable=None, total=None, **kwargs) -> None:
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def update(self, n: int = 1) -> None:
            return None

        def close(self) -> None:
            return None

    def tqdm(iterable=None, total=None, **kwargs):
        return _TqdmFallback(iterable=iterable, total=total, **kwargs)

    tqdm.write = print


TARGET_COL = "tgt_fut_rg_clinical"
SEED = 42
LAG_HOURS = 24
CLASS_LABELS = [0, 1, 2, 3]

# 필요 변수
CSV_PATH = Path("sample/v16/icu_training_data_v16.csv")
OUTPUT_DIR = Path("outputs_xgboost_tgt_fut_rg_clinical_1")
SPLIT_TRAIN_PATH = Path("sample/v16/train_icu_training_data_v16.csv")
SPLIT_VALIDATION_PATH = Path("sample/v16/validation_icu_training_data_v16.csv")


@contextmanager
def timed_step(name: str):
    start = perf_counter()
    tqdm.write(f"[start] {name}")
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        tqdm.write(f"[done] {name}: {elapsed:.1f}s")


class TqdmTrainingCallback(TrainingCallback):
    def __init__(self, total_rounds: int, desc: str) -> None:
        self.total_rounds = total_rounds
        self.desc = desc
        self.progress = None

    def before_training(self, model):
        self.progress = tqdm(total=self.total_rounds, desc=self.desc, unit="round")
        return model

    def after_iteration(self, model, epoch: int, evals_log) -> bool:
        if self.progress is not None:
            self.progress.update(1)
        return False

    def after_training(self, model):
        if self.progress is not None:
            self.progress.close()
            self.progress = None
        return model

# 식별자 변수
ID_AND_TIME_COLS = {
    "stay_id",
    "hadm_id",
    "subject_id",
    "window_start",
    "window_end",
}

# 높은 카디너리티 범주형 변수: 진단 코드, 진단명, 시술명처럼 값 종류가 많은 경우
HIGH_CARDINALITY_CATEGORICAL_COLS = {
    "primary_diagnosis_category",
    "primary_diagnosis_label",
    "secondary_diagnosis_1",
    "secondary_diagnosis_2",
    "secondary_diagnosis_3",
    "secondary_diagnosis_4",
    "primary_procedure_label",
    "secondary_procedure_1",
    "secondary_procedure_2",
}

# 낮은 카디너리티 범주형 변수: 값 종류는 적지만 클래스 간 순서 관계가 없는 경우
LOW_CARDINALITY_CATEGORICAL_COLS = {
    "first_careunit",
    "primary_procedure_category",
    "cur_service",
}

CATEGORICAL_COLS = HIGH_CARDINALITY_CATEGORICAL_COLS | LOW_CARDINALITY_CATEGORICAL_COLS

# 입력 제외 마스킹 변수 
# 100개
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

# 입력 파일, 출력 경로, split 저장 경로, validation 비율 옵션 기본 설정
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the lag-expanded XGBoost_target_clinical model."
    )
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--train-split-csv", type=Path, default=SPLIT_TRAIN_PATH)
    parser.add_argument(
        "--validation-split-csv", type=Path, default=SPLIT_VALIDATION_PATH
    )
    parser.add_argument("--validation-size", type=float, default=0.25)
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
        help=(
            "Load an existing joblib model and split CSVs, then add AUC-PR/AUC-ROC "
            "metrics without retraining."
        ),
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="Existing metrics.json path for no-training output modes.",
    )
    parser.add_argument(
        "--confusion-matrix-png",
        type=Path,
        default=None,
        help="Output PNG path for --confusion-matrix-only.",
    )
    parser.add_argument(
        "--model-joblib",
        type=Path,
        default=None,
        help="Existing joblib model path for --auc-metrics-only.",
    )
    parser.add_argument(
        "--validation-predictions-csv",
        type=Path,
        default=None,
        help="Output CSV path for validation predictions with probability columns.",
    )
    parser.add_argument(
        "--auc-metrics-png",
        type=Path,
        default=None,
        help="Output PNG path for AUC-PR/AUC-ROC bar chart.",
    )
    return parser.parse_args()


# 원본 CSV를 로드
def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"stay_id", "window_end", TARGET_COL}

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # 시간 정렬에 사용할 window 시각 컬럼을 datetime으로 변환
    df["window_end"] = pd.to_datetime(df["window_end"], errors="raise")
    if "window_start" in df.columns:
        df["window_start"] = pd.to_datetime(df["window_start"], errors="raise")
    return df


# stay_id 기준으로 CSV 분할
def split_by_stay_id(
    df: pd.DataFrame, validation_size: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    stay_ids = np.array(sorted(df["stay_id"].dropna().unique()))
    train_stays, validation_stays = train_test_split(
        stay_ids,
        test_size=validation_size,
        random_state=SEED,
        shuffle=True,
    )

    train_df = df[df["stay_id"].isin(train_stays)].copy()
    validation_df = df[df["stay_id"].isin(validation_stays)].copy()
    return train_df, validation_df


# 식별자, 타겟, 참조 컬럼, 마스킹 컬럼 제거 후 입력 피쳐 컬럼을 선택
def get_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = set(ID_AND_TIME_COLS)
    excluded |= set(STRICT_MASKING_COLS)
    excluded |= {col for col in df.columns if col.startswith("tgt_")}
    excluded |= {col for col in df.columns if col.startswith("ref_")}

    return [col for col in df.columns if col not in excluded]


# lag 확장 전에 수치형은 숫자 dtype으로, 범주형은 pandas category dtype으로 정리한다.
def build_row_feature_frames(
    train_df: pd.DataFrame, validation_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    feature_cols = get_feature_columns(train_df)
    categorical_cols = [
        col for col in feature_cols if col in CATEGORICAL_COLS
    ]

    unexpected_object_cols = [
        col
        for col in feature_cols
        if train_df[col].dtype == "object" and col not in categorical_cols
    ]
    if unexpected_object_cols:
        raise ValueError(
            "Unexpected object columns remain in features: "
            f"{unexpected_object_cols}. Add an explicit encode/drop rule."
        )

    numeric_cols = [col for col in feature_cols if col not in categorical_cols]

    train_numeric = train_df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    validation_numeric = validation_df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    train_parts = [train_numeric]
    validation_parts = [validation_numeric]
    categorical_categories: dict[str, list[str]] = {}

    if categorical_cols:
        train_cat = pd.DataFrame(index=train_df.index)
        validation_cat = pd.DataFrame(index=validation_df.index)

        for col in tqdm(
            categorical_cols,
            desc="Encode categorical features",
            unit="feature",
            leave=False,
        ):
            train_values = train_df[col].astype("string")
            validation_values = validation_df[col].astype("string")
            categories = sorted(train_values.dropna().unique().tolist())

            train_cat[col] = pd.Categorical(train_values, categories=categories)
            validation_cat[col] = pd.Categorical(validation_values, categories=categories)
            categorical_categories[col] = categories

        train_parts.append(train_cat)
        validation_parts.append(validation_cat)

    train_features = pd.concat(train_parts, axis=1)
    validation_features = pd.concat(validation_parts, axis=1)

    train_meta = train_df[["stay_id", "window_end", TARGET_COL]].reset_index(drop=True)
    validation_meta = validation_df[["stay_id", "window_end", TARGET_COL]].reset_index(
        drop=True
    )
    train_features = train_features.reset_index(drop=True)
    validation_features = validation_features.reset_index(drop=True)

    train_row_frame = pd.concat([train_meta, train_features], axis=1)
    validation_row_frame = pd.concat([validation_meta, validation_features], axis=1)

    metadata = {
        "raw_feature_columns": feature_cols,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "categorical_encoding": "xgboost_native_category",
        "categorical_categories": categorical_categories,
        "excluded_columns": sorted(set(train_df.columns) - set(feature_cols)),
    }
    return train_row_frame, validation_row_frame, metadata


# 각 stay의 hourly row를 lag_23부터 lag_0까지 펼친 wide feature row로 변환한다.
def build_lag_expanded_frame(
    row_frame: pd.DataFrame, desc: str
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    feature_cols = [
        col for col in row_frame.columns if col not in {"stay_id", "window_end", TARGET_COL}
    ]

    chunks: list[pd.DataFrame] = []
    grouped = row_frame.groupby("stay_id", sort=False)
    for _, group in tqdm(grouped, total=grouped.ngroups, desc=desc, unit="stay"):
        group = group.sort_values("window_end").reset_index(drop=True)
        features = group[feature_cols]

        lagged_parts = []
        for lag in range(LAG_HOURS - 1, -1, -1):
            shifted = features.shift(lag)
            shifted.columns = [f"{col}_lag_{lag}" for col in feature_cols]
            lagged_parts.append(shifted)

        lagged = pd.concat(lagged_parts, axis=1)
        lagged["stay_id"] = group["stay_id"].to_numpy()
        lagged["window_end"] = group["window_end"].to_numpy()
        lagged[TARGET_COL] = group[TARGET_COL].to_numpy()
        chunks.append(lagged)

    wide = pd.concat(chunks, ignore_index=True)
    meta = wide[["stay_id", "window_end"]].copy()
    y = wide[TARGET_COL].astype(int)
    X = wide.drop(columns=["stay_id", "window_end", TARGET_COL])
    X.columns = sanitize_column_names(X.columns)

    for col in tqdm(
        X.columns,
        desc=f"{desc}: cast numeric columns",
        unit="feature",
        leave=False,
    ):
        if not isinstance(X[col].dtype, pd.CategoricalDtype):
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(np.float32)

    return X, y, meta


# XGBoost 모델 저장에 문제가 없도록 feature 이름을 안전하고 중복 없게 정리한다.
def sanitize_column_names(columns: pd.Index) -> list[str]:
    seen: dict[str, int] = {}
    sanitized = []
    for col in columns:
        name = re.sub(r"[^0-9A-Za-z_]+", "_", str(col)).strip("_")
        if not name:
            name = "feature"
        count = seen.get(name, 0)
        seen[name] = count + 1
        if count:
            name = f"{name}_{count}"
        sanitized.append(name)
    return sanitized


# 보수적인 트리 설정으로 4-class XGBoost 분류 모델을 학습한다.
def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    n_estimators = 500
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        reg_alpha=0.0,
        eval_metric="mlogloss",
        tree_method="hist",
        enable_categorical=True,
        random_state=SEED,
        n_jobs=-1,
        callbacks=[
            TqdmTrainingCallback(
                total_rounds=n_estimators,
                desc="Train XGBoost boosting rounds",
            )
        ],
    )
    model.fit(X_train, y_train, verbose=False)
    model.set_params(callbacks=None)
    return model


# clinical grade 예측 결과에 대해 계획된 validation 성능 지표를 계산한다.
def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    labels = CLASS_LABELS
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    metrics = {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "mean_abs_grade_error": float(np.mean(np.abs(y_pred - y_true.to_numpy()))),
        "confusion_matrix_labels": labels,
        "confusion_matrix": matrix.tolist(),
    }
    add_confusion_matrix_derived_metrics(metrics)
    return metrics


def _none_if_nan(value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def _weighted_mean(
    values_by_label: dict[str, float | None],
    supports_by_label: dict[str, int],
) -> float | None:
    numerator = 0.0
    denominator = 0
    for label, value in values_by_label.items():
        if value is None:
            continue
        support = supports_by_label[label]
        numerator += value * support
        denominator += support
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _macro_mean(values_by_label: dict[str, float | None]) -> float | None:
    values = [value for value in values_by_label.values() if value is not None]
    if not values:
        return None
    return float(np.mean(values))


def compute_auc_metrics(
    y_true: pd.Series,
    y_score: np.ndarray,
    labels: list[int] | None = None,
) -> dict:
    labels = labels or CLASS_LABELS
    y_true_array = y_true.to_numpy(dtype=int)
    y_score_array = np.asarray(y_score)

    if y_score_array.ndim != 2 or y_score_array.shape[1] != len(labels):
        raise ValueError(
            "Expected y_score shape (n_samples, n_classes), "
            f"got {y_score_array.shape} for labels {labels}."
        )

    y_true_binary = (y_true_array[:, None] == np.array(labels)[None, :]).astype(int)
    supports = {
        str(label): int(y_true_binary[:, idx].sum())
        for idx, label in enumerate(labels)
    }

    per_class_roc_auc: dict[str, float | None] = {}
    per_class_pr_auc: dict[str, float | None] = {}

    for idx, label in enumerate(labels):
        label_key = str(label)
        binary_true = y_true_binary[:, idx]
        class_scores = y_score_array[:, idx]

        if np.unique(binary_true).size == 2:
            per_class_roc_auc[label_key] = _none_if_nan(
                roc_auc_score(binary_true, class_scores)
            )
        else:
            per_class_roc_auc[label_key] = None

        if binary_true.sum() > 0:
            per_class_pr_auc[label_key] = _none_if_nan(
                average_precision_score(binary_true, class_scores)
            )
        else:
            per_class_pr_auc[label_key] = None

    return {
        "auc_labels": labels,
        "roc_auc_ovr_definition": (
            "one-vs-rest ROC-AUC computed from class probability scores"
        ),
        "pr_auc_definition": (
            "one-vs-rest PR-AUC computed as average precision from class probability scores"
        ),
        "macro_roc_auc_ovr": _macro_mean(per_class_roc_auc),
        "weighted_roc_auc_ovr": _weighted_mean(per_class_roc_auc, supports),
        "per_class_roc_auc_ovr": per_class_roc_auc,
        "macro_pr_auc": _macro_mean(per_class_pr_auc),
        "weighted_pr_auc": _weighted_mean(per_class_pr_auc, supports),
        "per_class_pr_auc": per_class_pr_auc,
    }


def add_auc_metrics(metrics: dict, y_true: pd.Series, y_score: np.ndarray) -> dict:
    metrics.update(compute_auc_metrics(y_true, y_score, labels=CLASS_LABELS))
    return metrics


def add_confusion_matrix_derived_metrics(metrics: dict) -> dict:
    labels = metrics["confusion_matrix_labels"]
    matrix = np.array(metrics["confusion_matrix"])
    row_sums = matrix.sum(axis=1)
    diagonal = np.diag(matrix)

    per_class_accuracy = np.divide(
        diagonal,
        row_sums,
        out=np.zeros_like(diagonal, dtype=float),
        where=row_sums != 0,
    )

    metrics["per_class_accuracy_definition"] = (
        "row-wise correct count / actual class count"
    )
    metrics["per_class_support"] = {
        str(label): int(support) for label, support in zip(labels, row_sums)
    }
    metrics["per_class_accuracy"] = {
        str(label): float(score) for label, score in zip(labels, per_class_accuracy)
    }
    return metrics


def evaluate_score_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def load_model_bundle(model_joblib_path: Path) -> tuple[XGBClassifier, list[str] | None]:
    bundle = joblib.load(model_joblib_path)
    if isinstance(bundle, dict):
        model = bundle["model"]
        feature_columns = bundle.get("feature_columns")
    else:
        model = bundle
        feature_columns = None
    return model, feature_columns


def align_feature_columns(
    X: pd.DataFrame,
    feature_columns: list[str] | None,
) -> pd.DataFrame:
    if feature_columns is None:
        return X

    missing = [col for col in feature_columns if col not in X.columns]
    if missing:
        raise ValueError(
            f"Validation features are missing {len(missing)} model columns: "
            f"{missing[:10]}"
        )
    return X[feature_columns]


def build_validation_features_from_saved_splits(
    train_split_csv: Path,
    validation_split_csv: Path,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    train_df = load_dataset(train_split_csv)
    validation_df = load_dataset(validation_split_csv)
    _, validation_row_frame, _ = build_row_feature_frames(train_df, validation_df)
    X_validation, y_validation, validation_meta = build_lag_expanded_frame(
        validation_row_frame,
        desc="Build validation lag features",
    )
    return X_validation, y_validation, validation_meta


def save_validation_predictions(
    path: Path,
    validation_meta: pd.DataFrame,
    y_validation: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> None:
    validation_predictions = validation_meta.copy()
    validation_predictions["y_true"] = y_validation.to_numpy()
    validation_predictions["y_pred"] = y_pred

    if y_score is not None:
        for idx, label in enumerate(CLASS_LABELS):
            validation_predictions[f"proba_class_{label}"] = y_score[:, idx]

    path.parent.mkdir(parents=True, exist_ok=True)
    validation_predictions.to_csv(path, index=False)


# 트리 개수별 train/validation 지표를 계산해 epoch 그래프와 같은 용도로 사용한다.
def build_learning_curve(
    model: XGBClassifier,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> pd.DataFrame:
    n_rounds = model.get_booster().num_boosted_rounds()
    rows = []

    for round_idx in tqdm(
        range(1, n_rounds + 1),
        desc="Evaluate learning curve",
        unit="round",
    ):
        train_pred = model.predict(X_train, iteration_range=(0, round_idx))
        validation_pred = model.predict(
            X_validation, iteration_range=(0, round_idx)
        )

        train_metrics = evaluate_score_metrics(y_train, train_pred)
        validation_metrics = evaluate_score_metrics(y_validation, validation_pred)
        row = {"round": round_idx}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update(
            {f"validation_{key}": value for key, value in validation_metrics.items()}
        )
        rows.append(row)

    return pd.DataFrame(rows)


def prepare_matplotlib() -> None:
    matplotlib_config_dir = Path("/tmp/matplotlib-xgboost")
    matplotlib_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config_dir))


def save_learning_curve_plot(path: Path, learning_curve: pd.DataFrame) -> None:
    prepare_matplotlib()
    import matplotlib.pyplot as plt

    metrics = ["accuracy", "macro_f1", "macro_precision", "macro_recall"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    for ax, metric in zip(axes.ravel(), metrics):
        ax.plot(
            learning_curve["round"],
            learning_curve[f"train_{metric}"],
            label="train",
            linewidth=1.5,
        )
        ax.plot(
            learning_curve["round"],
            learning_curve[f"validation_{metric}"],
            label="validation",
            linewidth=1.5,
        )
        ax.set_title(metric)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.supxlabel("boosting round / tree count")
    fig.supylabel("score")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_confusion_matrix_plot(path: Path, metrics: dict) -> None:
    prepare_matplotlib()
    import matplotlib.pyplot as plt

    labels = metrics["confusion_matrix_labels"]
    matrix = np.array(metrics["confusion_matrix"])
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="row-normalized rate")

    ax.set_title("Validation Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(labels)), labels=labels)
    ax.set_yticks(np.arange(len(labels)), labels=labels)

    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            rate = normalized[row_idx, col_idx]
            text_color = "white" if rate >= 0.5 else "black"
            ax.text(
                col_idx,
                row_idx,
                f"{matrix[row_idx, col_idx]}\n{rate:.1%}",
                ha="center",
                va="center",
                color=text_color,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_auc_metrics_plot(path: Path, metrics: dict) -> None:
    prepare_matplotlib()
    import matplotlib.pyplot as plt

    labels = [str(label) for label in metrics["auc_labels"]]
    roc_auc = [metrics["per_class_roc_auc_ovr"][label] for label in labels]
    pr_auc = [metrics["per_class_pr_auc"][label] for label in labels]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 5))
    roc_bars = ax.bar(
        x - width / 2,
        roc_auc,
        width,
        label="ROC-AUC OvR",
        color="#2f6f8f",
    )
    pr_bars = ax.bar(
        x + width / 2,
        pr_auc,
        width,
        label="PR-AUC",
        color="#d08b39",
    )

    ax.axhline(
        metrics["macro_roc_auc_ovr"],
        color="#2f6f8f",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
        label="Macro ROC-AUC",
    )
    ax.axhline(
        metrics["macro_pr_auc"],
        color="#d08b39",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
        label="Macro PR-AUC",
    )

    ax.set_title("Validation AUC by Clinical Grade")
    ax.set_xlabel("True class treated as one-vs-rest positive")
    ax.set_ylabel("AUC")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

    ax.bar_label(roc_bars, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(pr_bars, fmt="%.3f", padding=3, fontsize=9)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# 딕셔너리를 읽기 쉬운 UTF-8 JSON 파일로 저장한다.
def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# 로드, 분할, lag 확장, 학습, 평가, 저장까지 전체 학습 흐름을 실행한다.
def main() -> None:
    args = parse_args()

    if args.auc_metrics_only:
        metrics_path = args.metrics_json or args.output_dir / "metrics.json"
        model_joblib_path = (
            args.model_joblib
            or args.output_dir / "xgboost_target_clinical.joblib"
        )
        validation_predictions_path = (
            args.validation_predictions_csv
            or args.output_dir / "validation_predictions.csv"
        )
        auc_metrics_plot_path = args.auc_metrics_png or args.output_dir / "auc_metrics.png"

        with timed_step("Build validation features from saved split CSVs"):
            X_validation, y_validation, validation_meta = (
                build_validation_features_from_saved_splits(
                    args.train_split_csv,
                    args.validation_split_csv,
                )
            )

        with timed_step("Load existing XGBoost joblib model"):
            model, feature_columns = load_model_bundle(model_joblib_path)
            X_validation = align_feature_columns(X_validation, feature_columns)

        with timed_step("Predict validation probabilities"):
            y_pred = model.predict(X_validation)
            y_score = model.predict_proba(X_validation)

        with timed_step("Update metrics.json with AUC-PR/AUC-ROC"):
            if metrics_path.exists():
                metrics = load_json(metrics_path)
            else:
                metrics = evaluate(y_validation, y_pred)
            add_auc_metrics(metrics, y_validation, y_score)
            write_json(metrics_path, metrics)

        with timed_step("Save validation predictions with probability columns"):
            save_validation_predictions(
                validation_predictions_path,
                validation_meta,
                y_validation,
                y_pred,
                y_score,
            )

        with timed_step("Save AUC metrics PNG"):
            save_auc_metrics_plot(auc_metrics_plot_path, metrics)

        auc_summary_keys = [
            "macro_roc_auc_ovr",
            "weighted_roc_auc_ovr",
            "macro_pr_auc",
            "weighted_pr_auc",
            "per_class_roc_auc_ovr",
            "per_class_pr_auc",
        ]
        auc_summary = {key: metrics[key] for key in auc_summary_keys}
        print(f"Updated {metrics_path}")
        print(f"Saved {validation_predictions_path}")
        print(f"Saved {auc_metrics_plot_path}")
        print(json.dumps(auc_summary, ensure_ascii=False, indent=2))
        return

    if args.update_metrics_only:
        metrics_path = args.metrics_json or args.output_dir / "metrics.json"

        with timed_step("Update existing metrics.json with derived metrics"):
            metrics = load_json(metrics_path)
            add_confusion_matrix_derived_metrics(metrics)
            write_json(metrics_path, metrics)

        print(f"Updated {metrics_path}")
        return

    if args.confusion_matrix_only:
        metrics_path = args.metrics_json or args.output_dir / "metrics.json"
        confusion_matrix_plot_path = (
            args.confusion_matrix_png
            or args.output_dir / "confusion_matrix.png"
        )
        confusion_matrix_plot_path.parent.mkdir(parents=True, exist_ok=True)

        with timed_step("Save confusion matrix PNG from existing metrics.json"):
            metrics = load_json(metrics_path)
            save_confusion_matrix_plot(confusion_matrix_plot_path, metrics)

        print(f"Saved {confusion_matrix_plot_path}")
        return

    with timed_step("Create output directories"):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        args.train_split_csv.parent.mkdir(parents=True, exist_ok=True)
        args.validation_split_csv.parent.mkdir(parents=True, exist_ok=True)

    with timed_step("Load CSV"):
        df = load_dataset(args.csv)

    with timed_step("Split train/validation by stay_id"):
        train_df, validation_df = split_by_stay_id(df, args.validation_size)

    with timed_step("Write split CSV files"):
        train_df.to_csv(args.train_split_csv, index=False)
        validation_df.to_csv(args.validation_split_csv, index=False)

    with timed_step("Build row-level feature frames"):
        train_row_frame, validation_row_frame, feature_metadata = build_row_feature_frames(
            train_df, validation_df
        )

    with timed_step("Build train lag-expanded frame"):
        X_train, y_train, train_meta = build_lag_expanded_frame(
            train_row_frame, desc="Build train lag features"
        )

    with timed_step("Build validation lag-expanded frame"):
        X_validation, y_validation, validation_meta = build_lag_expanded_frame(
            validation_row_frame, desc="Build validation lag features"
        )

    with timed_step("Build missing-rate report"):
        missing_report = {
            "raw_missing_rate_ge_90": (
                df.isna()
                .mean()
                .loc[lambda s: s >= 0.90]
                .sort_values(ascending=False)
                .to_dict()
            ),
            "lag_train_missing_rate_ge_90": (
                X_train.isna()
                .mean()
                .loc[lambda s: s >= 0.90]
                .sort_values(ascending=False)
                .to_dict()
            ),
            "lag_validation_missing_rate_ge_90": (
                X_validation.isna()
                .mean()
                .loc[lambda s: s >= 0.90]
                .sort_values(ascending=False)
                .to_dict()
            ),
        }

    with timed_step("Train XGBoost model"):
        model = train_model(X_train, y_train)

    with timed_step("Evaluate final validation metrics"):
        y_pred = model.predict(X_validation)
        y_score = model.predict_proba(X_validation)
        metrics = evaluate(y_validation, y_pred)
        add_auc_metrics(metrics, y_validation, y_score)

    with timed_step("Build round-by-round learning curve"):
        learning_curve = build_learning_curve(
            model, X_train, y_train, X_validation, y_validation
        )

    model_path = args.output_dir / "xgboost_target_clinical.json"
    with timed_step("Save model files"):
        model.save_model(model_path)
        joblib.dump(
            {
                "model": model,
                "feature_columns": X_train.columns.tolist(),
                "feature_metadata": feature_metadata,
            },
            args.output_dir / "xgboost_target_clinical.joblib",
        )

    with timed_step("Save validation predictions"):
        save_validation_predictions(
            args.output_dir / "validation_predictions.csv",
            validation_meta,
            y_validation,
            y_pred,
            y_score,
        )

    learning_curve_path = args.output_dir / "learning_curve.csv"
    learning_curve_plot_path = args.output_dir / "learning_curve.png"
    with timed_step("Save learning curve CSV and PNG"):
        learning_curve.to_csv(learning_curve_path, index=False)
        save_learning_curve_plot(learning_curve_plot_path, learning_curve)

    confusion_matrix_plot_path = args.output_dir / "confusion_matrix.png"
    with timed_step("Save confusion matrix PNG"):
        save_confusion_matrix_plot(confusion_matrix_plot_path, metrics)

    auc_metrics_plot_path = args.output_dir / "auc_metrics.png"
    with timed_step("Save AUC metrics PNG"):
        save_auc_metrics_plot(auc_metrics_plot_path, metrics)

    run_metadata = {
        "input_csv": str(args.csv),
        "target": TARGET_COL,
        "seed": SEED,
        "lag_hours": LAG_HOURS,
        "train_rows_raw": int(len(train_df)),
        "validation_rows_raw": int(len(validation_df)),
        "train_stay_count": int(train_df["stay_id"].nunique()),
        "validation_stay_count": int(validation_df["stay_id"].nunique()),
        "train_lag_rows": int(len(X_train)),
        "validation_lag_rows": int(len(X_validation)),
        "lag_feature_count": int(X_train.shape[1]),
        "train_split_csv": str(args.train_split_csv),
        "validation_split_csv": str(args.validation_split_csv),
        "model_json": str(model_path),
        "learning_curve_csv": str(learning_curve_path),
        "learning_curve_png": str(learning_curve_plot_path),
        "confusion_matrix_png": str(confusion_matrix_plot_path),
        "auc_metrics_png": str(auc_metrics_plot_path),
    }

    write_json(args.output_dir / "metrics.json", metrics)
    write_json(args.output_dir / "run_metadata.json", run_metadata)
    write_json(args.output_dir / "feature_metadata.json", feature_metadata)
    write_json(args.output_dir / "missing_report.json", missing_report)

    print("Training complete")
    print(json.dumps(run_metadata, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
