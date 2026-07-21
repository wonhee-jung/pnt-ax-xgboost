#!/usr/bin/env python3
'''
sample/v16/icu_training_data_v16.csv 샘플 데이터로 XGBoost Case2 학습
주요 사항
- Rolling masking 적용 데이터 사용
- 24시간 대표값 feature 사용
- XGBRegressor 순서형 회귀 사용
- validation 예측값 고정 후 threshold 최적화
- 사용 성능 평가 지표: MAE / RMSE / QWK / macro F1 / accuracy / confusion matrix / Recall / Precision
'''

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
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from xgboost import DMatrix, XGBRegressor

import xgboost_pipeline_utils as pipeline_utils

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


#======== 기본 설정 및 출력 경로 ========
TARGET_COL = "tgt_fut_rg_clinical"
SEED = 42
LAG_HOURS = 24
CLASS_LABELS = [0, 1, 2, 3]
DEFAULT_THRESHOLDS = (0.5, 1.5, 2.5)

CASE_NAME = "case2_summary24_only"
CASE_DESCRIPTION = "Rolling masking + 24h representative summary features"
SUMMARY_STATS = ("last", "mean_24h", "min_24h", "max_24h", "std_24h", "delta_24h")
THRESHOLD_COUNT_SPECS = {
    "heart_rate": ("hr_high_count_24h", ">", 100.0),
    "map_calculated": ("map_low_count_24h", "<", 65.0),
    "respiratory_rate": ("rr_high_count_24h", ">", 22.0),
    "spo2": ("spo2_low_count_24h", "<", 92.0),
}

# 필요 변수
CSV_PATH = Path("sample/v16/icu_training_data_v16.csv")
OUTPUT_DIR = Path("outputs/outputs_xgboost_tgt_fut_rg_clinical_case2")
SPLIT_TRAIN_PATH = Path("sample/v16/train_icu_training_data_v16.csv")
SPLIT_VALIDATION_PATH = Path("sample/v16/validation_icu_training_data_v16.csv")


#======== 유틸리티 함수 ========
def setup_run_logging(output_dir: Path, args: argparse.Namespace) -> Path:
    return pipeline_utils.setup_run_logging(output_dir, args)


def timed_step(name: str):
    return pipeline_utils.timed_step(name, writer=tqdm.write)


#======== 데이터셋 컬럼 및 마스킹 설정 ========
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


#======== 실행 옵션 설정 ========
# 입력 파일, 출력 경로, split 저장 경로, validation 비율 옵션 기본 설정
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Case2 summary-only XGBoost_target_clinical model."
    )
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--train-split-csv", type=Path, default=SPLIT_TRAIN_PATH)
    parser.add_argument(
        "--validation-split-csv",
        type=Path,
        default=SPLIT_VALIDATION_PATH,
        help="Validation split CSV used for threshold tuning. Defaults to existing validation split.",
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
        help=(
            "Deprecated for Case2 XGBRegressor. AUC-PR/AUC-ROC probability metrics "
            "are not produced by this script."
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
        help="Output CSV path for validation predictions.",
    )
    parser.add_argument(
        "--use-optuna",
        action="store_true",
        help="Deprecated. Optuna tuning is enabled by default.",
    )
    parser.add_argument(
        "--no-optuna",
        action="store_true",
        help="Disable Optuna tuning and use default XGBoost hyperparameters.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=30,
        help="Number of Optuna trials unless --no-optuna is set.",
    )
    parser.add_argument(
        "--optuna-timeout",
        type=int,
        default=None,
        help="Maximum Optuna tuning time in seconds. Default: no timeout.",
    )
    parser.add_argument(
        "--model-objective",
        choices=["reg:squarederror", "reg:pseudohubererror"],
        default="reg:squarederror",
        help="XGBRegressor objective. Use pseudohuber only for extra experiments.",
    )
    parser.add_argument(
        "--threshold-objective",
        choices=["macro_f1", "qwk"],
        default="macro_f1",
        help="Metric optimized when tuning ordinal thresholds.",
    )
    parser.add_argument(
        "--threshold-trials",
        type=int,
        default=300,
        help="Number of Optuna trials for threshold tuning.",
    )
    parser.add_argument(
        "--skip-shap",
        action="store_true",
        help="Skip SHAP summary output.",
    )
    return parser.parse_args()


#======== 데이터셋 로드 및 분할 ========
# 원본 CSV를 로드
def load_dataset(csv_path: Path) -> pd.DataFrame:
    return pipeline_utils.load_dataset(csv_path, TARGET_COL)


# stay_id 기준으로 train/validation CSV 분할
def split_by_stay_id(
    df: pd.DataFrame, validation_size: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pipeline_utils.split_by_stay_id(df, validation_size, SEED)


def split_paths_exist(
    train_split_csv: Path,
    validation_split_csv: Path,
) -> bool:
    return pipeline_utils.split_paths_exist(train_split_csv, validation_split_csv)


def load_or_create_split_datasets(
    csv_path: Path,
    train_split_csv: Path,
    validation_split_csv: Path,
    validation_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if split_paths_exist(train_split_csv, validation_split_csv):
        with timed_step("Load existing train/validation split CSVs"):
            train_df = load_dataset(train_split_csv)
            validation_df = load_dataset(validation_split_csv)
        return train_df, validation_df, "existing_train_validation_csv"

    with timed_step("Load source CSV"):
        df = load_dataset(csv_path)

    with timed_step("Split train/validation by stay_id"):
        train_df, validation_df = split_by_stay_id(df, validation_size)

    with timed_step("Write split CSV files"):
        train_df.to_csv(train_split_csv, index=False)
        validation_df.to_csv(validation_split_csv, index=False)

    return train_df, validation_df, "created_from_source_csv"


#======== 피처 선택 및 전처리 ========
# 식별자, 타겟, 참조 컬럼, 마스킹 컬럼 제거 후 입력 피쳐 컬럼을 선택
def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return pipeline_utils.get_feature_columns(
        df,
        ID_AND_TIME_COLS,
        STRICT_MASKING_COLS,
    )


# lag 확장 전에 수치형은 숫자 dtype으로, 범주형은 pandas category dtype으로 정리한다.
def build_row_feature_frames(
    train_df: pd.DataFrame, validation_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    feature_cols = get_feature_columns(train_df)
    return pipeline_utils.build_row_feature_frames(
        train_df,
        validation_df,
        target_col=TARGET_COL,
        feature_cols=feature_cols,
        categorical_cols=CATEGORICAL_COLS,
        case_name=CASE_NAME,
        case_description=CASE_DESCRIPTION,
        lag_hours=LAG_HOURS,
        summary_stats=SUMMARY_STATS,
        threshold_count_specs=THRESHOLD_COUNT_SPECS,
    )


def infer_dynamic_feature_columns(row_frame: pd.DataFrame) -> list[str]:
    return pipeline_utils.infer_dynamic_feature_columns(row_frame, TARGET_COL)


# 각 stay의 hourly row에서 24시간 대표값 feature를 만든다.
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
    rolling = numeric.rolling(window=LAG_HOURS, min_periods=1)

    parts = [
        numeric.add_suffix("_last"),
        rolling.mean().add_suffix("_mean_24h"),
        rolling.min().add_suffix("_min_24h"),
        rolling.max().add_suffix("_max_24h"),
        rolling.std().add_suffix("_std_24h"),
        (numeric - numeric.shift(LAG_HOURS - 1)).add_suffix("_delta_24h"),
    ]

    threshold_parts = []
    for source_col, (feature_name, operator, threshold) in THRESHOLD_COUNT_SPECS.items():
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
            .rolling(window=LAG_HOURS, min_periods=1)
            .sum()
            .rename(feature_name)
        )

    if threshold_parts:
        parts.append(pd.concat(threshold_parts, axis=1))

    return pd.concat(parts, axis=1)


# 각 stay의 hourly row에서 24시간 대표값만 만든다.
def build_case2_summary_frame(
    row_frame: pd.DataFrame,
    desc: str,
    dynamic_feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    return pipeline_utils.build_summary_frame(
        row_frame,
        target_col=TARGET_COL,
        desc=desc,
        dynamic_feature_cols=dynamic_feature_cols,
        summary_builder=build_summary_feature_frame,
    )


# XGBoost 모델 저장에 문제가 없도록 feature 이름을 안전하고 중복 없게 정리한다.
def sanitize_column_names(columns: pd.Index) -> list[str]:
    return pipeline_utils.sanitize_column_names(columns)


#======== 모델 정의 및 학습 ========
# 보수적인 트리 설정으로 XGBRegressor 순서형 회귀 모델을 만든다.
def xgb_regressor_option(objective: str = "reg:squarederror") -> dict:
    return {
        "objective": objective,
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "max_depth": 3,
        "min_child_weight": 20,
        "gamma": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_lambda": 10.0,
        "reg_alpha": 0.0,
        "eval_metric": "rmse",
        "early_stopping_rounds": 40,
        "tree_method": "hist",
        "device": "cuda",
        "enable_categorical": True,
        "random_state": SEED,
        "n_jobs": -1,
    }


def compute_sample_weight(y: pd.Series) -> np.ndarray:
    y_array = y.to_numpy(dtype=int)
    counts = pd.Series(y_array).value_counts().to_dict()
    n_classes = len(CLASS_LABELS)
    base_weights = {
        label: len(y_array) / (n_classes * counts.get(label, 1))
        for label in CLASS_LABELS
    }
    ordinal_boost = {0: 1.0, 1: 1.25, 2: 2.0, 3: 1.5}
    weights = np.array(
        [base_weights[int(label)] * ordinal_boost[int(label)] for label in y_array],
        dtype=np.float32,
    )
    return weights / float(np.mean(weights))


# 전달받은 파라미터로 XGBRegressor를 생성하고 필요하면 학습 진행률을 보여줌
def build_xgb_regressor(params: dict, show_progress: bool) -> XGBRegressor:
    model_params = dict(params)
    n_estimators = int(model_params["n_estimators"])

    if show_progress:
        model_params["callbacks"] = [
            pipeline_utils.TqdmTrainingCallback(
                total_rounds=n_estimators,
                desc="Train XGBoost boosting rounds",
            )
        ]

    return XGBRegressor(**model_params)


# 선택된 XGBoost 파라미터로 최종 학습 모델을 학습한다.
def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    sample_weight: np.ndarray,
    params: dict | None = None,
) -> XGBRegressor:
    model = build_xgb_regressor(params or xgb_regressor_option(), show_progress=True)
    model.fit(
        X_train,
        y_train.astype(float),
        sample_weight=sample_weight,
        eval_set=[(X_validation, y_validation.astype(float))],
        verbose=False,
    )
    model.set_params(callbacks=None)
    return model


# Optuna trial에서 탐색할 XGBoost 하이퍼파라미터 후보를 생성한다.
def suggest_xgb_params(trial, model_objective: str) -> dict:
    params = xgb_regressor_option(model_objective)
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
        }
    )
    if model_objective == "reg:pseudohubererror":
        params["huber_slope"] = trial.suggest_float("huber_slope", 0.5, 5.0)
    return params


# Optuna로 validation metric을 최대화하는 XGBoost 파라미터를 탐색하고 결과를 저장한다.
def tune_xgb_params_with_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    sample_weight: np.ndarray,
    n_trials: int,
    timeout: int | None,
    output_dir: Path,
    model_objective: str,
    threshold_objective: str,
) -> dict:
    import optuna

    def objective(trial) -> float:
        params = suggest_xgb_params(trial, model_objective)
        model = build_xgb_regressor(params, show_progress=False)
        model.fit(
            X_train,
            y_train.astype(float),
            sample_weight=sample_weight,
            eval_set=[(X_validation, y_validation.astype(float))],
            verbose=False,
        )
        y_score = model.predict(X_validation)
        y_pred = apply_thresholds(y_score, DEFAULT_THRESHOLDS)
        return threshold_metric(y_validation, y_pred, threshold_objective)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        study_name=f"xgboost_tgt_fut_rg_clinical_case2_{threshold_objective}",
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)

    best_params = xgb_regressor_option(model_objective)
    best_params.update(study.best_params)
    trial_suffix = f"trial_{n_trials}"
    best_params_path = output_dir / f"optuna_best_params_{trial_suffix}.json"
    trials_csv_path = output_dir / f"optuna_trials_{trial_suffix}.csv"

    write_json(
        best_params_path,
        {
            "best_trial_number": study.best_trial.number,
            f"best_value_{threshold_objective}": float(study.best_value),
            "best_params": best_params,
        },
    )
    study.trials_dataframe().to_csv(trials_csv_path, index=False)
    return best_params


def validate_thresholds(thresholds: tuple[float, float, float]) -> tuple[float, float, float]:
    t1, t2, t3 = thresholds
    if not (t1 < t2 < t3):
        raise ValueError(f"Thresholds must satisfy T1 < T2 < T3: {thresholds}")
    return float(t1), float(t2), float(t3)


def apply_thresholds(
    y_score: np.ndarray | pd.Series,
    thresholds: tuple[float, float, float] = DEFAULT_THRESHOLDS,
) -> np.ndarray:
    thresholds = validate_thresholds(thresholds)
    return np.digitize(np.asarray(y_score, dtype=float), bins=thresholds).astype(int)


def threshold_metric(
    y_true: pd.Series,
    y_pred: np.ndarray,
    threshold_objective: str,
) -> float:
    if threshold_objective == "macro_f1":
        return float(f1_score(y_true, y_pred, average="macro"))
    if threshold_objective == "qwk":
        return float(
            cohen_kappa_score(
                y_true,
                y_pred,
                labels=CLASS_LABELS,
                weights="quadratic",
            )
        )
    raise ValueError(f"Unsupported threshold objective: {threshold_objective}")


def tune_thresholds_with_optuna(
    y_true: pd.Series,
    y_score: np.ndarray,
    n_trials: int,
    timeout: int | None,
    output_dir: Path,
    threshold_objective: str,
) -> tuple[float, float, float]:
    import optuna

    def objective(trial) -> float:
        t1 = trial.suggest_float("t1", -0.5, 1.5)
        t2 = trial.suggest_float("t2", t1 + 0.05, 2.5)
        t3 = trial.suggest_float("t3", t2 + 0.05, 3.5)
        y_pred = apply_thresholds(y_score, (t1, t2, t3))
        return threshold_metric(y_true, y_pred, threshold_objective)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        study_name=f"case2_threshold_{threshold_objective}",
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
    best_thresholds = (
        float(study.best_params["t1"]),
        float(study.best_params["t2"]),
        float(study.best_params["t3"]),
    )
    write_json(
        output_dir / "threshold_optimization.json",
        {
            "objective": threshold_objective,
            "best_trial_number": study.best_trial.number,
            f"best_value_{threshold_objective}": float(study.best_value),
            "default_thresholds": list(DEFAULT_THRESHOLDS),
            "best_thresholds": list(best_thresholds),
        },
    )
    study.trials_dataframe().to_csv(
        output_dir / "threshold_optimization_trials.csv", index=False
    )
    return validate_thresholds(best_thresholds)


#======== 성능 평가 지표 계산 ========
# clinical grade 예측 결과에 대해 계획된 성능 지표를 계산한다.
def evaluate(
    y_true: pd.Series,
    y_score: np.ndarray,
    thresholds: tuple[float, float, float],
) -> dict:
    y_pred = apply_thresholds(y_score, thresholds)
    labels = CLASS_LABELS
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    y_true_array = y_true.to_numpy(dtype=float)
    y_score_array = np.asarray(y_score, dtype=float)
    grade_2_3_true = y_true.to_numpy(dtype=int) >= 2
    grade_2_3_pred = y_pred >= 2
    metrics = {
        "thresholds": list(validate_thresholds(thresholds)),
        "mae": float(mean_absolute_error(y_true_array, y_score_array)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_array, y_score_array))),
        "qwk": float(
            cohen_kappa_score(
                y_true,
                y_pred,
                labels=labels,
                weights="quadratic",
            )
        ),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_accuracy": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "mean_abs_grade_error": float(np.mean(np.abs(y_pred - y_true.to_numpy()))),
        "grade_2_3_recall": recall_score(
            grade_2_3_true, grade_2_3_pred, zero_division=0
        ),
        "per_class_precision": {
            str(label): float(score)
            for label, score in zip(
                labels,
                precision_score(
                    y_true,
                    y_pred,
                    labels=labels,
                    average=None,
                    zero_division=0,
                ),
            )
        },
        "per_class_recall": {
            str(label): float(score)
            for label, score in zip(
                labels,
                recall_score(
                    y_true,
                    y_pred,
                    labels=labels,
                    average=None,
                    zero_division=0,
                ),
            )
        },
        "per_class_f1": {
            str(label): float(score)
            for label, score in zip(
                labels,
                f1_score(
                    y_true,
                    y_pred,
                    labels=labels,
                    average=None,
                    zero_division=0,
                ),
            )
        },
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


def evaluate_score_metrics(
    y_true: pd.Series,
    y_score: np.ndarray,
    thresholds: tuple[float, float, float],
) -> dict[str, float]:
    y_pred = apply_thresholds(y_score, thresholds)
    return {
        "mae": float(mean_absolute_error(y_true, y_score)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_score))),
        "qwk": float(
            cohen_kappa_score(
                y_true,
                y_pred,
                labels=CLASS_LABELS,
                weights="quadratic",
            )
        ),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


#======== 저장 모델 로드 및 검증 데이터 재구성 ========
def load_model_bundle(
    model_joblib_path: Path,
) -> tuple[XGBRegressor, list[str] | None, tuple[float, float, float]]:
    bundle = joblib.load(model_joblib_path)
    if isinstance(bundle, dict):
        model = bundle["model"]
        feature_columns = bundle.get("feature_columns")
        thresholds = tuple(bundle.get("thresholds", DEFAULT_THRESHOLDS))
    else:
        model = bundle
        feature_columns = None
        thresholds = DEFAULT_THRESHOLDS
    return model, feature_columns, validate_thresholds(thresholds)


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
    extra = [col for col in X.columns if col not in feature_columns]
    if extra:
        raise ValueError(
            f"Validation features contain {len(extra)} unexpected columns: "
            f"{extra[:10]}"
        )
    return X.loc[:, feature_columns]


def build_validation_features_from_saved_splits(
    train_split_csv: Path,
    validation_split_csv: Path,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    train_df = load_dataset(train_split_csv)
    validation_df = load_dataset(validation_split_csv)
    train_row_frame, validation_row_frame, _ = build_row_feature_frames(
        train_df, validation_df
    )
    dynamic_feature_cols = infer_dynamic_feature_columns(train_row_frame)
    X_validation, y_validation, validation_meta = build_case2_summary_frame(
        validation_row_frame,
        desc="Build validation summary features",
        dynamic_feature_cols=dynamic_feature_cols,
    )
    X_validation = align_feature_columns(X_validation, feature_columns)
    return X_validation, y_validation, validation_meta


#======== 학습 결과 및 성능지표 저장 ========
def save_validation_predictions(
    path: Path,
    validation_meta: pd.DataFrame,
    y_validation: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> None:
    validation_predictions = validation_meta.copy()
    validation_predictions["y_true"] = y_validation.to_numpy()
    validation_predictions["y_score_continuous"] = y_score
    validation_predictions["y_pred"] = y_pred

    path.parent.mkdir(parents=True, exist_ok=True)
    validation_predictions.to_csv(path, index=False)


# 트리 개수별 train/validation 지표를 계산해 epoch 그래프와 같은 용도로 사용한다.
def build_learning_curve(
    model: XGBRegressor,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    thresholds: tuple[float, float, float],
) -> pd.DataFrame:
    n_rounds = model.get_booster().num_boosted_rounds()
    rows = []

    for round_idx in tqdm(
        range(1, n_rounds + 1),
        desc="Evaluate learning curve",
        unit="round",
    ):
        train_score = model.predict(X_train, iteration_range=(0, round_idx))
        validation_score = model.predict(
            X_validation, iteration_range=(0, round_idx)
        )

        train_metrics = evaluate_score_metrics(y_train, train_score, thresholds)
        validation_metrics = evaluate_score_metrics(
            y_validation, validation_score, thresholds
        )
        row = {"round": round_idx}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update(
            {f"validation_{key}": value for key, value in validation_metrics.items()}
        )
        rows.append(row)

    return pd.DataFrame(rows)


def prepare_matplotlib() -> None:
    pipeline_utils.prepare_matplotlib()


def save_learning_curve_plot(path: Path, learning_curve: pd.DataFrame) -> None:
    prepare_matplotlib()
    import matplotlib.pyplot as plt

    metrics = ["mae", "rmse", "qwk", "macro_f1"]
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
        if metric in {"qwk", "macro_f1"}:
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


def shap_group_names() -> list[str]:
    success_groups = [f"correct_class_{label}" for label in CLASS_LABELS]
    error_pairs = [
        (0, 1),
        (1, 0),
        (1, 2),
        (2, 1),
        (2, 3),
        (3, 2),
        (0, 2),
        (2, 0),
        (1, 3),
        (3, 1),
        (0, 3),
        (3, 0),
    ]
    error_groups = [f"error_true_{true}_pred_{pred}" for true, pred in error_pairs]
    return success_groups + error_groups


def shap_group_name(y_true: int, y_pred: int) -> str:
    if y_true == y_pred:
        return f"correct_class_{y_true}"
    return f"error_true_{y_true}_pred_{y_pred}"


def safe_filename_value(value) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value)).strip("_")


def selected_window_plot_path(output_dir: Path, window: pd.Series) -> Path:
    y_true = int(window["y_true"])
    y_pred = int(window["y_pred"])
    if y_true == y_pred:
        directory = output_dir / "pred_success_shap" / f"class{y_true}"
    else:
        diff = abs(y_pred - y_true)
        directory = (
            output_dir
            / "pred_failed_shap"
            / f"diff_{diff}"
            / f"class{y_true}_class{y_pred}"
        )

    filename = (
        f"stay_{safe_filename_value(window['stay_id'])}_"
        f"window_{safe_filename_value(window['window_end'])}_"
        f"true_{y_true}_pred_{y_pred}_top20.png"
    )
    return directory / filename


def build_window_result_frame(
    meta: pd.DataFrame,
    y_true: pd.Series,
    y_score: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    y_true_array = y_true.to_numpy(dtype=int)
    y_pred_array = np.asarray(y_pred, dtype=int)
    window_result = meta.reset_index(drop=True).copy()
    window_result.insert(0, "row_index", np.arange(len(window_result)))
    window_result["y_true"] = y_true_array
    window_result["y_score"] = np.asarray(y_score, dtype=float)
    window_result["y_pred"] = y_pred_array
    window_result["abs_error"] = np.abs(y_pred_array - y_true_array)
    window_result["group"] = [
        shap_group_name(int(true), int(pred))
        for true, pred in zip(y_true_array, y_pred_array)
    ]
    return window_result


def select_windows_for_shap(
    window_result: pd.DataFrame,
    max_windows_per_group: int = 10,
) -> tuple[pd.DataFrame, dict]:
    selected_groups = []
    selection_summary = {}

    for group_idx, group_name in enumerate(shap_group_names()):
        candidates = window_result[window_result["group"] == group_name].copy()
        candidate_count = int(len(candidates))
        candidate_stay_count = int(candidates["stay_id"].nunique())

        if candidate_count == 0:
            selected = candidates
            selection_rule = "no_candidate"
        elif candidate_count < max_windows_per_group:
            selected = candidates
            selection_rule = "all_candidates_under_limit"
        else:
            selected_rows = []
            shuffled_stays = (
                candidates["stay_id"]
                .drop_duplicates()
                .sample(frac=1.0, random_state=SEED + group_idx)
                .tolist()
            )
            for stay_order, stay_id in enumerate(shuffled_stays):
                stay_candidates = candidates[candidates["stay_id"] == stay_id]
                selected_row = stay_candidates.sample(
                    n=1,
                    random_state=SEED + group_idx * 1000 + stay_order,
                )
                selected_rows.append(selected_row)
                if len(selected_rows) >= max_windows_per_group:
                    break

            if selected_rows:
                selected = pd.concat(selected_rows, ignore_index=True)
            else:
                selected = candidates.iloc[0:0].copy()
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

    if selected_groups:
        selected_windows = pd.concat(selected_groups, ignore_index=True)
    else:
        selected_windows = window_result.iloc[0:0].copy()

    return selected_windows, selection_summary


def save_single_window_shap_plot(
    path: Path,
    window: pd.Series,
    feature_names: pd.Index,
    contributions: np.ndarray,
    top_n: int = 20,
) -> None:
    prepare_matplotlib()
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
    ax.barh(
        contribution_df["feature"],
        contribution_df["contribution"],
        color=colors,
    )
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Contribution to continuous risk score")
    ax.set_title(
        "SHAP contribution "
        f"stay={window['stay_id']} "
        f"true={int(window['y_true'])} pred={int(window['y_pred'])}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_selected_window_shap_outputs(
    selected_windows: pd.DataFrame,
    feature_contribs: np.ndarray,
    feature_names: pd.Index,
    output_dir: Path,
) -> dict:
    selected_windows_path = output_dir / "xgboost_selected_windows.csv"
    selected_columns = [
        "group",
        "stay_id",
        "window_end",
        "y_true",
        "y_score",
        "y_pred",
        "abs_error",
    ]
    selected_windows[selected_columns].to_csv(selected_windows_path, index=False)

    long_rows = []
    plot_paths = []
    for _, window in selected_windows.iterrows():
        row_index = int(window["row_index"])
        row_contribs = feature_contribs[row_index]
        long_rows.append(
            pd.DataFrame(
                {
                    "group": window["group"],
                    "stay_id": window["stay_id"],
                    "window_end": window["window_end"],
                    "y_true": int(window["y_true"]),
                    "y_score": float(window["y_score"]),
                    "y_pred": int(window["y_pred"]),
                    "abs_error": int(window["abs_error"]),
                    "feature": feature_names,
                    "contribution": row_contribs,
                    "abs_contribution": np.abs(row_contribs),
                }
            )
        )

        plot_path = selected_window_plot_path(output_dir, window)
        save_single_window_shap_plot(
            plot_path,
            window,
            feature_names,
            row_contribs,
        )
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
                "stay_id",
                "window_end",
                "y_true",
                "y_score",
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


def save_shap_summary(
    model: XGBRegressor,
    X: pd.DataFrame,
    meta: pd.DataFrame,
    y_true: pd.Series,
    y_score: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
) -> dict:
    prepare_matplotlib()
    import matplotlib.pyplot as plt

    if len(X) == 0:
        return {"enabled": False, "reason": "empty input"}
    if len(X) != len(meta):
        return {
            "enabled": False,
            "reason": f"X/meta length mismatch: {len(X)} != {len(meta)}",
        }
    if len(X) != len(y_true) or len(X) != len(y_score) or len(X) != len(y_pred):
        return {
            "enabled": False,
            "reason": (
                "X/y length mismatch: "
                f"X={len(X)}, y_true={len(y_true)}, "
                f"y_score={len(y_score)}, y_pred={len(y_pred)}"
            ),
        }
    if "stay_id" not in meta.columns:
        return {"enabled": False, "reason": "meta does not include stay_id"}

    X_for_shap = X.reset_index(drop=True)
    meta_for_shap = meta.reset_index(drop=True).copy()
    selected_stay_ids = sorted(meta_for_shap["stay_id"].dropna().unique().tolist())
    row_count = len(X_for_shap)
    stay_count = len(selected_stay_ids)
    try:
        dmatrix = DMatrix(X_for_shap, enable_categorical=True)
        contribs = model.get_booster().predict(dmatrix, pred_contribs=True)
        contrib_array = np.asarray(contribs)
        feature_contribs = contrib_array[:, :-1]
        bias_values = contrib_array[:, -1]

        mean_abs_contrib = (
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
        mean_abs_contrib.to_csv(importance_path, index=False)

        top_features = mean_abs_contrib.head(30).iloc[::-1]
        summary_plot_path = output_dir / "xgboost_pred_contribs_top30.png"
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(
            top_features["feature"],
            top_features["mean_abs_contribution"],
            color="#2f6f8f",
        )
        ax.set_title("XGBoost Built-in SHAP Contributions")
        ax.set_xlabel("Mean absolute contribution to continuous risk score")
        plt.tight_layout()
        fig.savefig(summary_plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        contrib_sample_path = output_dir / "xgboost_pred_contribs_sample.csv"
        contrib_sample = pd.DataFrame(
            feature_contribs,
            columns=X_for_shap.columns,
            index=X_for_shap.index,
        )
        for meta_col in reversed([col for col in ["stay_id", "window_end"] if col in meta_for_shap]):
            contrib_sample.insert(0, meta_col, meta_for_shap[meta_col].to_numpy())
        contrib_sample["bias"] = bias_values
        contrib_sample.to_csv(contrib_sample_path, index=False)

        contrib_frame = pd.DataFrame(feature_contribs, columns=X_for_shap.columns)
        contrib_frame["stay_id"] = meta_for_shap["stay_id"].to_numpy()
        stay_rows = []
        for stay_id, stay_group in contrib_frame.groupby("stay_id", sort=True):
            stay_feature_contribs = stay_group.drop(columns=["stay_id"])
            stay_summary = pd.DataFrame(
                {
                    "stay_id": stay_id,
                    "feature": stay_feature_contribs.columns,
                    "mean_abs_contribution": np.abs(stay_feature_contribs).mean(axis=0),
                    "mean_contribution": stay_feature_contribs.mean(axis=0),
                    "row_count": int(len(stay_group)),
                }
            )
            stay_rows.append(stay_summary)

        by_stay = (
            pd.concat(stay_rows, ignore_index=True)
            .sort_values(["stay_id", "mean_abs_contribution"], ascending=[True, False])
            .reset_index(drop=True)
        )
        by_stay_path = output_dir / "xgboost_pred_contribs_by_stay.csv"
        by_stay.to_csv(by_stay_path, index=False)

        heatmap_path = output_dir / "xgboost_pred_contribs_by_stay_top30_heatmap.png"
        top30_features = mean_abs_contrib.head(30)["feature"].tolist()
        heatmap_data = (
            by_stay[by_stay["feature"].isin(top30_features)]
            .pivot(index="feature", columns="stay_id", values="mean_abs_contribution")
            .reindex(top30_features)
        )
        fig_width = max(10, min(24, 0.35 * max(1, heatmap_data.shape[1])))
        fig_height = max(8, 0.28 * max(1, heatmap_data.shape[0]))
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        image = ax.imshow(heatmap_data.fillna(0.0), aspect="auto", cmap="Blues")
        fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="mean |contribution|")
        ax.set_title("XGBoost Built-in SHAP Contributions by stay_id")
        ax.set_xlabel("stay_id")
        ax.set_ylabel("feature")
        ax.set_xticks(np.arange(heatmap_data.shape[1]), heatmap_data.columns, rotation=90)
        ax.set_yticks(np.arange(heatmap_data.shape[0]), heatmap_data.index)
        fig.tight_layout()
        fig.savefig(heatmap_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        window_result = build_window_result_frame(
            meta_for_shap,
            y_true.reset_index(drop=True),
            y_score,
            y_pred,
        )
        selected_windows, selection_summary = select_windows_for_shap(window_result)
        selected_window_output = save_selected_window_shap_outputs(
            selected_windows,
            feature_contribs,
            X_for_shap.columns,
            output_dir,
        )

        return {
            "enabled": True,
            "method": "xgboost_booster_predict_pred_contribs",
            "selection_unit": "stay_id",
            "stay_count": int(stay_count),
            "row_count": int(row_count),
            "top30_plot_png": str(summary_plot_path),
            "by_stay_top30_heatmap_png": str(heatmap_path),
            "mean_abs_contribution_csv": str(importance_path),
            "sample_contributions_csv": str(contrib_sample_path),
            "by_stay_contribution_csv": str(by_stay_path),
            "selected_windows": selected_window_output,
            "group_selection_summary": selection_summary,
            "bias_mean": float(np.mean(bias_values)),
        }
    except Exception as exc:
        return {"enabled": False, "reason": str(exc)}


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
    pipeline_utils.write_json(path, data)


def load_json(path: Path) -> dict:
    return pipeline_utils.load_json(path)


#======== 전체 학습 실행 흐름 ========
# 로드, 분할, lag 확장, 학습, 평가, 저장까지 전체 학습 흐름을 실행한다.
def main() -> None:
    args = parse_args()
    log_path = setup_run_logging(args.output_dir, args)

    if args.auc_metrics_only:
        raise ValueError(
            "--auc-metrics-only is not supported in Case2 XGBRegressor mode. "
            "Use metrics.json outputs: MAE, RMSE, QWK, macro F1, per-class metrics."
        )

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

    train_df, validation_df, split_source = load_or_create_split_datasets(
        args.csv,
        args.train_split_csv,
        args.validation_split_csv,
        args.validation_size,
    )

    with timed_step("Build row-level feature frames"):
        (
            train_row_frame,
            validation_row_frame,
            feature_metadata,
        ) = build_row_feature_frames(
            train_df, validation_df
        )

    with timed_step("Infer dynamic feature columns"):
        dynamic_feature_cols = infer_dynamic_feature_columns(train_row_frame)
        feature_metadata["dynamic_feature_columns"] = dynamic_feature_cols
        feature_metadata["static_current_columns"] = [
            col
            for col in feature_metadata["raw_feature_columns"]
            if col not in dynamic_feature_cols
        ]

    with timed_step("Build train summary frame"):
        X_train, y_train, train_meta = build_case2_summary_frame(
            train_row_frame,
            desc="Build train summary features",
            dynamic_feature_cols=dynamic_feature_cols,
        )

    with timed_step("Build validation summary frame"):
        X_validation, y_validation, validation_meta = build_case2_summary_frame(
            validation_row_frame,
            desc="Build validation summary features",
            dynamic_feature_cols=dynamic_feature_cols,
        )

    feature_columns = X_train.columns.tolist()
    X_train = align_feature_columns(X_train, feature_columns)
    X_validation = align_feature_columns(X_validation, feature_columns)

    with timed_step("Build missing-rate report"):
        raw_missing_rate_ge_90 = {}
        if split_source == "created_from_source_csv":
            raw_missing_rate_ge_90 = (
                pd.concat([train_df, validation_df], ignore_index=True)
                .isna()
                .mean()
                .loc[lambda s: s >= 0.90]
                .sort_values(ascending=False)
                .to_dict()
            )
        missing_report = {
            "raw_missing_rate_ge_90": raw_missing_rate_ge_90,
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

    sample_weight = compute_sample_weight(y_train)
    selected_xgb_params = xgb_regressor_option(args.model_objective)
    optuna_output = None
    if not args.no_optuna:
        with timed_step("Tune XGBoost hyperparameters with Optuna"):
            selected_xgb_params = tune_xgb_params_with_optuna(
                X_train,
                y_train,
                X_validation,
                y_validation,
                sample_weight,
                args.n_trials,
                args.optuna_timeout,
                args.output_dir,
                args.model_objective,
                args.threshold_objective,
            )
            trial_suffix = f"trial_{args.n_trials}"
            optuna_output = {
                "best_params_json": str(
                    args.output_dir / f"optuna_best_params_{trial_suffix}.json"
                ),
                "trials_csv": str(
                    args.output_dir / f"optuna_trials_{trial_suffix}.csv"
                ),
                "n_trials": args.n_trials,
                "timeout": args.optuna_timeout,
                "optimized_metric": args.threshold_objective,
            }

    with timed_step("Train XGBoost model"):
        model = train_model(
            X_train,
            y_train,
            X_validation,
            y_validation,
            sample_weight,
            selected_xgb_params,
        )

    with timed_step("Tune thresholds on fixed validation predictions"):
        validation_score = model.predict(X_validation)
        thresholds = tune_thresholds_with_optuna(
            y_validation,
            validation_score,
            args.threshold_trials,
            args.optuna_timeout,
            args.output_dir,
            args.threshold_objective,
        )

    with timed_step("Evaluate validation metrics"):
        validation_pred = apply_thresholds(validation_score, thresholds)
        metrics = evaluate(y_validation, validation_score, thresholds)

    with timed_step("Build round-by-round learning curve"):
        learning_curve = build_learning_curve(
            model, X_train, y_train, X_validation, y_validation, thresholds
        )

    model_path = args.output_dir / "xgboost_target_clinical.json"
    with timed_step("Save model files"):
        model.save_model(model_path)
        joblib.dump(
            {
                "model": model,
                "feature_columns": feature_columns,
                "feature_metadata": feature_metadata,
                "thresholds": thresholds,
                "model_objective": args.model_objective,
                "threshold_objective": args.threshold_objective,
            },
            args.output_dir / "xgboost_target_clinical.joblib",
        )

    validation_predictions_path = (
        args.validation_predictions_csv
        or args.output_dir / "validation_predictions.csv"
    )
    with timed_step("Save validation predictions"):
        save_validation_predictions(
            validation_predictions_path,
            validation_meta,
            y_validation,
            validation_pred,
            validation_score,
        )

    learning_curve_path = args.output_dir / "learning_curve.csv"
    learning_curve_plot_path = args.output_dir / "learning_curve.png"
    with timed_step("Save learning curve CSV and PNG"):
        learning_curve.to_csv(learning_curve_path, index=False)
        save_learning_curve_plot(learning_curve_plot_path, learning_curve)

    confusion_matrix_plot_path = args.output_dir / "confusion_matrix.png"
    with timed_step("Save validation confusion matrix PNG"):
        save_confusion_matrix_plot(confusion_matrix_plot_path, metrics)

    shap_output = {"enabled": False, "reason": "skipped"}
    if not args.skip_shap:
        with timed_step("Save SHAP summary"):
            shap_output = save_shap_summary(
                model,
                X_validation,
                validation_meta,
                y_validation,
                validation_score,
                validation_pred,
                args.output_dir,
            )

    run_metadata = {
        "input_csv": str(args.csv),
        "case_name": CASE_NAME,
        "case_description": CASE_DESCRIPTION,
        "target": TARGET_COL,
        "seed": SEED,
        "lag_hours": LAG_HOURS,
        "split_source": split_source,
        "train_rows_raw": int(len(train_df)),
        "validation_rows_raw": int(len(validation_df)),
        "train_stay_count": int(train_df["stay_id"].nunique()),
        "validation_stay_count": int(validation_df["stay_id"].nunique()),
        "train_summary_rows": int(len(X_train)),
        "validation_summary_rows": int(len(X_validation)),
        "summary_feature_count": int(X_train.shape[1]),
        "dynamic_feature_count": int(len(dynamic_feature_cols)),
        "static_current_feature_count": int(
            len(feature_metadata["static_current_columns"])
        ),
        "summary_stats": list(SUMMARY_STATS),
        "threshold_count_specs": THRESHOLD_COUNT_SPECS,
        "train_split_csv": str(args.train_split_csv),
        "validation_split_csv": str(args.validation_split_csv),
        "log_file": str(log_path),
        "model_json": str(model_path),
        "learning_curve_csv": str(learning_curve_path),
        "learning_curve_png": str(learning_curve_plot_path),
        "confusion_matrix_png": str(confusion_matrix_plot_path),
        "use_optuna": not args.no_optuna,
        "model_objective": args.model_objective,
        "threshold_objective": args.threshold_objective,
        "thresholds": list(thresholds),
        "shap": shap_output,
        "sample_weight": {
            "method": "inverse_frequency_x_ordinal_boost",
            "ordinal_boost": {"0": 1.0, "1": 1.25, "2": 2.0, "3": 1.5},
        },
        "selected_xgb_params": selected_xgb_params,
    }
    if optuna_output is not None:
        run_metadata["optuna"] = optuna_output

    write_json(args.output_dir / "metrics.json", metrics)
    write_json(args.output_dir / "run_metadata.json", run_metadata)
    write_json(args.output_dir / "feature_metadata.json", feature_metadata)
    write_json(args.output_dir / "missing_report.json", missing_report)

    print("Training complete")
    print(json.dumps(run_metadata, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
