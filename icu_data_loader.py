#!/usr/bin/env python3
"""
Build ICU full-dataset NumPy artifacts for 6h-lead, 24h-horizon death prediction.

Definition:
  X(t): input features ending at window_end = t
  y(t): direct label from stay-level death_time inferred by ref_tte_death
  effective death window: (t+6h, t+30h]
"""

from __future__ import annotations

import argparse
import atexit 
import hashlib
import json
import shutil
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

import xgboost_pipeline_utils as pipeline_utils


# log / console output을 동시에 실행하는 스트림 래퍼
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


# 데이터 처리 진행률 표시
try:
    from tqdm.auto import tqdm
except ImportError:
    class _TqdmFallback:
        def __init__(self, iterable=None, total=None, desc=None, unit=None):
            self.iterable = iterable
            self.desc = desc

        def __enter__(self):
            if self.desc:
                print(f"[start] {self.desc}")
            return self

        def __exit__(self, exc_type, exc, tb):
            if self.desc:
                print(f"[done] {self.desc}")
            return False

        def __iter__(self):
            return iter(self.iterable)

        def update(self, n=1):
            return None

        def set_postfix_str(self, text):
            if self.desc:
                print(f"[{self.desc}] {text}")

    def tqdm(iterable=None, total=None, desc=None, unit=None):
        return _TqdmFallback(iterable=iterable, total=total, desc=desc, unit=unit)


# 데이터셋 컬럼에서 정적 변수 / 제외 변수 관리 객체
@dataclass(frozen=True)
class FeaturePolicy:
    except_cols: list[str]
    static_cols: list[str]


# 데이터 처리에 사용될 csv 파일명 패턴
CSV_PATTERN = "v17_part_*.csv"
# 전체 데이터셋 위치(CSV 파일 찾음)
PARTS_DIR = Path("sample/v17/dataset")
# Train / Validation Dataset 저장 위치
# 만일 둘 다 이미 존재할 경우 기존 분할 데이터셋을 재사용하여 전처리
# 하나만 존재하면 오류 발생
TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
# 전처리 과정 로그, NumPy 형식 데이터셋, 데이터셋 메타데이터 저장
OUTPUT_DIR = Path("sample/preprocessed_v17")
# NumPy 형식 데이터 저장 경로
ARTIFACT_DIR_NAME = "numpy_dataset"

# 데이터 전처리 과정 로그 파일
LOG_FILE_NAME = "preprocessed_data_load.log"
# 기존 데이터를 Train / Validation 분할한 정보
SPLIT_MANIFEST_PATH = Path("sample/v17/icu_data_loader_split_manifest.csv")
# 데이터셋 분할 결과
SPLIT_METADATA_PATH = Path("sample/v17/icu_data_loader_split_metadata.json")

# 랜덤 시드 고정
SPLIT_SEED = 42
# validation 비율
VALIDATION_SIZE = 0.30
# Train / Validation Dataset 둘 다 Positive row를 POSITIVE_ROW_RATE_TARGET 만큼 분배하기 위한 분할 랜덤 탐색 횟수
SPLIT_SEARCH_ITERATIONS = 50000
# Train / Validation Dataset에서 positive row 비율 목표값
POSITIVE_ROW_RATE_TARGET = 0.02
# 분할 랜덤 서치시 positive row 비율 목표값 허용 오차
POSITIVE_ROW_RATE_TOLERANCE = 0.003

# 기본 생성 split 범위. both/train/validation 중 선택
SPLIT_TO_BUILD = "both"
# 데이터 분할 테스트시 갯수 제한
MAX_FILES = None

# 데이터셋 분할 후 기존 Numpy 형식 데이터 삭제 여부
DELETE_PARTS = False
# 기존 Numpy 형식 데이터 재사용 여부
REUSE_NUMPY = False
# 기존 Numpy 형식 데이터 덮어쓰기 여부
OVERWRITE_NUMPY = False
# 기존 split CSV 파일을 덮어쓰기 여부
OVERWRITE_SPLIT = False

# 환자 구분용 변수
GROUP_COL = "stay_id"
# 데이터 전처리시 사용할 시점, window_end 기준으로 tgt_unexp_death 제거 및 전처리
TIME_COL = "window_end"
# 사망까지 남은 시간
REF_TTE_DEATH_COL = "ref_tte_death"
# 타겟 컬럼
SOURCE_TARGET_COL = "tgt_unexp_death"
# loader가 내부 계산으로 생성해 y/CSV view에 표시하는 학습 라벨명이다.
TARGET_COL = "tgt_unexp_death"
# 사망 예측 시점 / window_end + LEADHOURS  >= ref_tte_death 이후 행만 고려
LEAD_HOURS = 6
HORIZON_HOURS = 24
# 사망 예측 시점은 [t+6, t+30] 범위
EFFECTIVE_HORIZON_HOURS = LEAD_HOURS + HORIZON_HOURS

# 데이터 가공후 데이터셋 버전 관리 라벨
TARGET_DEFINITION_VERSION = 5
# metadata에 기록할 라벨 생성 방식 이름이다.
LABEL_MODE = "tgt_unexp_death_over6h"

EFFECTIVE_WINDOW = "(t+6h,t+30h]"
INPUT_WINDOW = "[t-23h, t]"
WINDOW_SIZE = 24

# 정적 변수 / 데이터셋에 포함
STATIC_COLS = [
    # 인구통계/입원 (11개)
    "age",
    "gender",
    "admission_type_elective",
    "icu_readmission",
    "service_change",
    "hours_before_icu",
    # 진단 (14개)
    "active_dx_count",
    "dx_cardiac",
    "dx_respiratory",
    "dx_renal",
    "dx_liver",
    "dx_diabetes",
    "dx_sepsis_history",
    "charlson_comorbidity",
    # 수술/시술 (9개)
    # "surgical_flag",
    # "surgery_cardiac",
    # "surgery_abdominal",
    # "surgery_orthopedic",
]

# TODO : 입력에서 제외할 컬럼 명시
# Dataset 가공시 제거할 컬럼 목록
EXCEPT_COLS = [
    # 식별자 (5개)
    # "stay_id",
    # "hadm_id",
    # "subject_id",
    # "window_start",
    # "window_end",

    # 인구통계/입원(11개)
    # "hours_since_icu_admission",
    # "hours_since_hospital_admission",
    # "age",
    # "gender",
    # "admission_type_elective",
    # "icu_readmission",
    # "service_change",
    # "first_careunit",
    # "patient_weight",
    # "hours_before_icu",
    # "cur_service",

    # 진단(14개)
    # "active_dx_count",
    # "primary_diagnosis_category",
    # "primary_diagnosis_label",
    # "secondary_diagnosis_1",
    # "secondary_diagnosis_2",
    # "secondary_diagnosis_3",
    # "secondary_diagnosis_4",
    # "dx_cardiac",
    # "dx_respiratory",
    # "dx_renal",
    # "dx_liver",
    # "dx_diabetes",
    # "dx_sepsis_history",
    # "charlson_comorbidity"

    # 수술/시술 (9개)
    # "surgical_flag",
    # "procedure_count",
    # "surgery_cardiac",
    # "surgery_abdominal",
    # "surgery_orthopedic",
    "primary_procedure_label",
    "primary_procedure_category",
    "secondary_procedure_1",
    "secondary_procedure_2",

    # 활력징후 (17개)
    # "heart_rate",
    # "systolic_bp",
    # "diastolic_bp",
    # "respiratory_rate",
    # "spo2",
    # "temperature",
    # "gcs_eye",
    # "gcs_verbal",
    # "gcs_motor",
    # "gcs_total",
    "fio2",
    "o2_flow",
    "o2_device_category",
    "niv_active",
    "hfnc_active",
    "ventilator_mode",
    # "map_calculated"

    # 검사실 (25개)
    # "hours_since_last_lab",
    # "lab_lactate",
    # "lab_wbc",
    # "lab_creatinine",
    # "lab_bilirubin_total",
    # "lab_platelet", 
    # "lab_pao2",
    # "lab_paco2",
    # "lab_ph",
    # "lab_hemoglobin",
    # "lab_glucose",
    # "lab_potassium",
    # "lab_sodium",
    # "lab_ica",
    # "lab_troponin",
    # "lab_bnp",
    # "lab_procalcitonin"
    # "lab_crp",
    # "lab_inr",
    # "lab_albumin",
    # "lab_bun",
    # "lab_alt",
    # "lab_ast",
    "lab_order_frequency_24h",
    "baseline_creatinine",

    # 약물/처치 (23개)
    # "hypnotic_count",
    # "opioid_active",
    # "benzodiazepine_active",
    # "paralytic_active",
    # "nitroglycerin_active",
    # "nitroglycerin_rate",
    "vaso_norepinephrine_rate",
    "vaso_vasopressin_rate",
    "vaso_epinephrine_rate",
    "vaso_dopamine_rate",
    "vaso_dobutamine_rate",
    "vaso_phenylephrine_rate",
    "vasopressor_count",
    "mechanical_ventilation",
    # "antibiotics_active",
    "vasopressor_rate_change_4h",
    "vasopressor_rate_change_2h",
    "vasopressor_escalating",
    "vasopressor_weaning",
    # "steroid_use",
    # "anticoagulation",
    "transfusion_recent",
    "vasopressor_fluid_interaction"

    # 수액/소변(5개)
    "iv_fluid_volume_4h",
    # "fluid_bolus_count_4h",
    # "urine_ml_kg_hr_24h",
    # "urine_ml_kg_hr_6h",
    "urine_ml_kg_hr_12h"

    # 추세 - 바이탈 (5개)
    "heart_rate_trend",
    # "map_calculated_trend",
    # "spo2_trend",
    # "temperature_trend",
    "respiratory_rate_trend"

    # 추세 - 검사실(11개)
    "lab_lactate_trend",
    # "lab_creatinine_trend",
    # "lab_wbc_trend",
    # "lab_platelet_trend",
    # "lab_potassium_trend",
    # "lab_hemoglobin_trend",
    # "lab_bun_trend",
    # "lab_sodium_trend",
    # "lab_inr_trend",
    # "lab_bilirubin_total_trend",
    # "hgb_trend_with_transfusion",

    # 변동성(4개)
    # "var_heart_rate_6h",
    # "var_map_6h",
    # "var_resp_rate_6h",
    # "var_spo2_6h"

    # 역치 교차(5개)
    # "crossing_hr_high_6h",
    # "crossing_map_low_6h",
    # "crossing_rr_high_6h",
    # "crossing_spo2_low_6h",
    # "crossing_total_6h"

    # 결측 정보(20개)
    # "miss_lab_troponin",
    # "gap_lab_troponin",
    # "miss_lab_bnp",
    # "gap_lab_bnp",
    # "miss_lab_procalcitonin",
    # "gap_lab_procalcitonin",
    # "miss_lab_crp",
    # "gap_lab_crp",
    # "miss_lab_lactate",
    # "gap_lab_lactate",
    # "miss_lab_bilirubin_total",
    # "gap_lab_bilirubin_total",
    # "miss_lab_pao2",
    # "gap_lab_pao2",
    # "miss_lab_paco2",
    # "gap_lab_paco2",
    # "miss_lab_ph",
    # "gap_lab_ph",
    # "miss_lab_ica",
    # "gap_lab_ica"

    # 복합점수 - SOFA (8개)
    "sofa_respiratory",
    "sofa_coagulation",
    "sofa_liver",
    "sofa_cardiovascular",
    "sofa_cns",
    "sofa_renal",
    "sofa_total",
    "sofa_delta",
    # 복합점수 - 기타 (6개)
    # "news2_score",
    # "qsofa",
    # "shock_index",
    # "pf_ratio",
    # "time_of_day",
    # "is_night"
    # 치료반응 (16개)
    "fio2_change_4h",
    "fio2_escalating",
    # "fluid_intake_rate_change_4h",
    "map_vasopressor_efficiency",
    "map_response_to_vasopressor_4h",
    # "uo_fluid_response_ratio",
    "spo2_fio2_efficiency",
    # "lactate_response_to_treatment",
    "treatment_intensity_score",
    "total_active_infusions",
    "renal_support_dependency",
    "net_fluid_balance_4h",
    # "sedation_intensity_score",
    "o2_escalation",
    "o2_support_level",
    # "cr_ratio_to_baseline"

    # 서브라벨 (17개)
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
    
    # 현재 위험등급 (6개)
    "cur_rg_cns",
    "cur_rg_coag",
    "cur_rg_cv",
    "cur_rg_liver",
    "cur_rg_ren",
    "cur_rg_resp",

    # Informative Censoring (1개)
    "censoring_type",

    # 목표변수 (19개)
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

    # 참조변수 (17개)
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

    # 정의서 외/loader 생성 컬럼
    "cur_sofa_cv",
    "cur_sofa_resp",
    "cur_sofa_ren",
    "cur_sofa_liver",
    "cur_sofa_coag",
    "cur_sofa_cns",
    "cur_sofa_total",

    # 타겟 변수
    TARGET_COL,
]


DEFAULT_FEATURE_POLICY = FeaturePolicy(
    except_cols=EXCEPT_COLS,
    static_cols=STATIC_COLS,
)


# 데이터셋 해시값 관리
def feature_policy_hash(policy: FeaturePolicy) -> str:
    payload = {
        "except_cols": policy.except_cols,
        "static_cols": policy.static_cols,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# CLI 옵션
# 기본적으로 옵션은 파일 상단 전역변수로 관리
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ICU NumPy data loader artifacts for direct gap6/h24 death label."
    )
    parser.add_argument("--parts-dir", type=Path, default=PARTS_DIR)
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--split-manifest", type=Path, default=SPLIT_MANIFEST_PATH)
    parser.add_argument("--split-metadata", type=Path, default=SPLIT_METADATA_PATH)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--validation-size", type=float, default=VALIDATION_SIZE)
    parser.add_argument("--split-search-iterations", type=int, default=SPLIT_SEARCH_ITERATIONS)
    parser.add_argument("--positive-row-rate-target", type=float, default=POSITIVE_ROW_RATE_TARGET)
    parser.add_argument(
        "--positive-row-rate-tolerance",
        type=float,
        default=POSITIVE_ROW_RATE_TOLERANCE,
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-pattern", default=CSV_PATTERN)
    parser.add_argument("--split", choices=("both", "train", "validation"), default=SPLIT_TO_BUILD)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--max-files", type=int, default=MAX_FILES)
    parser.add_argument("--delete-parts", action="store_true", default=DELETE_PARTS)
    parser.add_argument("--reuse-numpy", action="store_true", default=REUSE_NUMPY)
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE_NUMPY)
    parser.add_argument("--overwrite-split", action="store_true", default=OVERWRITE_SPLIT)
    return parser.parse_args()


# json 파일 생성
def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


_LOGGING_ACTIVE = False


# 로깅 설정
def setup_loader_logging(output_dir: Path) -> Path:
    global _LOGGING_ACTIVE
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / LOG_FILE_NAME
    if _LOGGING_ACTIVE:
        return log_path

    log_file = log_path.open("a", encoding="utf-8", buffering=1)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = TeeStream(original_stdout, log_file)
    sys.stderr = TeeStream(original_stderr, log_file)
    _LOGGING_ACTIVE = True

    def close_log_file() -> None:
        global _LOGGING_ACTIVE
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            log_file.close()
            _LOGGING_ACTIVE = False

    atexit.register(close_log_file)
    print(f"[log] data loader log file: {log_path}")
    return log_path


# 각 작업 처리 시간 표현
def run_timed_step(desc: str, fn, *args, **kwargs):
    with tqdm(total=1, desc=desc, unit="step") as progress:
        start = perf_counter()
        result = fn(*args, **kwargs)
        elapsed = perf_counter() - start
        progress.set_postfix_str(f"{elapsed:.1f}s")
        progress.update(1)
        return result


# 분할된 데이터셋에서 positive row 비율이 목표값 / 허용오차 범위인지 체크
def validate_split_positive_rate(
    split_summary: list[dict[str, Any]],
    *,
    target_rate: float,
    tolerance: float,
) -> None:
    errors = []
    for row in split_summary:
        rate = float(row["positive_row_rate"])
        if abs(rate - target_rate) > tolerance:
            errors.append(
                {
                    "split": row["split"],
                    "positive_row_rate": rate,
                    "target": target_rate,
                    "tolerance": tolerance,
                }
            )
    if errors:
        raise ValueError(f"Split positive row rate is outside tolerance: {errors}")


# row/positive 통계
def summarize_csv_files(csv_files: list[Path]) -> pd.DataFrame:
    rows = []
    for csv_path in tqdm(csv_files, desc="summarize split csv files", unit="file"):
        chunk = pd.read_csv(csv_path, usecols=[GROUP_COL, SOURCE_TARGET_COL], low_memory=False)
        target = pd.to_numeric(chunk[SOURCE_TARGET_COL], errors="coerce")
        if target.isna().any():
            raise ValueError(f"{csv_path} contains missing/non-numeric {SOURCE_TARGET_COL}")
        if not target.isin([0, 1]).all():
            bad_values = sorted(target.loc[~target.isin([0, 1])].unique().tolist())
            raise ValueError(f"{csv_path} contains invalid {SOURCE_TARGET_COL}: {bad_values}")
        rows.append(
            {
                "source_file": csv_path.name,
                "stay_count": int(chunk[GROUP_COL].nunique()),
                "row_count": int(len(chunk)),
                "positive_row_count": int(target.sum()),
            }
        )
    return pd.DataFrame(rows)


# split별 file/row/positive 통계를 metadata 형식으로 만든다.
def build_split_summary(allocation: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for split_name, group in allocation.groupby("split", sort=True):
        row_count = int(group["row_count"].sum())
        positive_row_count = int(group["positive_row_count"].sum())
        rows.append(
            {
                "split": split_name,
                "file_count": int(len(group)),
                "stay_count": int(group["stay_count"].sum()),
                "row_count": row_count,
                "positive_row_count": positive_row_count,
                "positive_row_rate": positive_row_count / row_count if row_count else 0.0,
            }
        )
    return rows


# 고정 seed & random search로 7:3과 positive row rate 균형이 좋은 validation file set 선택
def choose_validation_files(
    file_summary: pd.DataFrame,
    *,
    validation_size: float,
    seed: int,
    search_iterations: int,
    positive_row_rate_target: float,
) -> pd.DataFrame:
    if validation_size <= 0.0 or validation_size >= 1.0:
        raise ValueError("validation_size must be between 0 and 1.")
    if search_iterations <= 0:
        raise ValueError("split_search_iterations must be positive.")

    file_count = len(file_summary)
    validation_file_count = int(round(file_count * validation_size))
    if validation_file_count <= 0 or validation_file_count >= file_count:
        raise ValueError("validation_size creates an invalid validation file count.")

    # 데이터셋 분할시 계산되는 변수들
    total_rows = float(file_summary["row_count"].sum()) # 총 row 수
    total_positive = float(file_summary["positive_row_count"].sum()) # 총 positive row 수
    target_validation_rows = total_rows * validation_size # Validation row 수 목표값
    target_validation_positive = total_positive * validation_size # Validation positive row 수 목표값
    row_counts = file_summary["row_count"].to_numpy(dtype=np.float64) # 각 file별 row 수
    pos_counts = file_summary["positive_row_count"].to_numpy(dtype=np.float64) # 각 file별 positive row 수
    indices = np.arange(file_count) # csv 파일 번호 배열
    rng = np.random.default_rng(seed) # 고정된 랜덤 시드

    best_selected: np.ndarray | None = None
    best_score = float("inf")
    for _ in tqdm(range(search_iterations), desc="search train/validation split", unit="trial"):
        selected = rng.choice(indices, size=validation_file_count, replace=False)
        selected_mask = np.zeros(file_count, dtype=bool)
        selected_mask[selected] = True
        validation_rows = float(row_counts[selected_mask].sum())
        validation_pos = float(pos_counts[selected_mask].sum())
        train_rows = float(row_counts[~selected_mask].sum())
        train_pos = float(pos_counts[~selected_mask].sum())
        validation_rate = validation_pos / validation_rows if validation_rows else 0.0
        train_rate = train_pos / train_rows if train_rows else 0.0
        score = (
            abs(validation_rows - target_validation_rows) / max(target_validation_rows, 1.0)
            + 3.0
            * abs(validation_pos - target_validation_positive)
            / max(target_validation_positive, 1.0)
            + 20.0 * abs(validation_rate - positive_row_rate_target)
            + 20.0 * abs(train_rate - positive_row_rate_target)
            + 20.0 * abs(validation_rate - train_rate)
        )
        if score < best_score:
            best_score = float(score)
            best_selected = np.sort(selected)

    if best_selected is None:
        raise RuntimeError("Failed to choose validation files.")

    allocation = file_summary.sort_values("source_file", kind="mergesort").reset_index(drop=True)
    allocation["split"] = "train"
    allocation.loc[best_selected, "split"] = "validation"
    return allocation.sort_values(["split", "source_file"], kind="mergesort")


# split manifest에 맞춰 part CSV를 train/validation 디렉터리에 복사한다.
def materialize_split_files(
    allocation: pd.DataFrame,
    *,
    parts_dir: Path,
    train_dir: Path,
    validation_dir: Path,
    overwrite_split: bool,
) -> None:
    split_dirs = {"train": train_dir, "validation": validation_dir}
    train_dir.mkdir(parents=True, exist_ok=True)
    validation_dir.mkdir(parents=True, exist_ok=True)
    for row in tqdm(
        list(allocation.itertuples(index=False)),
        desc="materialize split csv files",
        unit="file",
    ):
        src = parts_dir / row.source_file
        dst = split_dirs[row.split] / row.source_file
        if not src.exists():
            raise FileNotFoundError(f"Missing source part file: {src}")
        if dst.exists():
            if not overwrite_split:
                continue
            dst.unlink()
        shutil.copy2(src, dst)


# 기존 train/validation 디렉터리가 있으면 검산 후 재사용하고, 없으면 새 split을 만든다.
def ensure_train_validation_split(args: argparse.Namespace) -> dict[str, Any]:
    train_files = sorted(args.train_dir.glob(args.csv_pattern))
    validation_files = sorted(args.validation_dir.glob(args.csv_pattern))
    if train_files and validation_files:
        train_summary = summarize_csv_files(train_files)
        validation_summary = summarize_csv_files(validation_files)
        allocation = pd.concat(
            [
                train_summary.assign(split="train"),
                validation_summary.assign(split="validation"),
            ],
            ignore_index=True,
        )
        split_summary = build_split_summary(allocation)
        validate_split_positive_rate(
            split_summary,
            target_rate=args.positive_row_rate_target,
            tolerance=args.positive_row_rate_tolerance,
        )
        metadata = {
            "split_source": "existing_dirs",
            "seed": args.split_seed,
            "validation_size": args.validation_size,
            "train_dir": str(args.train_dir),
            "validation_dir": str(args.validation_dir),
            "csv_pattern": args.csv_pattern,
            "positive_row_rate_target": args.positive_row_rate_target,
            "positive_row_rate_tolerance": args.positive_row_rate_tolerance,
            "split_summary": split_summary,
        }
        args.split_manifest.parent.mkdir(parents=True, exist_ok=True)
        allocation.to_csv(args.split_manifest, index=False)
        write_json(args.split_metadata, metadata)
        return metadata
    if train_files or validation_files:
        raise ValueError(
            "Only one split directory contains CSV files. "
            "Fix train/validation dirs or use a clean split location."
        )

    part_files = sorted(args.parts_dir.glob(args.csv_pattern))
    if not part_files:
        raise FileNotFoundError(f"No CSV files found: {args.parts_dir}/{args.csv_pattern}")
    file_summary = summarize_csv_files(part_files)
    allocation = choose_validation_files(
        file_summary,
        validation_size=args.validation_size,
        seed=args.split_seed,
        search_iterations=args.split_search_iterations,
        positive_row_rate_target=args.positive_row_rate_target,
    )
    split_summary = build_split_summary(allocation)
    validate_split_positive_rate(
        split_summary,
        target_rate=args.positive_row_rate_target,
        tolerance=args.positive_row_rate_tolerance,
    )
    materialize_split_files(
        allocation,
        parts_dir=args.parts_dir,
        train_dir=args.train_dir,
        validation_dir=args.validation_dir,
        overwrite_split=args.overwrite_split,
    )
    metadata = {
        "split_source": "created_from_parts",
        "parts_dir": str(args.parts_dir),
        "train_dir": str(args.train_dir),
        "validation_dir": str(args.validation_dir),
        "csv_pattern": args.csv_pattern,
        "seed": args.split_seed,
        "validation_size": args.validation_size,
        "positive_row_rate_target": args.positive_row_rate_target,
        "positive_row_rate_tolerance": args.positive_row_rate_tolerance,
        "search_iterations": args.split_search_iterations,
        "split_summary": split_summary,
    }
    args.split_manifest.parent.mkdir(parents=True, exist_ok=True)
    allocation.to_csv(args.split_manifest, index=False)
    write_json(args.split_metadata, metadata)
    return metadata


# train/validation split의 7:3 및 positive row rate 검산값을 출력한다.
def print_split_summary(split_metadata: dict[str, Any]) -> None:
    print(
        json.dumps(
            {
                "split_source": split_metadata["split_source"],
                "seed": split_metadata["seed"],
                "validation_size": split_metadata["validation_size"],
                "split_summary": split_metadata["split_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


# 생성 데이터셋이 메타데이터와 일치하는지 체크
def validate_metadata(metadata: dict[str, Any], feature_policy: FeaturePolicy) -> None:
    label_meta = metadata.get("label_transform_metadata") or {}
    feature_meta = metadata.get("feature_policy") or {}
    expected = {
        "source_target_col": SOURCE_TARGET_COL,
        "target_col": TARGET_COL,
        "lead_hours": LEAD_HOURS,
        "horizon_hours": HORIZON_HOURS,
        "effective_horizon_hours": EFFECTIVE_HORIZON_HOURS,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "effective_window": EFFECTIVE_WINDOW,
        "input_dataset_mode": "raw_current_row_non_excluded_columns_no_moments",
        "feature_policy_hash": feature_policy_hash(feature_policy),
    }
    actual = {key: label_meta.get(key) for key in expected if key != "feature_policy_hash"}
    actual["input_dataset_mode"] = metadata.get("input_dataset_mode")
    actual["feature_policy_hash"] = feature_meta.get("feature_policy_hash")
    if actual != expected:
        raise ValueError(f"Existing artifact label mismatch. expected={expected}, actual={actual}")


# part별 label 통계를 split 단위 metadata로 합산한다.
def aggregate_label_metadata(part_metadata: list[dict[str, Any]]) -> dict[str, Any]:
    summed_keys = (
        "kept_rows",
        "positive_rows_after_filter",
        "negative_rows_after_filter",
        "dropped_imminent_death_le_6h",
        "dropped_post_death_rows",
        "no_death_time_negative_rows",
        "death_time_after_horizon_negative_rows",
        "dropped_source_positive_without_ref_tte_rows",
        "source_positive_without_ref_tte_stay_count",
        "death_time_candidate_rows",
        "death_time_stay_count",
    )
    aggregate = {
        "source_target_col": SOURCE_TARGET_COL,
        "target_col": TARGET_COL,
        "lead_hours": LEAD_HOURS,
        "horizon_hours": HORIZON_HOURS,
        "effective_horizon_hours": EFFECTIVE_HORIZON_HOURS,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "input_window": INPUT_WINDOW,
        "effective_window": EFFECTIVE_WINDOW,
        "positive_rule": f"{LEAD_HOURS} < hours_to_death <= {EFFECTIVE_HORIZON_HOURS}",
        "exclude_rule": f"0 <= hours_to_death <= {LEAD_HOURS}",
        "post_death_rule": "hours_to_death <= 0",
        "label_formula": "y(t) = 1 if death_time_by_stay - t is in (6h, 30h]",
    }
    for key in summed_keys:
        aggregate[key] = int(sum(int(item.get(key, 0)) for item in part_metadata))
    return aggregate


# 입력 디렉터리에서 처리 대상 CSV part 파일 목록을 찾는다.
def list_csv_files(data_dir: Path, pattern: str, max_files: int | None) -> list[Path]:
    return pipeline_utils.list_csv_files(data_dir, pattern, max_files)


# feature policy와 라벨 계산용 필수 컬럼을 합쳐 최종 제외 컬럼을 만든다.
def excluded_columns(columns: list[str], feature_policy: FeaturePolicy) -> set[str]:
    excluded = set(feature_policy.except_cols)
    # Prefix 기반 자동 제거는 하지 않는다. EXCEPT_COLS가 1차 제외 정책의 단일 기준이다.
    excluded.add(GROUP_COL)
    excluded.add("window_start")
    excluded.add(TIME_COL)
    excluded.add(SOURCE_TARGET_COL)
    excluded.add(REF_TTE_DEATH_COL)
    return excluded


# 추출 컬럼 추정
def infer_feature_columns(
    first_csv: Path,
    feature_policy: FeaturePolicy,
) -> tuple[list[str], list[str], list[str]]:
    sample = pd.read_csv(first_csv, nrows=5000, low_memory=False)
    columns = sample.columns.tolist()
    required = {GROUP_COL, "window_start", TIME_COL, SOURCE_TARGET_COL, REF_TTE_DEATH_COL}
    missing = sorted(required - set(columns))
    if missing:
        raise ValueError(f"Missing required columns in {first_csv}: {missing}")

    excluded = excluded_columns(columns, feature_policy)
    feature_cols = []
    numeric_feature_cols = []
    for col in columns:
        if col in excluded:
            continue
        feature_cols.append(col)
        converted = pd.to_numeric(sample[col], errors="coerce")
        if converted.notna().sum() > 0:
            numeric_feature_cols.append(col)

    # 데이터셋 전처리 후 사용될 컬럼 명시
    usecols = [GROUP_COL, "window_start", TIME_COL, SOURCE_TARGET_COL, REF_TTE_DEATH_COL]
    usecols += feature_cols
    usecols = list(dict.fromkeys(usecols))
    return feature_cols, numeric_feature_cols, usecols


# stay_id가 part 경계에서 끊기지 않는지 사전 검증한다.
def validate_stay_ids_do_not_cross_files(csv_files: list[Path]) -> dict[str, Any]:
    owner_by_stay: dict[int, str] = {}
    duplicate_examples = []
    total_rows = 0
    for csv_path in tqdm(csv_files, desc="validate stay_id file ownership", unit="file"):
        ids = pd.read_csv(csv_path, usecols=[GROUP_COL], low_memory=False)[GROUP_COL]
        total_rows += int(len(ids))
        for stay_id in pd.unique(ids.dropna()):
            key = int(stay_id)
            previous = owner_by_stay.get(key)
            if previous is not None and previous != csv_path.name:
                duplicate_examples.append(
                    {"stay_id": key, "first_file": previous, "second_file": csv_path.name}
                )
                if len(duplicate_examples) >= 10:
                    break
            owner_by_stay[key] = csv_path.name
        if len(duplicate_examples) >= 10:
            break
    if duplicate_examples:
        raise ValueError(
            "A stay_id appears in multiple CSV files. Stay-level death_time inference "
            f"must not be done per part. examples={duplicate_examples}"
        )
    return {"total_rows": total_rows, "unique_stay_count": len(owner_by_stay)}


# stay_id 별 death_time 추정
# ref_tte_death != NaN & ref_tte_death >= 0 => death_time = window_end + ref_tte_death 
def estimate_death_time_by_stay(work: pd.DataFrame) -> pd.Series:
    candidate_mask = work[REF_TTE_DEATH_COL].notna() & (work[REF_TTE_DEATH_COL] >= 0.0)
    death_time_candidates = (
        work.loc[candidate_mask, TIME_COL]
        + pd.to_timedelta(work.loc[candidate_mask, REF_TTE_DEATH_COL], unit="h")
    )
    candidate_frame = pd.DataFrame(
        {
            GROUP_COL: work.loc[candidate_mask, GROUP_COL].to_numpy(),
            "_death_time_candidate": death_time_candidates.to_numpy(),
        }
    )
    if candidate_frame.empty:
        return pd.Series(dtype="datetime64[ns]")
    return candidate_frame.groupby(GROUP_COL, sort=False)["_death_time_candidate"].median()


# 라벨 생성 함수
# death_time 기준으로 6시간 이후 ~ 30시간 이하 구간에 있는 row를 positive로 정의한다.
def build_direct_gap6_h24_target(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    work = df[[GROUP_COL, TIME_COL, SOURCE_TARGET_COL, REF_TTE_DEATH_COL]].copy()
    work[TIME_COL] = pd.to_datetime(work[TIME_COL], errors="raise")
    work[SOURCE_TARGET_COL] = pd.to_numeric(work[SOURCE_TARGET_COL], errors="coerce")
    work[REF_TTE_DEATH_COL] = pd.to_numeric(work[REF_TTE_DEATH_COL], errors="coerce")
    work["_row_pos"] = np.arange(len(work), dtype=np.int64)
    death_time_by_stay = estimate_death_time_by_stay(work)
    work["_death_time"] = work[GROUP_COL].map(death_time_by_stay)
    work["_hours_to_death"] = (
        (work["_death_time"] - work[TIME_COL]).dt.total_seconds() / 3600.0
    )
    # SOURCE_TARGET_COL = 1 행인 경우
    stay_has_positive = work.groupby(GROUP_COL, sort=False)[SOURCE_TARGET_COL].transform(
        lambda values: bool((values == 1).any())
    )
    work["_stay_has_positive_source_target"] = stay_has_positive.astype(bool)

    hours_to_death = pd.to_numeric(work["_hours_to_death"], errors="coerce")
    has_death_time = hours_to_death.notna()
    
    # SOURCE_TARGET_COL 이 (t+6, t+30] 구간에 존재
    positive = (
        has_death_time
        & (hours_to_death > LEAD_HOURS)
        & (hours_to_death <= EFFECTIVE_HORIZON_HOURS)
    )

    # SOURCE_TARGET_COL 이 [t, t+6] 구간에 존재
    imminent_death = (
        has_death_time
        & (hours_to_death >= 0.0)
        & (hours_to_death <= LEAD_HOURS)
    )

    # SOURCE_TARGET_COL이 사망 이후 시점에 존재
    post_death = has_death_time & (hours_to_death <= 0.0)
    # t+30 이후 사망하는 경우
    death_after_horizon = has_death_time & (hours_to_death > EFFECTIVE_HORIZON_HOURS)
    # 사망 시각이 없는 경우
    no_death_time = ~has_death_time
    source_positive_without_ref_tte = no_death_time & work["_stay_has_positive_source_target"]
    no_death_time_negative = no_death_time & (~work["_stay_has_positive_source_target"])

    keep_mask = (
        (~imminent_death.to_numpy(dtype=bool))
        & (~post_death.to_numpy(dtype=bool))
        & (~source_positive_without_ref_tte.to_numpy(dtype=bool))
    )
    y = positive.astype(np.int8).to_numpy()
    stats = {
        "source_target_col": SOURCE_TARGET_COL,
        "target_col": TARGET_COL,
        "lead_hours": LEAD_HOURS,
        "horizon_hours": HORIZON_HOURS,
        "effective_horizon_hours": EFFECTIVE_HORIZON_HOURS,
        "label_mode": LABEL_MODE,
        "target_definition_version": TARGET_DEFINITION_VERSION,
        "input_window": INPUT_WINDOW,
        "effective_window": EFFECTIVE_WINDOW,
        "positive_rule": f"{LEAD_HOURS} < hours_to_death <= {EFFECTIVE_HORIZON_HOURS}",
        "exclude_rule": f"0 <= hours_to_death <= {LEAD_HOURS}",
        "post_death_rule": "hours_to_death <= 0",
        "label_formula": "y(t) = 1 if death_time_by_stay - t is in (6h, 30h]",
        "kept_rows": int(keep_mask.sum()),
        "positive_rows_after_filter": int((y[keep_mask] == 1).sum()),
        "negative_rows_after_filter": int((y[keep_mask] == 0).sum()),
        "dropped_imminent_death_le_6h": int(imminent_death.sum()),
        "dropped_post_death_rows": int(post_death.sum()),
        "no_death_time_negative_rows": int(no_death_time_negative.sum()),
        "death_time_after_horizon_negative_rows": int(death_after_horizon.sum()),
        "dropped_source_positive_without_ref_tte_rows": int(
            source_positive_without_ref_tte.sum()
        ),
        "source_positive_without_ref_tte_stay_count": int(
            work.loc[source_positive_without_ref_tte, GROUP_COL].nunique()
        ),
        "death_time_candidate_rows": int(
            (work[REF_TTE_DEATH_COL].notna() & (work[REF_TTE_DEATH_COL] >= 0.0)).sum()
        ),
        "death_time_stay_count": int(len(death_time_by_stay)),
    }
    return y, keep_mask, stats


def merge_raw_npy_parts(
    part_metadata: list[dict[str, Any]],
    output_dir: Path,
    feature_count: int,
    *,
    delete_parts: bool,
) -> dict[str, Any]:
    total_rows = int(sum(int(item["rows"]) for item in part_metadata))
    final_x_path = output_dir / "X.npy"
    final_y_path = output_dir / "y.npy"
    final_groups_path = output_dir / "groups.npy"
    final_window_start_path = output_dir / "window_start.npy"
    final_window_end_path = output_dir / "window_end.npy"

    X_final = np.lib.format.open_memmap(
        final_x_path,
        mode="w+",
        dtype=np.float32,
        shape=(total_rows, feature_count),
    )
    y_final = np.lib.format.open_memmap(final_y_path, mode="w+", dtype=np.int8, shape=(total_rows,))
    groups_final = np.lib.format.open_memmap(
        final_groups_path,
        mode="w+",
        dtype=np.int64,
        shape=(total_rows,),
    )
    window_start_final = np.lib.format.open_memmap(
        final_window_start_path,
        mode="w+",
        dtype="datetime64[ns]",
        shape=(total_rows,),
    )
    window_end_final = np.lib.format.open_memmap(
        final_window_end_path,
        mode="w+",
        dtype="datetime64[ns]",
        shape=(total_rows,),
    )

    cursor = 0
    for item in tqdm(part_metadata, desc="merge raw numpy parts", unit="part"):
        X_part = np.load(item["x_path"], mmap_mode="r")
        y_part = np.load(item["y_path"], mmap_mode="r")
        groups_part = np.load(item["groups_path"], mmap_mode="r")
        window_start_part = np.load(item["window_start_path"], mmap_mode="r")
        window_end_part = np.load(item["window_end_path"], mmap_mode="r")
        next_cursor = cursor + len(y_part)
        X_final[cursor:next_cursor] = X_part
        y_final[cursor:next_cursor] = y_part
        groups_final[cursor:next_cursor] = groups_part
        window_start_final[cursor:next_cursor] = window_start_part
        window_end_final[cursor:next_cursor] = window_end_part
        cursor = next_cursor

    X_final.flush()
    y_final.flush()
    groups_final.flush()
    window_start_final.flush()
    window_end_final.flush()
    if delete_parts:
        for item in part_metadata:
            for key in ("x_path", "y_path", "groups_path", "window_start_path", "window_end_path"):
                Path(str(item[key])).unlink(missing_ok=True)
    return {
        "X": str(final_x_path),
        "y": str(final_y_path),
        "groups": str(final_groups_path),
        "window_start": str(final_window_start_path),
        "window_end": str(final_window_end_path),
        "rows": total_rows,
        "features": feature_count,
    }


class RawNumpyDatasetBuilder:
    def __init__(
        self,
        *,
        output_dir: Path,
        feature_cols: list[str],
        numeric_feature_cols: list[str],
        usecols: list[str],
        delete_parts_after_merge: bool,
    ) -> None:
        self.output_dir = output_dir
        self.feature_cols = feature_cols
        self.numeric_feature_cols = numeric_feature_cols
        self.usecols = usecols
        self.delete_parts_after_merge = delete_parts_after_merge
        self.part_metadata: list[dict[str, Any]] = []

    def process_csv_files(self, csv_files: list[Path]) -> None:
        for part_idx, csv_path in enumerate(csv_files, start=1):
            self.part_metadata.append(self.process_one_file(csv_path, part_idx))

    def process_one_file(self, csv_path: Path, part_idx: int) -> dict[str, Any]:
        print(f"[{part_idx:03d}] load {csv_path}")
        df = pd.read_csv(csv_path, usecols=self.usecols, low_memory=False)
        df["window_start"] = pd.to_datetime(df["window_start"], errors="raise")
        df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="raise")
        df = df.sort_values([GROUP_COL, TIME_COL], kind="mergesort").reset_index(drop=True)

        y_full, keep_mask, label_stats = build_direct_gap6_h24_target(df)
        feature_frame = df.loc[keep_mask, self.feature_cols].reset_index(drop=True)
        X = (
            df[self.numeric_feature_cols]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=np.float32)
        )
        groups = pd.to_numeric(df[GROUP_COL], errors="raise").astype(np.int64).to_numpy()
        window_start = df["window_start"].to_numpy(dtype="datetime64[ns]")
        window_end = df[TIME_COL].to_numpy(dtype="datetime64[ns]")

        X = X[keep_mask]
        y = y_full[keep_mask]
        groups = groups[keep_mask]
        window_start = window_start[keep_mask]
        window_end = window_end[keep_mask]

        part_dir = self.output_dir / "parts"
        part_dir.mkdir(parents=True, exist_ok=True)
        x_path = part_dir / f"X_part_{part_idx:03d}.npy"
        y_path = part_dir / f"y_part_{part_idx:03d}.npy"
        groups_path = part_dir / f"groups_part_{part_idx:03d}.npy"
        window_start_path = part_dir / f"window_start_part_{part_idx:03d}.npy"
        window_end_path = part_dir / f"window_end_part_{part_idx:03d}.npy"
        feature_frame_path = part_dir / f"features_part_{part_idx:03d}.parquet"
        np.save(x_path, X)
        np.save(y_path, y)
        np.save(groups_path, groups)
        np.save(window_start_path, window_start)
        np.save(window_end_path, window_end)
        feature_frame.to_parquet(feature_frame_path, index=False)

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
            "window_start_path": str(window_start_path),
            "window_end_path": str(window_end_path),
            "feature_frame_path": str(feature_frame_path),
        }

    def merge_parts(self) -> dict[str, Any]:
        return merge_raw_npy_parts(
            self.part_metadata,
            self.output_dir,
            len(self.numeric_feature_cols),
            delete_parts=self.delete_parts_after_merge,
        )

    def metadata(self, merged: dict[str, Any]) -> dict[str, Any]:
        positive_rows = int(sum(int(item["positive_rows"]) for item in self.part_metadata))
        excluded_rows = int(sum(int(item["excluded_rows"]) for item in self.part_metadata))
        return {
            "target_col": TARGET_COL,
            "group_col": GROUP_COL,
            "time_col": TIME_COL,
            "input_dataset_mode": "raw_current_row_non_excluded_columns_no_moments",
            "window_size": WINDOW_SIZE,
            "feature_names": self.feature_cols,
            "feature_columns": self.feature_cols,
            "numeric_feature_names": self.numeric_feature_cols,
            "numeric_feature_columns": self.numeric_feature_cols,
            "raw_feature_format": "parquet_parts",
            "raw_feature_part_paths": [
                item["feature_frame_path"] for item in self.part_metadata
            ],
            "part_metadata": self.part_metadata,
            "merged": merged,
            "positive_rows": positive_rows,
            "negative_rows": int(merged["rows"] - positive_rows),
            "excluded_rows": excluded_rows,
        }


# 한 split(train/validation)의 CSV를 NumPy X/y/groups artifact로 생성하거나 재사용한다.
def build_or_load_split(
    *,
    split_name: str,
    data_dir: Path,
    output_dir: Path,
    split_dataset_metadata: dict[str, Any],
    feature_policy: FeaturePolicy,
    csv_pattern: str,
    max_files: int | None,
    window_size: int,
    delete_parts: bool,
    reuse_numpy: bool,
    overwrite: bool,
) -> dict[str, Any]:
    split_output_dir = output_dir / ARTIFACT_DIR_NAME / split_name
    metadata_path = split_output_dir / f"{split_name}_icu_data_loader_metadata.json"
    if metadata_path.exists():
        metadata = load_json(metadata_path)
        if reuse_numpy:
            validate_metadata(metadata, feature_policy)
            return metadata
        if not overwrite:
            validate_metadata(metadata, feature_policy)
            raise FileExistsError(
                f"Existing metadata found: {metadata_path}. Use --reuse-numpy or --overwrite."
            )

    csv_files = run_timed_step(
        f"{split_name}: list csv files",
        list_csv_files,
        data_dir,
        csv_pattern,
        max_files,
    )
    stay_file_stats = run_timed_step(
        f"{split_name}: validate stay_id ownership",
        validate_stay_ids_do_not_cross_files,
        csv_files,
    )
    feature_cols, numeric_feature_cols, usecols = run_timed_step(
        f"{split_name}: infer feature columns",
        infer_feature_columns,
        csv_files[0],
        feature_policy,
    )
    split_output_dir.mkdir(parents=True, exist_ok=True)

    # 데이터 로더는 모먼트 feature를 만들지 않고 원본 현재 row feature를 그대로 저장한다.
    builder = RawNumpyDatasetBuilder(
        output_dir=split_output_dir,
        feature_cols=feature_cols,
        numeric_feature_cols=numeric_feature_cols,
        usecols=usecols,
        delete_parts_after_merge=delete_parts,
    )
    run_timed_step(
        f"{split_name}: build numpy parts",
        builder.process_csv_files,
        csv_files,
    )
    merged = run_timed_step(f"{split_name}: merge numpy parts", builder.merge_parts)
    builder_metadata = builder.metadata(merged)
    builder_metadata["label_transform_metadata"] = aggregate_label_metadata(
        builder_metadata["part_metadata"]
    )
    metadata = {
        "loader_name": "icu_data_loader",
        "split": split_name,
        "data_dir": str(data_dir),
        "csv_pattern": csv_pattern,
        "file_count": len(csv_files),
        "csv_files": [str(path) for path in csv_files],
        "feature_policy": {
            "feature_policy_hash": feature_policy_hash(feature_policy),
            "except_cols": feature_policy.except_cols,
            "static_cols": feature_policy.static_cols,
        },
        "split_dataset_metadata": split_dataset_metadata,
        "stay_file_validation": stay_file_stats,
        **builder_metadata,
    }
    run_timed_step(f"{split_name}: write metadata", write_json, metadata_path, metadata)
    return metadata


# 실행 결과의 핵심 row/positive/feature 검산값을 표준 출력에 남긴다.
def print_summary(metadata: dict[str, Any]) -> None:
    label_meta = metadata.get("label_transform_metadata") or {}
    print(
        json.dumps(
            {
                "split": metadata["split"],
                "rows": metadata["merged"]["rows"],
                "positive_rows": metadata["positive_rows"],
                "negative_rows": metadata["negative_rows"],
                "feature_count": len(metadata.get("feature_names", [])),
                "numeric_feature_count": metadata["merged"]["features"],
                "label_mode": label_meta.get("label_mode"),
                "target_col": label_meta.get("target_col"),
                "effective_window": label_meta.get("effective_window"),
                "dropped_imminent_death_le_6h": label_meta.get("dropped_imminent_death_le_6h"),
                "dropped_post_death_rows": label_meta.get("dropped_post_death_rows"),
                "death_time_candidate_rows": label_meta.get("death_time_candidate_rows"),
                "death_time_stay_count": label_meta.get("death_time_stay_count"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


# feature policy를 주입받아 split 생성/재사용과 NumPy artifact 생성을 수행한다.
def build_dataset(args: argparse.Namespace, feature_policy: FeaturePolicy) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_loader_logging(args.output_dir)
    split_dataset_metadata = run_timed_step(
        "ensure train/validation split",
        ensure_train_validation_split,
        args,
    )
    print_split_summary(split_dataset_metadata)
    split_specs = []
    if args.split in ("both", "train"):
        split_specs.append(("train", args.train_dir))
    if args.split in ("both", "validation"):
        split_specs.append(("validation", args.validation_dir))

    for split_name, data_dir in tqdm(split_specs, desc="build requested splits", unit="split"):
        metadata = run_timed_step(
            f"{split_name}: build/load split artifact",
            build_or_load_split,
            split_name=split_name,
            data_dir=data_dir,
            output_dir=args.output_dir,
            split_dataset_metadata=split_dataset_metadata,
            feature_policy=feature_policy,
            csv_pattern=args.csv_pattern,
            max_files=args.max_files,
            window_size=args.window_size,
            delete_parts=args.delete_parts,
            reuse_numpy=args.reuse_numpy,
            overwrite=args.overwrite,
        )
        print_summary(metadata)


# ---------------------------------------------------------------------------
# Case11-specific loader API
# ---------------------------------------------------------------------------

CASE11_CASE_NAME = "case11"
CASE11_ARTIFACT_DIR_NAME = "numpy_dataset"

CASE11_GROUP_COL = "stay_id"
CASE11_WINDOW_START_COL = "window_start"
CASE11_TIME_COL = "window_end"
CASE11_SOURCE_TARGET_COL = "tgt_unexp_death"
CASE11_TARGET_COL = "tgt_unexp_death_tplus6"

CASE11_LABEL_MODE = "tgt_unexp_death_tplus6_anchor"
CASE11_TARGET_DEFINITION_VERSION = 1
CASE11_INPUT_WINDOW = "[t-23h,t]"
CASE11_EFFECTIVE_WINDOW = "target row at t+6h"
CASE11_ANCHOR_FORWARD_STEPS = 6
CASE11_ANCHOR_SHIFT_HOURS = 6.0
CASE11_WINDOW_SIZE = 24
CASE11_MOMENT_MIN_PERIODS = 4
CASE11_MOMENT_FEATURES = ("mean", "var", "skew", "kurt", "latest", "delta")

CASE11_STATIC_CURRENT_COLS = [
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

CASE11_CATEGORICAL_ONEHOT_COLS = [
    "first_careunit",
    "cur_service",
]

CASE11_DYNAMIC_ROLLING_COLS = [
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

CASE11_EXCEPT_COLS: list[str] = []

CASE11_CATEGORY_LEVELS = {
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
        "case_name": CASE11_CASE_NAME,
        "output_dir": str(output_dir),
        "target_col": CASE11_TARGET_COL,
        "source_target_col": CASE11_SOURCE_TARGET_COL,
        "label_mode": CASE11_LABEL_MODE,
        "target_definition_version": CASE11_TARGET_DEFINITION_VERSION,
        "input_window": CASE11_INPUT_WINDOW,
        "effective_window": CASE11_EFFECTIVE_WINDOW,
        "window_size": CASE11_WINDOW_SIZE,
        "moment_min_periods": CASE11_MOMENT_MIN_PERIODS,
        "moment_features": list(CASE11_MOMENT_FEATURES),
        "anchor_forward_steps": CASE11_ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": CASE11_ANCHOR_SHIFT_HOURS,
        "static_current_cols": CASE11_STATIC_CURRENT_COLS,
        "dynamic_rolling_cols": CASE11_DYNAMIC_ROLLING_COLS,
        "categorical_onehot_cols": CASE11_CATEGORICAL_ONEHOT_COLS,
        "except_cols": CASE11_EXCEPT_COLS,
        "category_levels": CASE11_CATEGORY_LEVELS,
    }


def case11_feature_policy_hash(output_dir: Path) -> str:
    encoded = json.dumps(
        case11_definition(output_dir),
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def case11_metadata_path(output_dir: Path, split_name: str) -> Path:
    return (
        output_dir
        / CASE11_ARTIFACT_DIR_NAME
        / split_name
        / f"{split_name}_case11_metadata.json"
    )


def case11_required_columns() -> list[str]:
    cols = [
        CASE11_GROUP_COL,
        CASE11_WINDOW_START_COL,
        CASE11_TIME_COL,
        CASE11_SOURCE_TARGET_COL,
        *CASE11_STATIC_CURRENT_COLS,
        *CASE11_CATEGORICAL_ONEHOT_COLS,
        *CASE11_DYNAMIC_ROLLING_COLS,
    ]
    return list(dict.fromkeys(cols))


def case11_model_input_columns() -> set[str]:
    return (
        set(CASE11_STATIC_CURRENT_COLS)
        | set(CASE11_CATEGORICAL_ONEHOT_COLS)
        | set(CASE11_DYNAMIC_ROLLING_COLS)
    )


def case11_protected_non_feature_columns() -> set[str]:
    return {
        CASE11_GROUP_COL,
        CASE11_WINDOW_START_COL,
        CASE11_TIME_COL,
        CASE11_SOURCE_TARGET_COL,
    }


def case11_infer_except_cols(columns: list[str]) -> list[str]:
    allowed = case11_model_input_columns() | case11_protected_non_feature_columns()
    return sorted(col for col in columns if col not in allowed)


def case11_validate_required_columns(csv_path: Path) -> list[str]:
    columns = pd.read_csv(csv_path, nrows=0).columns.tolist()
    missing = sorted(set(case11_required_columns()) - set(columns))
    if missing:
        raise ValueError(f"Missing required Case11 columns in {csv_path}: {missing}")
    return columns


def case11_dynamic_feature_names() -> list[str]:
    return [
        f"{col}_{moment}_24h"
        for col in CASE11_DYNAMIC_ROLLING_COLS
        for moment in CASE11_MOMENT_FEATURES
    ]


def case11_static_feature_names() -> list[str]:
    return [f"{col}_current" for col in CASE11_STATIC_CURRENT_COLS]


def case11_categorical_feature_names() -> list[str]:
    names = []
    for col in CASE11_CATEGORICAL_ONEHOT_COLS:
        for level in CASE11_CATEGORY_LEVELS[col]:
            names.append(f"{col}__{level}")
    return names


def case11_feature_names() -> list[str]:
    return (
        case11_dynamic_feature_names()
        + case11_static_feature_names()
        + case11_categorical_feature_names()
    )


# Case11 라벨은 같은 stay에서 정확히 t+6h anchor row의 source target을 사용한다.
def build_case11_tplus6_target(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    source_target = pd.to_numeric(df[CASE11_SOURCE_TARGET_COL], errors="coerce")
    groups = pd.to_numeric(df[CASE11_GROUP_COL], errors="raise")
    times = pd.to_datetime(df[CASE11_TIME_COL], errors="raise")

    y = np.zeros(len(df), dtype=np.int8)
    keep_mask = np.zeros(len(df), dtype=bool)
    dropped_rows_without_anchor = 0
    dropped_rows_time_mismatch = 0
    dropped_rows_missing_anchor_target = 0
    anchor_row_count = 0
    positive_rows = 0

    row_positions = pd.Series(np.arange(len(df), dtype=np.int64), index=df.index)
    for _, group_index in row_positions.groupby(groups, sort=False):
        positions = group_index.to_numpy(dtype=np.int64)
        if len(positions) <= CASE11_ANCHOR_FORWARD_STEPS:
            dropped_rows_without_anchor += len(positions)
            continue

        current_positions = positions[:-CASE11_ANCHOR_FORWARD_STEPS]
        anchor_positions = positions[CASE11_ANCHOR_FORWARD_STEPS:]
        hour_deltas = (
            times.iloc[anchor_positions].to_numpy()
            - times.iloc[current_positions].to_numpy()
        ) / np.timedelta64(1, "h")
        exact_anchor_mask = np.isclose(
            hour_deltas.astype(float),
            CASE11_ANCHOR_SHIFT_HOURS,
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
            raise ValueError(
                f"{CASE11_SOURCE_TARGET_COL} must be binary; found {invalid_values[:10]}"
            )

        y_values = valid_anchor_targets.astype(np.int8)
        keep_mask[valid_current_positions] = True
        y[valid_current_positions] = y_values

        anchor_row_count += int(len(valid_current_positions))
        positive_rows += int(y_values.sum())
        dropped_rows_time_mismatch += int((~exact_anchor_mask).sum())
        dropped_rows_missing_anchor_target += int((~valid_target_mask).sum())
        dropped_rows_without_anchor += CASE11_ANCHOR_FORWARD_STEPS

    stats = {
        "source_target_col": CASE11_SOURCE_TARGET_COL,
        "target_col": CASE11_TARGET_COL,
        "label_mode": CASE11_LABEL_MODE,
        "target_definition_version": CASE11_TARGET_DEFINITION_VERSION,
        "input_window": CASE11_INPUT_WINDOW,
        "effective_window": CASE11_EFFECTIVE_WINDOW,
        "anchor_forward_steps": CASE11_ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": CASE11_ANCHOR_SHIFT_HOURS,
        "input_output_alignment": (
            f"X(t) rolling/current features ending at t -> y = "
            f"{CASE11_SOURCE_TARGET_COL}(t+{CASE11_ANCHOR_SHIFT_HOURS:g}h)"
        ),
        "label_formula": "y(t) = source target row at same stay and window_end = t + 6h",
        "kept_rows": int(keep_mask.sum()),
        "dropped_rows_without_anchor": int(dropped_rows_without_anchor),
        "dropped_rows_time_mismatch": int(dropped_rows_time_mismatch),
        "dropped_rows_missing_anchor_target": int(dropped_rows_missing_anchor_target),
        "anchor_row_count": int(anchor_row_count),
        "positive_rows_after_filter": int(positive_rows),
    }
    return y, keep_mask, stats


def build_case11_rolling_moment_features(values: pd.DataFrame) -> np.ndarray:
    numeric = values.apply(pd.to_numeric, errors="coerce").astype(np.float32)
    rolling_any = numeric.rolling(window=CASE11_WINDOW_SIZE, min_periods=1)
    arrays: dict[str, np.ndarray] = {}
    arrays["mean"] = rolling_any.mean().to_numpy(dtype=np.float32)
    arrays["var"] = rolling_any.var(ddof=0).to_numpy(dtype=np.float32)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        rolling_moment = numeric.rolling(
            window=CASE11_WINDOW_SIZE,
            min_periods=CASE11_MOMENT_MIN_PERIODS,
        )
        arrays["skew"] = rolling_moment.skew().to_numpy(dtype=np.float32)
        arrays["kurt"] = rolling_moment.kurt().to_numpy(dtype=np.float32)

    latest = numeric.to_numpy(dtype=np.float32)
    arrays["latest"] = latest
    earliest_positions = np.maximum(np.arange(len(numeric)) - CASE11_WINDOW_SIZE + 1, 0)
    arrays["delta"] = latest - latest[earliest_positions]

    stacked = np.empty(
        (len(numeric), numeric.shape[1] * len(CASE11_MOMENT_FEATURES)),
        dtype=np.float32,
    )
    for moment_idx, moment in enumerate(CASE11_MOMENT_FEATURES):
        stacked[:, moment_idx :: len(CASE11_MOMENT_FEATURES)] = arrays[moment]
    return stacked


def build_case11_dynamic_matrix(df: pd.DataFrame) -> np.ndarray:
    feature_count = len(CASE11_DYNAMIC_ROLLING_COLS) * len(CASE11_MOMENT_FEATURES)
    x_dynamic = np.empty((len(df), feature_count), dtype=np.float32)
    for _, group in df.groupby(CASE11_GROUP_COL, sort=False):
        group_features = build_case11_rolling_moment_features(
            group[CASE11_DYNAMIC_ROLLING_COLS]
        )
        x_dynamic[group.index.to_numpy(dtype=np.int64)] = group_features
    return x_dynamic


def build_case11_static_matrix(df: pd.DataFrame) -> np.ndarray:
    return (
        df[CASE11_STATIC_CURRENT_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
    )


def build_case11_categorical_matrix(df: pd.DataFrame) -> np.ndarray:
    total_features = sum(
        len(CASE11_CATEGORY_LEVELS[col]) for col in CASE11_CATEGORICAL_ONEHOT_COLS
    )
    x_cat = np.zeros((len(df), total_features), dtype=np.float32)
    offset = 0
    for col in CASE11_CATEGORICAL_ONEHOT_COLS:
        levels = CASE11_CATEGORY_LEVELS[col]
        values = df[col].astype("object").astype(str)
        for idx, level in enumerate(levels):
            x_cat[:, offset + idx] = (values == level).to_numpy(dtype=np.float32)
        offset += len(levels)
    return x_cat


def case11_aggregate_label_metadata(part_metadata: list[dict[str, Any]]) -> dict[str, Any]:
    summed_keys = (
        "kept_rows",
        "dropped_rows_without_anchor",
        "dropped_rows_time_mismatch",
        "dropped_rows_missing_anchor_target",
        "anchor_row_count",
        "positive_rows_after_filter",
    )
    aggregate = {
        "source_target_col": CASE11_SOURCE_TARGET_COL,
        "target_col": CASE11_TARGET_COL,
        "label_mode": CASE11_LABEL_MODE,
        "target_definition_version": CASE11_TARGET_DEFINITION_VERSION,
        "input_window": CASE11_INPUT_WINDOW,
        "effective_window": CASE11_EFFECTIVE_WINDOW,
        "anchor_forward_steps": CASE11_ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": CASE11_ANCHOR_SHIFT_HOURS,
        "input_output_alignment": (
            f"X(t) rolling/current features ending at t -> y = "
            f"{CASE11_SOURCE_TARGET_COL}(t+{CASE11_ANCHOR_SHIFT_HOURS:g}h)"
        ),
        "label_formula": "y(t) = source target row at same stay and window_end = t + 6h",
    }
    for key in summed_keys:
        aggregate[key] = int(sum(int(item.get(key, 0)) for item in part_metadata))
    return aggregate


class Case11NumpyDatasetBuilder:
    def __init__(
        self,
        *,
        output_dir: Path,
        delete_parts_after_merge: bool,
        except_cols: list[str],
    ) -> None:
        self.output_dir = output_dir
        self.delete_parts_after_merge = delete_parts_after_merge
        self.except_cols = except_cols
        self.feature_names = case11_feature_names()
        self.part_metadata: list[dict[str, Any]] = []

    def process_csv_files(self, csv_files: list[Path]) -> None:
        for part_idx, csv_path in enumerate(csv_files, start=1):
            self.part_metadata.append(self.process_one_file(csv_path, part_idx))

    def process_one_file(self, csv_path: Path, part_idx: int) -> dict[str, Any]:
        print(f"[{part_idx:03d}] load {csv_path}")
        columns = case11_validate_required_columns(csv_path)
        file_except_cols = case11_infer_except_cols(columns)
        if file_except_cols != self.except_cols:
            raise ValueError(
                f"Case11 EXCEPT_COLS mismatch in {csv_path}. "
                f"expected={self.except_cols}, actual={file_except_cols}"
            )

        df = pd.read_csv(csv_path, usecols=case11_required_columns(), low_memory=False)
        df[CASE11_WINDOW_START_COL] = pd.to_datetime(
            df[CASE11_WINDOW_START_COL],
            errors="raise",
        )
        df[CASE11_TIME_COL] = pd.to_datetime(df[CASE11_TIME_COL], errors="raise")
        df = df.sort_values(
            [CASE11_GROUP_COL, CASE11_TIME_COL],
            kind="mergesort",
        ).reset_index(drop=True)

        y_full, keep_mask, label_stats = build_case11_tplus6_target(df)
        x_dynamic = build_case11_dynamic_matrix(df)
        x_static = build_case11_static_matrix(df)
        x_categorical = build_case11_categorical_matrix(df)
        x = np.hstack([x_dynamic, x_static, x_categorical]).astype(
            np.float32,
            copy=False,
        )

        groups = (
            pd.to_numeric(df[CASE11_GROUP_COL], errors="raise")
            .astype(np.int64)
            .to_numpy()
        )
        window_start = df[CASE11_WINDOW_START_COL].to_numpy(dtype="datetime64[ns]")
        window_end = df[CASE11_TIME_COL].to_numpy(dtype="datetime64[ns]")

        x = x[keep_mask]
        y = y_full[keep_mask]
        groups = groups[keep_mask]
        window_start = window_start[keep_mask]
        window_end = window_end[keep_mask]

        part_dir = self.output_dir / "parts"
        part_dir.mkdir(parents=True, exist_ok=True)
        x_path = part_dir / f"X_part_{part_idx:03d}.npy"
        y_path = part_dir / f"y_part_{part_idx:03d}.npy"
        groups_path = part_dir / f"groups_part_{part_idx:03d}.npy"
        window_start_path = part_dir / f"window_start_part_{part_idx:03d}.npy"
        window_end_path = part_dir / f"window_end_part_{part_idx:03d}.npy"

        np.save(x_path, x)
        np.save(y_path, y)
        np.save(groups_path, groups)
        np.save(window_start_path, window_start)
        np.save(window_end_path, window_end)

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
            "window_start_path": str(window_start_path),
            "window_end_path": str(window_end_path),
        }

    def merge_parts(self) -> dict[str, Any]:
        return merge_raw_npy_parts(
            self.part_metadata,
            self.output_dir,
            len(self.feature_names),
            delete_parts=self.delete_parts_after_merge,
        )

    def metadata(self, merged: dict[str, Any] | None, output_dir: Path) -> dict[str, Any]:
        total_rows = int(sum(int(item["rows"]) for item in self.part_metadata))
        feature_count = len(self.feature_names)
        positive_rows = int(sum(int(item["positive_rows"]) for item in self.part_metadata))
        excluded_rows = int(sum(int(item["excluded_rows"]) for item in self.part_metadata))
        return {
            "loader_name": "icu_data_loader.case11",
            "case": CASE11_CASE_NAME,
            "case11_definition": case11_definition(output_dir),
            "feature_policy_hash": case11_feature_policy_hash(output_dir),
            "target_col": CASE11_TARGET_COL,
            "source_target_col": CASE11_SOURCE_TARGET_COL,
            "group_col": CASE11_GROUP_COL,
            "time_col": CASE11_TIME_COL,
            "input_dataset_mode": "case11_allowlist_rolling24h_current_onehot",
            "artifact_format": "part_numpy" if merged is None else "part_numpy_with_merged_numpy",
            "feature_names": self.feature_names,
            "dynamic_rolling_feature_names": case11_dynamic_feature_names(),
            "static_current_feature_names": case11_static_feature_names(),
            "categorical_onehot_feature_names": case11_categorical_feature_names(),
            "static_current_cols": CASE11_STATIC_CURRENT_COLS,
            "dynamic_rolling_cols": CASE11_DYNAMIC_ROLLING_COLS,
            "categorical_onehot_cols": CASE11_CATEGORICAL_ONEHOT_COLS,
            "except_cols": self.except_cols,
            "category_levels": CASE11_CATEGORY_LEVELS,
            "part_metadata": self.part_metadata,
            "label_transform_metadata": case11_aggregate_label_metadata(self.part_metadata),
            "merged": merged,
            "rows": total_rows,
            "features": feature_count,
            "positive_rows": positive_rows,
            "negative_rows": int(total_rows - positive_rows),
            "excluded_rows": excluded_rows,
        }


def validate_case11_metadata(metadata: dict[str, Any], output_dir: Path) -> None:
    expected_definition = case11_definition(output_dir)
    actual_definition = metadata.get("case11_definition")
    expected_hash = case11_feature_policy_hash(output_dir)
    actual_hash = metadata.get("feature_policy_hash")
    if actual_definition != expected_definition or actual_hash != expected_hash:
        raise ValueError(
            "Existing Case11 artifact definition mismatch. "
            f"expected_definition={expected_definition}, actual_definition={actual_definition}, "
            f"expected_hash={expected_hash}, actual_hash={actual_hash}"
        )


# Case11 split artifact를 생성하거나 기존 artifact의 라벨/피처 정의를 검증해 재사용한다.
def build_or_load_case11_split(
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
    if delete_parts and not merge_parts:
        raise ValueError("--delete-parts requires --merge-parts.")

    split_output_dir = output_dir / CASE11_ARTIFACT_DIR_NAME / split_name
    metadata_path = case11_metadata_path(output_dir, split_name)

    if metadata_path.exists():
        metadata = load_json(metadata_path)
        if reuse_numpy:
            validate_case11_metadata(metadata, output_dir)
            return metadata
        if not overwrite:
            validate_case11_metadata(metadata, output_dir)
            raise FileExistsError(
                f"Existing metadata found: {metadata_path}. Use --reuse-numpy or --overwrite."
            )
        if split_output_dir.exists():
            shutil.rmtree(split_output_dir)

    csv_files = run_timed_step(
        f"{split_name}: list csv files",
        list_csv_files,
        data_dir,
        csv_pattern,
        max_files,
    )
    first_columns = case11_validate_required_columns(csv_files[0])
    except_cols = case11_infer_except_cols(first_columns)
    stay_file_stats = run_timed_step(
        f"{split_name}: validate stay_id ownership",
        validate_stay_ids_do_not_cross_files,
        csv_files,
    )

    split_output_dir.mkdir(parents=True, exist_ok=True)
    builder = Case11NumpyDatasetBuilder(
        output_dir=split_output_dir,
        delete_parts_after_merge=delete_parts,
        except_cols=except_cols,
    )
    run_timed_step(f"{split_name}: build case11 numpy parts", builder.process_csv_files, csv_files)
    merged = None
    if merge_parts:
        merged = run_timed_step(f"{split_name}: merge case11 numpy parts", builder.merge_parts)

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
    run_timed_step(f"{split_name}: write case11 metadata", write_json, metadata_path, metadata)
    return metadata


# ---------------------------------------------------------------------------
# Case12-specific loader API
# ---------------------------------------------------------------------------

CASE12_CASE_NAME = "case12"
CASE12_ARTIFACT_DIR_NAME = "numpy_dataset"

CASE12_GROUP_COL = "stay_id"
CASE12_WINDOW_START_COL = "window_start"
CASE12_TIME_COL = "window_end"
CASE12_SOURCE_TARGET_COL = "tgt_unexp_death"
CASE12_TARGET_COL = "tgt_unexp_death_tplus6"

CASE12_LABEL_MODE = "tgt_unexp_death_tplus6_anchor"
CASE12_TARGET_DEFINITION_VERSION = 1
CASE12_INPUT_WINDOW = "[t-23h,t]"
CASE12_EFFECTIVE_WINDOW = "target row at t+6h"
CASE12_ANCHOR_FORWARD_STEPS = 6
CASE12_ANCHOR_SHIFT_HOURS = 6.0
CASE12_WINDOW_SIZE = 24
CASE12_MOMENT_MIN_PERIODS = 4
CASE12_MOMENT_FEATURES = ("mean", "var", "skew", "kurt", "latest", "delta")

CASE12_STATIC_CURRENT_COLS = CASE11_STATIC_CURRENT_COLS.copy()
CASE12_CATEGORICAL_ONEHOT_COLS = CASE11_CATEGORICAL_ONEHOT_COLS.copy()
CASE12_DYNAMIC_ROLLING_COLS = CASE11_DYNAMIC_ROLLING_COLS.copy()
CASE12_TREND_COLS = [
    "var_heart_rate_6h",
    "var_map_6h",
    "var_resp_rate_6h",
    "var_spo2_6h",
    "crossing_hr_high_6h",
    "crossing_map_low_6h",
    "crossing_rr_high_6h",
    "crossing_spo2_low_6h",
    "crossing_total_6h",
    "miss_lab_troponin",
    "gap_lab_troponin",
    "miss_lab_bnp",
    "gap_lab_bnp",
    "miss_lab_procalcitonin",
    "gap_lab_procalcitonin",
    "miss_lab_crp",
    "gap_lab_crp",
    "miss_lab_lactate",
    "gap_lab_lactate",
    "miss_lab_bilirubin_total",
    "gap_lab_bilirubin_total",
    "miss_lab_pao2",
    "gap_lab_pao2",
    "miss_lab_paco2",
    "gap_lab_paco2",
    "miss_lab_ph",
    "gap_lab_ph",
    "miss_lab_ica",
    "gap_lab_ica",
]

CASE12_EXCEPT_COLS: list[str] = []
CASE12_CATEGORY_LEVELS = CASE11_CATEGORY_LEVELS


def case12_definition(output_dir: Path) -> dict[str, Any]:
    return {
        "case_name": CASE12_CASE_NAME,
        "output_dir": str(output_dir),
        "target_col": CASE12_TARGET_COL,
        "source_target_col": CASE12_SOURCE_TARGET_COL,
        "label_mode": CASE12_LABEL_MODE,
        "target_definition_version": CASE12_TARGET_DEFINITION_VERSION,
        "input_window": CASE12_INPUT_WINDOW,
        "effective_window": CASE12_EFFECTIVE_WINDOW,
        "window_size": CASE12_WINDOW_SIZE,
        "moment_min_periods": CASE12_MOMENT_MIN_PERIODS,
        "moment_features": list(CASE12_MOMENT_FEATURES),
        "anchor_forward_steps": CASE12_ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": CASE12_ANCHOR_SHIFT_HOURS,
        "static_current_cols": CASE12_STATIC_CURRENT_COLS,
        "dynamic_rolling_cols": CASE12_DYNAMIC_ROLLING_COLS,
        "trend_cols": CASE12_TREND_COLS,
        "categorical_onehot_cols": CASE12_CATEGORICAL_ONEHOT_COLS,
        "except_cols": CASE12_EXCEPT_COLS,
        "category_levels": CASE12_CATEGORY_LEVELS,
    }


def case12_feature_policy_hash(output_dir: Path) -> str:
    encoded = json.dumps(
        case12_definition(output_dir),
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def case12_metadata_path(output_dir: Path, split_name: str) -> Path:
    return (
        output_dir
        / CASE12_ARTIFACT_DIR_NAME
        / split_name
        / f"{split_name}_case12_metadata.json"
    )


def case12_required_columns() -> list[str]:
    cols = [
        CASE12_GROUP_COL,
        CASE12_WINDOW_START_COL,
        CASE12_TIME_COL,
        CASE12_SOURCE_TARGET_COL,
        *CASE12_STATIC_CURRENT_COLS,
        *CASE12_CATEGORICAL_ONEHOT_COLS,
        *CASE12_DYNAMIC_ROLLING_COLS,
        *CASE12_TREND_COLS,
    ]
    return list(dict.fromkeys(cols))


def case12_model_input_columns() -> set[str]:
    return (
        set(CASE12_STATIC_CURRENT_COLS)
        | set(CASE12_CATEGORICAL_ONEHOT_COLS)
        | set(CASE12_DYNAMIC_ROLLING_COLS)
        | set(CASE12_TREND_COLS)
    )


def case12_protected_non_feature_columns() -> set[str]:
    return {
        CASE12_GROUP_COL,
        CASE12_WINDOW_START_COL,
        CASE12_TIME_COL,
        CASE12_SOURCE_TARGET_COL,
    }


def case12_infer_except_cols(columns: list[str]) -> list[str]:
    allowed = case12_model_input_columns() | case12_protected_non_feature_columns()
    return sorted(col for col in columns if col not in allowed)


def case12_validate_required_columns(csv_path: Path) -> list[str]:
    columns = pd.read_csv(csv_path, nrows=0).columns.tolist()
    missing = sorted(set(case12_required_columns()) - set(columns))
    if missing:
        raise ValueError(f"Missing required Case12 columns in {csv_path}: {missing}")
    return columns


def case12_dynamic_feature_names() -> list[str]:
    return [
        f"{col}_{moment}_24h"
        for col in CASE12_DYNAMIC_ROLLING_COLS
        for moment in CASE12_MOMENT_FEATURES
    ]


def case12_static_feature_names() -> list[str]:
    return [f"{col}_current" for col in CASE12_STATIC_CURRENT_COLS]


def case12_trend_feature_names() -> list[str]:
    return [f"{col}_current" for col in CASE12_TREND_COLS]


def case12_categorical_feature_names() -> list[str]:
    names = []
    for col in CASE12_CATEGORICAL_ONEHOT_COLS:
        for level in CASE12_CATEGORY_LEVELS[col]:
            names.append(f"{col}__{level}")
    return names


def case12_feature_names() -> list[str]:
    return (
        case12_dynamic_feature_names()
        + case12_static_feature_names()
        + case12_trend_feature_names()
        + case12_categorical_feature_names()
    )


# Case12 라벨은 Case11과 동일하게 같은 stay의 t+6h source target을 사용한다.
def build_case12_tplus6_target(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    source_target = pd.to_numeric(df[CASE12_SOURCE_TARGET_COL], errors="coerce")
    groups = pd.to_numeric(df[CASE12_GROUP_COL], errors="raise")
    times = pd.to_datetime(df[CASE12_TIME_COL], errors="raise")
    y = np.zeros(len(df), dtype=np.int8)
    keep_mask = np.zeros(len(df), dtype=bool)
    dropped_rows_without_anchor = 0
    dropped_rows_time_mismatch = 0
    dropped_rows_missing_anchor_target = 0
    positive_rows = 0

    row_positions = pd.Series(np.arange(len(df), dtype=np.int64), index=df.index)
    for _, group_index in row_positions.groupby(groups, sort=False):
        positions = group_index.to_numpy(dtype=np.int64)
        if len(positions) <= CASE12_ANCHOR_FORWARD_STEPS:
            dropped_rows_without_anchor += len(positions)
            continue
        current_positions = positions[:-CASE12_ANCHOR_FORWARD_STEPS]
        anchor_positions = positions[CASE12_ANCHOR_FORWARD_STEPS:]
        hour_deltas = (
            times.iloc[anchor_positions].to_numpy()
            - times.iloc[current_positions].to_numpy()
        ) / np.timedelta64(1, "h")
        exact_anchor_mask = np.isclose(
            hour_deltas.astype(float),
            CASE12_ANCHOR_SHIFT_HOURS,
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
            raise ValueError(
                f"{CASE12_SOURCE_TARGET_COL} must be binary: {invalid_values[:10]}"
            )
        y_values = valid_anchor_targets.astype(np.int8)
        keep_mask[valid_current_positions] = True
        y[valid_current_positions] = y_values
        positive_rows += int(y_values.sum())
        dropped_rows_time_mismatch += int((~exact_anchor_mask).sum())
        dropped_rows_missing_anchor_target += int((~valid_target_mask).sum())
        dropped_rows_without_anchor += CASE12_ANCHOR_FORWARD_STEPS

    stats = {
        "source_target_col": CASE12_SOURCE_TARGET_COL,
        "target_col": CASE12_TARGET_COL,
        "label_mode": CASE12_LABEL_MODE,
        "target_definition_version": CASE12_TARGET_DEFINITION_VERSION,
        "input_window": CASE12_INPUT_WINDOW,
        "effective_window": CASE12_EFFECTIVE_WINDOW,
        "anchor_forward_steps": CASE12_ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": CASE12_ANCHOR_SHIFT_HOURS,
        "input_output_alignment": f"X(t) -> {CASE12_SOURCE_TARGET_COL}(t+6h)",
        "label_formula": "y(t) = source target row at same stay and window_end = t + 6h",
        "kept_rows": int(keep_mask.sum()),
        "dropped_rows_without_anchor": int(dropped_rows_without_anchor),
        "dropped_rows_time_mismatch": int(dropped_rows_time_mismatch),
        "dropped_rows_missing_anchor_target": int(dropped_rows_missing_anchor_target),
        "positive_rows_after_filter": int(positive_rows),
    }
    return y, keep_mask, stats


def build_case12_rolling_moment_features(values: pd.DataFrame) -> np.ndarray:
    numeric = values.apply(pd.to_numeric, errors="coerce").astype(np.float32)
    rolling_any = numeric.rolling(window=CASE12_WINDOW_SIZE, min_periods=1)
    arrays: dict[str, np.ndarray] = {
        "mean": rolling_any.mean().to_numpy(dtype=np.float32),
        "var": rolling_any.var(ddof=0).to_numpy(dtype=np.float32),
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        rolling_moment = numeric.rolling(
            window=CASE12_WINDOW_SIZE,
            min_periods=CASE12_MOMENT_MIN_PERIODS,
        )
        arrays["skew"] = rolling_moment.skew().to_numpy(dtype=np.float32)
        arrays["kurt"] = rolling_moment.kurt().to_numpy(dtype=np.float32)
    latest = numeric.to_numpy(dtype=np.float32)
    arrays["latest"] = latest
    earliest_positions = np.maximum(np.arange(len(numeric)) - CASE12_WINDOW_SIZE + 1, 0)
    arrays["delta"] = latest - latest[earliest_positions]
    stacked = np.empty(
        (len(numeric), numeric.shape[1] * len(CASE12_MOMENT_FEATURES)),
        dtype=np.float32,
    )
    for moment_idx, moment in enumerate(CASE12_MOMENT_FEATURES):
        stacked[:, moment_idx :: len(CASE12_MOMENT_FEATURES)] = arrays[moment]
    return stacked


def build_case12_dynamic_matrix(df: pd.DataFrame) -> np.ndarray:
    x_dynamic = np.empty(
        (len(df), len(CASE12_DYNAMIC_ROLLING_COLS) * len(CASE12_MOMENT_FEATURES)),
        dtype=np.float32,
    )
    for _, group in df.groupby(CASE12_GROUP_COL, sort=False):
        x_dynamic[group.index.to_numpy(dtype=np.int64)] = (
            build_case12_rolling_moment_features(group[CASE12_DYNAMIC_ROLLING_COLS])
        )
    return x_dynamic


def build_case12_static_matrix(df: pd.DataFrame) -> np.ndarray:
    return (
        df[CASE12_STATIC_CURRENT_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
    )


def build_case12_trend_matrix(df: pd.DataFrame) -> np.ndarray:
    return (
        df[CASE12_TREND_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
    )


def build_case12_categorical_matrix(df: pd.DataFrame) -> np.ndarray:
    x_cat = np.zeros(
        (
            len(df),
            sum(len(CASE12_CATEGORY_LEVELS[col]) for col in CASE12_CATEGORICAL_ONEHOT_COLS),
        ),
        dtype=np.float32,
    )
    offset = 0
    for col in CASE12_CATEGORICAL_ONEHOT_COLS:
        values = df[col].astype("object").astype(str)
        for idx, level in enumerate(CASE12_CATEGORY_LEVELS[col]):
            x_cat[:, offset + idx] = (values == level).to_numpy(dtype=np.float32)
        offset += len(CASE12_CATEGORY_LEVELS[col])
    return x_cat


def merge_case12_npy_parts(
    part_metadata: list[dict[str, Any]],
    output_dir: Path,
    feature_count: int,
) -> dict[str, Any]:
    total_rows = int(sum(int(item["rows"]) for item in part_metadata))
    paths = {
        "X": output_dir / "X.npy",
        "y": output_dir / "y.npy",
        "groups": output_dir / "groups.npy",
    }
    x_final = np.lib.format.open_memmap(
        paths["X"],
        mode="w+",
        dtype=np.float32,
        shape=(total_rows, feature_count),
    )
    y_final = np.lib.format.open_memmap(
        paths["y"],
        mode="w+",
        dtype=np.int8,
        shape=(total_rows,),
    )
    groups_final = np.lib.format.open_memmap(
        paths["groups"],
        mode="w+",
        dtype=np.int64,
        shape=(total_rows,),
    )
    cursor = 0
    for item in part_metadata:
        x_part = np.load(item["x_path"], mmap_mode="r")
        y_part = np.load(item["y_path"], mmap_mode="r")
        groups_part = np.load(item["groups_path"], mmap_mode="r")
        next_cursor = cursor + len(y_part)
        x_final[cursor:next_cursor] = x_part
        y_final[cursor:next_cursor] = y_part
        groups_final[cursor:next_cursor] = groups_part
        cursor = next_cursor
    x_final.flush()
    y_final.flush()
    groups_final.flush()
    return {
        "X": str(paths["X"]),
        "y": str(paths["y"]),
        "groups": str(paths["groups"]),
        "rows": total_rows,
        "features": feature_count,
    }


class Case12NumpyDatasetBuilder:
    def __init__(self, *, output_dir: Path, except_cols: list[str]) -> None:
        self.output_dir = output_dir
        self.except_cols = except_cols
        self.feature_names = case12_feature_names()
        self.part_metadata: list[dict[str, Any]] = []

    def process_csv_files(self, csv_files: list[Path]) -> None:
        for part_idx, csv_path in enumerate(csv_files, start=1):
            self.part_metadata.append(self.process_one_file(csv_path, part_idx))

    def process_one_file(self, csv_path: Path, part_idx: int) -> dict[str, Any]:
        print(f"[{part_idx:03d}] load {csv_path}")
        columns = case12_validate_required_columns(csv_path)
        file_except_cols = case12_infer_except_cols(columns)
        if file_except_cols != self.except_cols:
            raise ValueError(
                f"Case12 EXCEPT_COLS mismatch in {csv_path}. "
                f"expected={self.except_cols}, actual={file_except_cols}"
            )
        df = pd.read_csv(csv_path, usecols=case12_required_columns(), low_memory=False)
        df[CASE12_WINDOW_START_COL] = pd.to_datetime(
            df[CASE12_WINDOW_START_COL],
            errors="raise",
        )
        df[CASE12_TIME_COL] = pd.to_datetime(df[CASE12_TIME_COL], errors="raise")
        df = df.sort_values(
            [CASE12_GROUP_COL, CASE12_TIME_COL],
            kind="mergesort",
        ).reset_index(drop=True)
        y_full, keep_mask, label_stats = build_case12_tplus6_target(df)
        x = np.hstack(
            [
                build_case12_dynamic_matrix(df),
                build_case12_static_matrix(df),
                build_case12_trend_matrix(df),
                build_case12_categorical_matrix(df),
            ]
        ).astype(np.float32, copy=False)
        groups = (
            pd.to_numeric(df[CASE12_GROUP_COL], errors="raise")
            .astype(np.int64)
            .to_numpy()
        )
        x = x[keep_mask]
        y = y_full[keep_mask]
        groups = groups[keep_mask]
        part_dir = self.output_dir / "parts"
        part_dir.mkdir(parents=True, exist_ok=True)
        x_path = part_dir / f"X_part_{part_idx:03d}.npy"
        y_path = part_dir / f"y_part_{part_idx:03d}.npy"
        groups_path = part_dir / f"groups_part_{part_idx:03d}.npy"
        np.save(x_path, x)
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
            "loader_name": "icu_data_loader.case12",
            "case": CASE12_CASE_NAME,
            "case_definition": case12_definition(output_dir),
            "feature_policy_hash": case12_feature_policy_hash(output_dir),
            "target_col": CASE12_TARGET_COL,
            "source_target_col": CASE12_SOURCE_TARGET_COL,
            "input_dataset_mode": "case12_allowlist_rolling24h_current_trend_current_onehot",
            "artifact_format": "part_numpy" if merged is None else "part_numpy_with_merged_numpy",
            "feature_names": self.feature_names,
            "dynamic_rolling_feature_names": case12_dynamic_feature_names(),
            "static_current_feature_names": case12_static_feature_names(),
            "trend_current_feature_names": case12_trend_feature_names(),
            "categorical_onehot_feature_names": case12_categorical_feature_names(),
            "static_current_cols": CASE12_STATIC_CURRENT_COLS,
            "dynamic_rolling_cols": CASE12_DYNAMIC_ROLLING_COLS,
            "trend_cols": CASE12_TREND_COLS,
            "categorical_onehot_cols": CASE12_CATEGORICAL_ONEHOT_COLS,
            "except_cols": self.except_cols,
            "category_levels": CASE12_CATEGORY_LEVELS,
            "part_metadata": self.part_metadata,
            "label_transform_metadata": {
                "label_mode": CASE12_LABEL_MODE,
                "target_definition_version": CASE12_TARGET_DEFINITION_VERSION,
                "effective_window": CASE12_EFFECTIVE_WINDOW,
                "positive_rows_after_filter": positives,
            },
            "merged": merged,
            "rows": rows,
            "features": len(self.feature_names),
            "positive_rows": positives,
            "negative_rows": int(rows - positives),
        }


def validate_case12_metadata(metadata: dict[str, Any], output_dir: Path) -> None:
    expected_definition = case12_definition(output_dir)
    actual_definition = metadata.get("case_definition")
    expected_hash = case12_feature_policy_hash(output_dir)
    actual_hash = metadata.get("feature_policy_hash")
    if actual_definition != expected_definition or actual_hash != expected_hash:
        raise ValueError(
            "Existing Case12 artifact definition mismatch. "
            f"expected_definition={expected_definition}, actual_definition={actual_definition}, "
            f"expected_hash={expected_hash}, actual_hash={actual_hash}"
        )


# Case12 split artifact를 생성하거나 기존 artifact의 라벨/피처 정의를 검증해 재사용한다.
def build_or_load_case12_split(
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
    split_output_dir = output_dir / CASE12_ARTIFACT_DIR_NAME / split_name
    metadata_path = case12_metadata_path(output_dir, split_name)
    if metadata_path.exists():
        metadata = load_json(metadata_path)
        if reuse_numpy:
            validate_case12_metadata(metadata, output_dir)
            return metadata
        if not overwrite:
            validate_case12_metadata(metadata, output_dir)
            raise FileExistsError(f"Existing metadata found: {metadata_path}")
        if split_output_dir.exists():
            shutil.rmtree(split_output_dir)

    csv_files = run_timed_step(
        f"{split_name}: list csv files",
        list_csv_files,
        data_dir,
        csv_pattern,
        max_files,
    )
    first_columns = case12_validate_required_columns(csv_files[0])
    except_cols = case12_infer_except_cols(first_columns)
    stay_file_stats = run_timed_step(
        f"{split_name}: validate stay_id ownership",
        validate_stay_ids_do_not_cross_files,
        csv_files,
    )
    split_output_dir.mkdir(parents=True, exist_ok=True)
    builder = Case12NumpyDatasetBuilder(
        output_dir=split_output_dir,
        except_cols=except_cols,
    )
    run_timed_step(f"{split_name}: build case12 numpy parts", builder.process_csv_files, csv_files)
    merged = None
    if merge_parts:
        merged = run_timed_step(
            f"{split_name}: merge case12 numpy parts",
            merge_case12_npy_parts,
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
    run_timed_step(f"{split_name}: write case12 metadata", write_json, metadata_path, metadata)
    return metadata


# ---------------------------------------------------------------------------
# Case13-specific loader API
# ---------------------------------------------------------------------------

CASE13_CASE_NAME = "case13"
CASE13_ARTIFACT_DIR_NAME = "numpy_dataset"

CASE13_GROUP_COL = "stay_id"
CASE13_WINDOW_START_COL = "window_start"
CASE13_TIME_COL = "window_end"
CASE13_SOURCE_TARGET_COL = "tgt_unexp_death"
CASE13_TARGET_COL = "tgt_unexp_death_tplus6"

CASE13_LABEL_MODE = "tgt_unexp_death_tplus6_anchor"
CASE13_TARGET_DEFINITION_VERSION = 1
CASE13_INPUT_WINDOW = "[t-23h,t]"
CASE13_EFFECTIVE_WINDOW = "target row at t+6h"
CASE13_ANCHOR_FORWARD_STEPS = 6
CASE13_ANCHOR_SHIFT_HOURS = 6.0
CASE13_WINDOW_SIZE = 24

CASE13_STATIC_CURRENT_COLS = CASE11_STATIC_CURRENT_COLS.copy()
CASE13_CATEGORICAL_ONEHOT_COLS = CASE11_CATEGORICAL_ONEHOT_COLS.copy()
CASE13_DYNAMIC_SEQUENCE_COLS = CASE11_DYNAMIC_ROLLING_COLS.copy()
CASE13_EXCEPT_COLS: list[str] = []
CASE13_CATEGORY_LEVELS = CASE11_CATEGORY_LEVELS


def case13_definition(output_dir: Path) -> dict[str, Any]:
    return {
        "case_name": CASE13_CASE_NAME,
        "output_dir": str(output_dir),
        "target_col": CASE13_TARGET_COL,
        "source_target_col": CASE13_SOURCE_TARGET_COL,
        "label_mode": CASE13_LABEL_MODE,
        "target_definition_version": CASE13_TARGET_DEFINITION_VERSION,
        "input_window": CASE13_INPUT_WINDOW,
        "effective_window": CASE13_EFFECTIVE_WINDOW,
        "window_size": CASE13_WINDOW_SIZE,
        "anchor_forward_steps": CASE13_ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": CASE13_ANCHOR_SHIFT_HOURS,
        "static_current_cols": CASE13_STATIC_CURRENT_COLS,
        "dynamic_sequence_cols": CASE13_DYNAMIC_SEQUENCE_COLS,
        "categorical_onehot_cols": CASE13_CATEGORICAL_ONEHOT_COLS,
        "except_cols": CASE13_EXCEPT_COLS,
        "category_levels": CASE13_CATEGORY_LEVELS,
    }


def case13_feature_policy_hash(output_dir: Path) -> str:
    encoded = json.dumps(
        case13_definition(output_dir),
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def case13_metadata_path(output_dir: Path, split_name: str) -> Path:
    return (
        output_dir
        / CASE13_ARTIFACT_DIR_NAME
        / split_name
        / f"{split_name}_case13_metadata.json"
    )


def case13_required_columns() -> list[str]:
    cols = [
        CASE13_GROUP_COL,
        CASE13_WINDOW_START_COL,
        CASE13_TIME_COL,
        CASE13_SOURCE_TARGET_COL,
        *CASE13_STATIC_CURRENT_COLS,
        *CASE13_CATEGORICAL_ONEHOT_COLS,
        *CASE13_DYNAMIC_SEQUENCE_COLS,
    ]
    return list(dict.fromkeys(cols))


def case13_model_input_columns() -> set[str]:
    return (
        set(CASE13_STATIC_CURRENT_COLS)
        | set(CASE13_CATEGORICAL_ONEHOT_COLS)
        | set(CASE13_DYNAMIC_SEQUENCE_COLS)
    )


def case13_protected_non_feature_columns() -> set[str]:
    return {
        CASE13_GROUP_COL,
        CASE13_WINDOW_START_COL,
        CASE13_TIME_COL,
        CASE13_SOURCE_TARGET_COL,
    }


def case13_infer_except_cols(columns: list[str]) -> list[str]:
    allowed = case13_model_input_columns() | case13_protected_non_feature_columns()
    return sorted(col for col in columns if col not in allowed)


def case13_validate_required_columns(csv_path: Path) -> list[str]:
    columns = pd.read_csv(csv_path, nrows=0).columns.tolist()
    missing = sorted(set(case13_required_columns()) - set(columns))
    if missing:
        raise ValueError(f"Missing required Case13 columns in {csv_path}: {missing}")
    return columns


def case13_dynamic_feature_names() -> list[str]:
    return [
        f"{col}_time{time_idx}"
        for col in CASE13_DYNAMIC_SEQUENCE_COLS
        for time_idx in range(CASE13_WINDOW_SIZE)
    ]


def case13_static_feature_names() -> list[str]:
    return [f"{col}_current" for col in CASE13_STATIC_CURRENT_COLS]


def case13_categorical_feature_names() -> list[str]:
    names = []
    for col in CASE13_CATEGORICAL_ONEHOT_COLS:
        for level in CASE13_CATEGORY_LEVELS[col]:
            names.append(f"{col}__{level}")
    return names


def case13_feature_names() -> list[str]:
    return (
        case13_dynamic_feature_names()
        + case13_static_feature_names()
        + case13_categorical_feature_names()
    )


# Case13 라벨은 같은 stay에서 정확히 t+6h anchor row의 source target을 사용한다.
def build_case13_tplus6_target(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    source_target = pd.to_numeric(df[CASE13_SOURCE_TARGET_COL], errors="coerce")
    groups = pd.to_numeric(df[CASE13_GROUP_COL], errors="raise")
    times = pd.to_datetime(df[CASE13_TIME_COL], errors="raise")
    y = np.zeros(len(df), dtype=np.int8)
    keep_mask = np.zeros(len(df), dtype=bool)
    dropped_rows_without_anchor = 0
    dropped_rows_time_mismatch = 0
    dropped_rows_missing_anchor_target = 0
    positive_rows = 0

    row_positions = pd.Series(np.arange(len(df), dtype=np.int64), index=df.index)
    for _, group_index in row_positions.groupby(groups, sort=False):
        positions = group_index.to_numpy(dtype=np.int64)
        if len(positions) <= CASE13_ANCHOR_FORWARD_STEPS:
            dropped_rows_without_anchor += len(positions)
            continue
        current_positions = positions[:-CASE13_ANCHOR_FORWARD_STEPS]
        anchor_positions = positions[CASE13_ANCHOR_FORWARD_STEPS:]
        hour_deltas = (
            times.iloc[anchor_positions].to_numpy()
            - times.iloc[current_positions].to_numpy()
        ) / np.timedelta64(1, "h")
        exact_anchor_mask = np.isclose(
            hour_deltas.astype(float),
            CASE13_ANCHOR_SHIFT_HOURS,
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
            raise ValueError(
                f"{CASE13_SOURCE_TARGET_COL} must be binary: {invalid_values[:10]}"
            )
        y_values = valid_anchor_targets.astype(np.int8)
        keep_mask[valid_current_positions] = True
        y[valid_current_positions] = y_values
        positive_rows += int(y_values.sum())
        dropped_rows_time_mismatch += int((~exact_anchor_mask).sum())
        dropped_rows_missing_anchor_target += int((~valid_target_mask).sum())
        dropped_rows_without_anchor += CASE13_ANCHOR_FORWARD_STEPS

    stats = {
        "source_target_col": CASE13_SOURCE_TARGET_COL,
        "target_col": CASE13_TARGET_COL,
        "label_mode": CASE13_LABEL_MODE,
        "target_definition_version": CASE13_TARGET_DEFINITION_VERSION,
        "input_window": CASE13_INPUT_WINDOW,
        "effective_window": CASE13_EFFECTIVE_WINDOW,
        "anchor_forward_steps": CASE13_ANCHOR_FORWARD_STEPS,
        "anchor_shift_hours": CASE13_ANCHOR_SHIFT_HOURS,
        "input_output_alignment": f"X(t) -> {CASE13_SOURCE_TARGET_COL}(t+6h)",
        "label_formula": "y(t) = source target row at same stay and window_end = t + 6h",
        "kept_rows": int(keep_mask.sum()),
        "dropped_rows_without_anchor": int(dropped_rows_without_anchor),
        "dropped_rows_time_mismatch": int(dropped_rows_time_mismatch),
        "dropped_rows_missing_anchor_target": int(dropped_rows_missing_anchor_target),
        "positive_rows_after_filter": int(positive_rows),
    }
    return y, keep_mask, stats


def build_case13_sequence_features(values: pd.DataFrame) -> np.ndarray:
    numeric = values.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    row_count, col_count = numeric.shape
    stacked = np.full(
        (row_count, col_count * CASE13_WINDOW_SIZE),
        np.nan,
        dtype=np.float32,
    )
    for row_idx in range(row_count):
        start = max(0, row_idx - CASE13_WINDOW_SIZE + 1)
        window = numeric[start : row_idx + 1]
        pad = CASE13_WINDOW_SIZE - len(window)
        for col_idx in range(col_count):
            out_start = col_idx * CASE13_WINDOW_SIZE
            stacked[row_idx, out_start + pad : out_start + CASE13_WINDOW_SIZE] = (
                window[:, col_idx]
            )
    return stacked


def build_case13_dynamic_matrix(df: pd.DataFrame) -> np.ndarray:
    x_dynamic = np.empty(
        (len(df), len(CASE13_DYNAMIC_SEQUENCE_COLS) * CASE13_WINDOW_SIZE),
        dtype=np.float32,
    )
    for _, group in df.groupby(CASE13_GROUP_COL, sort=False):
        x_dynamic[group.index.to_numpy(dtype=np.int64)] = build_case13_sequence_features(
            group[CASE13_DYNAMIC_SEQUENCE_COLS]
        )
    return x_dynamic


def build_case13_static_matrix(df: pd.DataFrame) -> np.ndarray:
    return (
        df[CASE13_STATIC_CURRENT_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
    )


def build_case13_categorical_matrix(df: pd.DataFrame) -> np.ndarray:
    x_cat = np.zeros(
        (
            len(df),
            sum(len(CASE13_CATEGORY_LEVELS[col]) for col in CASE13_CATEGORICAL_ONEHOT_COLS),
        ),
        dtype=np.float32,
    )
    offset = 0
    for col in CASE13_CATEGORICAL_ONEHOT_COLS:
        values = df[col].astype("object").astype(str)
        for idx, level in enumerate(CASE13_CATEGORY_LEVELS[col]):
            x_cat[:, offset + idx] = (values == level).to_numpy(dtype=np.float32)
        offset += len(CASE13_CATEGORY_LEVELS[col])
    return x_cat


def merge_case13_npy_parts(
    part_metadata: list[dict[str, Any]],
    output_dir: Path,
    feature_count: int,
) -> dict[str, Any]:
    total_rows = int(sum(int(item["rows"]) for item in part_metadata))
    paths = {
        "X": output_dir / "X.npy",
        "y": output_dir / "y.npy",
        "groups": output_dir / "groups.npy",
    }
    x_final = np.lib.format.open_memmap(
        paths["X"],
        mode="w+",
        dtype=np.float32,
        shape=(total_rows, feature_count),
    )
    y_final = np.lib.format.open_memmap(paths["y"], mode="w+", dtype=np.int8, shape=(total_rows,))
    groups_final = np.lib.format.open_memmap(
        paths["groups"],
        mode="w+",
        dtype=np.int64,
        shape=(total_rows,),
    )
    cursor = 0
    for item in part_metadata:
        x_part = np.load(item["x_path"], mmap_mode="r")
        y_part = np.load(item["y_path"], mmap_mode="r")
        groups_part = np.load(item["groups_path"], mmap_mode="r")
        next_cursor = cursor + len(y_part)
        x_final[cursor:next_cursor] = x_part
        y_final[cursor:next_cursor] = y_part
        groups_final[cursor:next_cursor] = groups_part
        cursor = next_cursor
    x_final.flush()
    y_final.flush()
    groups_final.flush()
    return {
        "X": str(paths["X"]),
        "y": str(paths["y"]),
        "groups": str(paths["groups"]),
        "rows": total_rows,
        "features": feature_count,
    }


class Case13NumpyDatasetBuilder:
    def __init__(self, *, output_dir: Path, except_cols: list[str]) -> None:
        self.output_dir = output_dir
        self.except_cols = except_cols
        self.feature_names = case13_feature_names()
        self.part_metadata: list[dict[str, Any]] = []

    def process_csv_files(self, csv_files: list[Path]) -> None:
        for part_idx, csv_path in enumerate(csv_files, start=1):
            self.part_metadata.append(self.process_one_file(csv_path, part_idx))

    def process_one_file(self, csv_path: Path, part_idx: int) -> dict[str, Any]:
        print(f"[{part_idx:03d}] load {csv_path}")
        columns = case13_validate_required_columns(csv_path)
        file_except_cols = case13_infer_except_cols(columns)
        if file_except_cols != self.except_cols:
            raise ValueError(
                f"Case13 EXCEPT_COLS mismatch in {csv_path}. "
                f"expected={self.except_cols}, actual={file_except_cols}"
            )
        df = pd.read_csv(csv_path, usecols=case13_required_columns(), low_memory=False)
        df[CASE13_WINDOW_START_COL] = pd.to_datetime(
            df[CASE13_WINDOW_START_COL],
            errors="raise",
        )
        df[CASE13_TIME_COL] = pd.to_datetime(df[CASE13_TIME_COL], errors="raise")
        df = df.sort_values(
            [CASE13_GROUP_COL, CASE13_TIME_COL],
            kind="mergesort",
        ).reset_index(drop=True)
        y_full, keep_mask, label_stats = build_case13_tplus6_target(df)
        x = np.hstack(
            [
                build_case13_dynamic_matrix(df),
                build_case13_static_matrix(df),
                build_case13_categorical_matrix(df),
            ]
        ).astype(np.float32, copy=False)
        groups = (
            pd.to_numeric(df[CASE13_GROUP_COL], errors="raise")
            .astype(np.int64)
            .to_numpy()
        )
        x = x[keep_mask]
        y = y_full[keep_mask]
        groups = groups[keep_mask]
        part_dir = self.output_dir / "parts"
        part_dir.mkdir(parents=True, exist_ok=True)
        x_path = part_dir / f"X_part_{part_idx:03d}.npy"
        y_path = part_dir / f"y_part_{part_idx:03d}.npy"
        groups_path = part_dir / f"groups_part_{part_idx:03d}.npy"
        np.save(x_path, x)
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
            "loader_name": "icu_data_loader.case13",
            "case": CASE13_CASE_NAME,
            "case_definition": case13_definition(output_dir),
            "feature_policy_hash": case13_feature_policy_hash(output_dir),
            "target_col": CASE13_TARGET_COL,
            "source_target_col": CASE13_SOURCE_TARGET_COL,
            "input_dataset_mode": "case13_sequence24h_current_onehot",
            "artifact_format": "part_numpy" if merged is None else "part_numpy_with_merged_numpy",
            "feature_names": self.feature_names,
            "dynamic_sequence_feature_names": case13_dynamic_feature_names(),
            "static_current_feature_names": case13_static_feature_names(),
            "categorical_onehot_feature_names": case13_categorical_feature_names(),
            "static_current_cols": CASE13_STATIC_CURRENT_COLS,
            "dynamic_sequence_cols": CASE13_DYNAMIC_SEQUENCE_COLS,
            "categorical_onehot_cols": CASE13_CATEGORICAL_ONEHOT_COLS,
            "except_cols": self.except_cols,
            "category_levels": CASE13_CATEGORY_LEVELS,
            "part_metadata": self.part_metadata,
            "label_transform_metadata": {
                "label_mode": CASE13_LABEL_MODE,
                "target_definition_version": CASE13_TARGET_DEFINITION_VERSION,
                "effective_window": CASE13_EFFECTIVE_WINDOW,
                "positive_rows_after_filter": positives,
            },
            "merged": merged,
            "rows": rows,
            "features": len(self.feature_names),
            "positive_rows": positives,
            "negative_rows": int(rows - positives),
        }


def validate_case13_metadata(metadata: dict[str, Any], output_dir: Path) -> None:
    expected_definition = case13_definition(output_dir)
    actual_definition = metadata.get("case_definition")
    expected_hash = case13_feature_policy_hash(output_dir)
    actual_hash = metadata.get("feature_policy_hash")
    if actual_definition != expected_definition or actual_hash != expected_hash:
        raise ValueError(
            "Existing Case13 artifact definition mismatch. "
            f"expected_definition={expected_definition}, actual_definition={actual_definition}, "
            f"expected_hash={expected_hash}, actual_hash={actual_hash}"
        )


# Case13 split artifact를 생성하거나 기존 artifact의 라벨/피처 정의를 검증해 재사용한다.
def build_or_load_case13_split(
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
    split_output_dir = output_dir / CASE13_ARTIFACT_DIR_NAME / split_name
    metadata_path = case13_metadata_path(output_dir, split_name)
    if metadata_path.exists():
        metadata = load_json(metadata_path)
        if reuse_numpy:
            validate_case13_metadata(metadata, output_dir)
            return metadata
        if not overwrite:
            validate_case13_metadata(metadata, output_dir)
            raise FileExistsError(f"Existing metadata found: {metadata_path}")
        if split_output_dir.exists():
            shutil.rmtree(split_output_dir)

    csv_files = run_timed_step(
        f"{split_name}: list csv files",
        list_csv_files,
        data_dir,
        csv_pattern,
        max_files,
    )
    first_columns = case13_validate_required_columns(csv_files[0])
    except_cols = case13_infer_except_cols(first_columns)
    stay_file_stats = run_timed_step(
        f"{split_name}: validate stay_id ownership",
        validate_stay_ids_do_not_cross_files,
        csv_files,
    )
    split_output_dir.mkdir(parents=True, exist_ok=True)
    builder = Case13NumpyDatasetBuilder(
        output_dir=split_output_dir,
        except_cols=except_cols,
    )
    run_timed_step(f"{split_name}: build case13 numpy parts", builder.process_csv_files, csv_files)
    merged = None
    if merge_parts:
        merged = run_timed_step(
            f"{split_name}: merge case13 numpy parts",
            merge_case13_npy_parts,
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
    run_timed_step(f"{split_name}: write case13 metadata", write_json, metadata_path, metadata)
    return metadata


# 기본 feature policy로 실행한다. case.py에서는 build_dataset(args, policy)를 호출한다.
def main() -> None:
    args = parse_args()
    build_dataset(args, DEFAULT_FEATURE_POLICY)


if __name__ == "__main__":
    main()
