#!/usr/bin/env python3
"""
Example script for inspecting the real icu_data_loader.py build/load flow.

This script does not train a model. It builds the NumPy dataset through
icu_data_loader.py, loads the generated X/y/groups arrays, and exports a CSV
view so the processed dataset can be inspected directly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

import icu_data_loader as loader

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


EXAMPLE_NAME = "icu_data_loader_csv_view"
OUTPUT_DIR = Path("sample/preprocessed_v17/example_icu_data_loader_csv_view_9")
CSV_EXPORT_DIR_NAME = "csv_view"

# This example builds both train and validation datasets by default.
SPLIT_TO_BUILD = "both"
MAX_FILES = None
CSV_EXPORT_MAX_STAYS: int | None = 10

# Build a fresh artifact by default after label/policy changes.
REUSE_NUMPY = False
OVERWRITE_NUMPY = False
DELETE_PARTS = True

# This example owns its input exclusion policy so the exported CSV can be
# reproduced from this file alone.
EXCEPT_COLS = [
    # 식별자 (5개)
    "stay_id",
    "hadm_id",
    "subject_id",
    "window_start",
    "window_end",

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
]

# This example owns its static feature policy.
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

FEATURE_POLICY = loader.FeaturePolicy(
    except_cols=EXCEPT_COLS,
    static_cols=STATIC_COLS,
)


def build_args() -> argparse.Namespace:
    return argparse.Namespace(
        parts_dir=loader.PARTS_DIR,
        train_dir=loader.TRAIN_DIR,
        validation_dir=loader.VALIDATION_DIR,
        split_manifest=loader.SPLIT_MANIFEST_PATH,
        split_metadata=loader.SPLIT_METADATA_PATH,
        split_seed=loader.SPLIT_SEED,
        validation_size=loader.VALIDATION_SIZE,
        split_search_iterations=loader.SPLIT_SEARCH_ITERATIONS,
        positive_row_rate_target=loader.POSITIVE_ROW_RATE_TARGET,
        positive_row_rate_tolerance=loader.POSITIVE_ROW_RATE_TOLERANCE,
        output_dir=OUTPUT_DIR,
        csv_pattern=loader.CSV_PATTERN,
        split=SPLIT_TO_BUILD,
        window_size=loader.WINDOW_SIZE,
        max_files=MAX_FILES,
        delete_parts=DELETE_PARTS,
        reuse_numpy=REUSE_NUMPY,
        overwrite=OVERWRITE_NUMPY,
        overwrite_split=loader.OVERWRITE_SPLIT,
    )


def metadata_path(output_dir: Path, split_name: str) -> Path:
    return (
        output_dir
        / loader.ARTIFACT_DIR_NAME
        / split_name
        / f"{split_name}_icu_data_loader_metadata.json"
    )


def load_metadata(output_dir: Path, split_name: str) -> dict[str, Any]:
    return json.loads(metadata_path(output_dir, split_name).read_text(encoding="utf-8"))


def split_names_from_arg(split: str) -> list[str]:
    if split == "both":
        return ["train", "validation"]
    return [split]


def export_numpy_dataset_to_csv(
    *,
    output_dir: Path,
    split_name: str,
    max_stays: int | None,
) -> tuple[Path, list[str], int, int]:
    metadata = load_metadata(output_dir, split_name)
    merged = metadata["merged"]
    feature_names = metadata["feature_names"]
    numeric_feature_names = metadata.get("numeric_feature_names") or feature_names
    forbidden_feature_names = {
        loader.GROUP_COL,
        "hadm_id",
        "subject_id",
        "window_start",
        "window_end",
        loader.TARGET_COL,
    }
    forbidden_in_features = sorted(forbidden_feature_names & set(feature_names))
    if forbidden_in_features:
        raise ValueError(
            "Forbidden ID/time/target columns are present in feature_names. "
            f"Regenerate artifacts after fixing EXCEPT_COLS. columns={forbidden_in_features}"
        )

    X = None
    if not metadata.get("raw_feature_part_paths"):
        X = np.load(merged["X"], mmap_mode="r")
    y = np.load(merged["y"], mmap_mode="r")
    groups = np.load(merged["groups"], mmap_mode="r")
    window_start = np.load(merged["window_start"], mmap_mode="r")
    window_end = np.load(merged["window_end"], mmap_mode="r")
    unique_stays = pd.unique(groups)
    selected_stays = unique_stays if max_stays is None else unique_stays[: int(max_stays)]

    export_dir = output_dir / CSV_EXPORT_DIR_NAME / split_name
    export_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = []
    row_count = 0
    feature_part_cache: dict[str, pd.DataFrame] = {}

    def feature_frame_for_global_mask(global_mask: np.ndarray) -> pd.DataFrame:
        if not metadata.get("raw_feature_part_paths"):
            return pd.DataFrame(X[global_mask], columns=numeric_feature_names)

        frames = []
        cursor = 0
        for part in metadata["part_metadata"]:
            rows = int(part["rows"])
            part_mask = global_mask[cursor : cursor + rows]
            if part_mask.any():
                path = str(part["feature_frame_path"])
                if path not in feature_part_cache:
                    feature_part_cache[path] = pd.read_parquet(path)
                frames.append(feature_part_cache[path].loc[part_mask].reset_index(drop=True))
            cursor += rows
        if not frames:
            return pd.DataFrame(columns=feature_names)
        return pd.concat(frames, ignore_index=True)

    for stay_id in tqdm(selected_stays, desc=f"{split_name}: write stay csv", unit="stay"):
        keep_mask = groups == stay_id
        stay_rows = int(keep_mask.sum())
        row_count += stay_rows
        frame = feature_frame_for_global_mask(keep_mask)
        frame.insert(0, loader.GROUP_COL, groups[keep_mask])
        frame.insert(1, "window_start", window_start[keep_mask])
        frame.insert(2, "window_end", window_end[keep_mask])
        frame.insert(3, loader.TARGET_COL, y[keep_mask])
        csv_path = export_dir / f"stay_id_{int(stay_id)}.csv"
        frame.to_csv(csv_path, index=False)
        csv_paths.append(str(csv_path))
    return export_dir, csv_paths, row_count, int(len(selected_stays))


def main() -> None:
    args = build_args()

    # Build/load only. This example intentionally omits model training,
    # evaluation, and prediction so the data processing output is easy to inspect.
    with tqdm(total=1, desc="build numpy dataset", unit="step") as progress:
        start = perf_counter()
        loader.build_dataset(args, FEATURE_POLICY)
        elapsed = perf_counter() - start
        progress.set_postfix_str(f"{elapsed:.1f}s")
        progress.update(1)

    exported = []
    split_names = split_names_from_arg(args.split)
    for split_name in tqdm(split_names, desc="export csv views", unit="split"):
        start = perf_counter()
        csv_dir, csv_files, csv_rows, csv_stays = export_numpy_dataset_to_csv(
            output_dir=args.output_dir,
            split_name=split_name,
            max_stays=CSV_EXPORT_MAX_STAYS,
        )
        elapsed = perf_counter() - start
        metadata = load_metadata(args.output_dir, split_name)
        exported.append(
            {
                "example": EXAMPLE_NAME,
                "split": split_name,
                "numpy_X": metadata["merged"]["X"],
                "numpy_y": metadata["merged"]["y"],
                "numpy_groups": metadata["merged"]["groups"],
                "csv_view_dir": str(csv_dir),
                "csv_files": csv_files,
                "csv_file_count": len(csv_files),
                "csv_split_unit": "stay_id",
                "csv_max_stays": CSV_EXPORT_MAX_STAYS,
                "csv_stays": csv_stays,
                "csv_rows": csv_rows,
                "total_rows": metadata["merged"]["rows"],
                "feature_count": metadata["merged"]["features"],
                "positive_rows": metadata["positive_rows"],
                "export_elapsed_sec": round(elapsed, 3),
            }
        )
    with tqdm(total=1, desc="print export summary", unit="step") as progress:
        start = perf_counter()
        print(json.dumps({"exports": exported}, ensure_ascii=False, indent=2))
        elapsed = perf_counter() - start
        progress.set_postfix_str(f"{elapsed:.1f}s")
        progress.update(1)


if __name__ == "__main__":
    main()
