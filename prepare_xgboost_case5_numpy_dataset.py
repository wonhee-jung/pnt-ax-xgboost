#!/usr/bin/env python3
"""
Create Case5 NumPy arrays from v17 split CSV files.

The reusable sequential NumPy builder lives in xgboost_pipeline_utils.py. This
wrapper only defines the v17/case5 column policy and command-line interface.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import xgboost_pipeline_utils as pipeline_utils


DATA_DIR = Path("sample/v17/v17_parts")
OUTPUT_DIR = Path("outputs/outputs_xgboost_tgt_unexp_death_case5/numpy_dataset")
CSV_PATTERN = "v17_part_*.csv"
TARGET_COL = "tgt_unexp_death"
GROUP_COL = "stay_id"
TIME_COL = "window_end"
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create Case5 NumPy arrays from sample/v17 split CSV files."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-pattern", default=CSV_PATTERN)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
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
        "--delete-parts",
        action="store_true",
        help="Delete per-CSV part .npy files after merged X/y/groups arrays are written.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional smoke-test limit. Omit for all 100 files.",
    )
    return parser.parse_args()


def excluded_columns(columns: list[str]) -> set[str]:
    excluded = set(ID_AND_TIME_COLS)
    excluded |= STRICT_MASKING_COLS
    excluded |= {col for col in columns if col.startswith("tgt_")}
    excluded |= {col for col in columns if col.startswith("ref_")}
    excluded |= {col for col in columns if col.startswith("cur_rg_")}
    excluded.add("censoring_type")
    return excluded


def infer_feature_columns(first_csv: Path) -> tuple[list[str], list[str], list[str]]:
    sample = pd.read_csv(first_csv, nrows=5000, low_memory=False)
    columns = sample.columns.tolist()
    required = {GROUP_COL, TIME_COL, TARGET_COL}
    missing_required = sorted(required - set(columns))
    if missing_required:
        raise ValueError(f"Missing required columns in {first_csv}: {missing_required}")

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
    usecols = [GROUP_COL, TIME_COL, TARGET_COL] + static_cols + dynamic_cols
    return static_cols, dynamic_cols, usecols


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_files = pipeline_utils.list_csv_files(
        args.data_dir,
        args.csv_pattern,
        args.max_files,
    )
    moment_features = pipeline_utils.parse_moment_features(args.moment_features)
    static_cols, dynamic_cols, usecols = infer_feature_columns(csv_files[0])

    builder = pipeline_utils.SequentialNumpyDatasetBuilder(
        output_dir=args.output_dir,
        group_col=GROUP_COL,
        time_col=TIME_COL,
        target_col=TARGET_COL,
        static_cols=static_cols,
        dynamic_cols=dynamic_cols,
        usecols=usecols,
        window_size=args.window_size,
        moment_min_periods=args.moment_min_periods,
        moment_features=moment_features,
        delete_parts_after_merge=args.delete_parts,
    )
    builder.process_csv_files(csv_files)
    merged = builder.merge_parts()
    metadata = {
        "case": "case5",
        "data_dir": str(args.data_dir),
        "csv_pattern": args.csv_pattern,
        "file_count": len(csv_files),
        **builder.metadata(merged),
    }

    metadata_path = args.output_dir / "case5_numpy_dataset_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {merged['X']}")
    print(f"Wrote {merged['y']}")
    print(f"Wrote {merged['groups']}")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
