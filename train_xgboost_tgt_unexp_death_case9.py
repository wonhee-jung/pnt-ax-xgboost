#!/usr/bin/env python3
"""
Train Case9 XGBClassifier for 6h-gap 24h-horizon unexpected death risk.

Case9 keeps the Case7 feature policy but replaces the native tgt_unexp_death
label with a stricter target:
  - positive: death in (T+6h, T+30h]
  - exclude:  death in [T, T+6h]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

import prepare_xgboost_case5_numpy_dataset as case5_numpy
import train_xgboost_tgt_unexp_death_case5 as case5_train
import xgboost_pipeline_utils as pipeline_utils


N_TRIALS: int | str = 5

TARGET_COL = "tgt_unexp_death_gap6_h24"
SOURCE_TARGET_COL = "tgt_unexp_death"
REF_TTE_COL = "ref_tte_death"
CSV_PATTERN = "v17_part_*.csv"
SEED = 42
LEAD_HOURS = 6.0
HORIZON_HOURS = 24.0

TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
OUTPUT_DIR = Path("outputs/outputs_xgboost_tgt_unexp_death_case9_xgbclassifier_gap6_h24")
ARTIFACT_DIR_NAME = "numpy_dataset"

CASE9_EXCLUDED_PROXY_COLS = {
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train Case9 XGBClassifier with a 6h lead-time gap and 24h death horizon."
        )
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
        help="Comma-separated rolling features to materialize.",
    )
    parser.add_argument(
        "--delete-numpy-parts",
        action="store_true",
        help="Delete per-CSV part .npy files after merged X/y/groups arrays are written.",
    )
    parser.add_argument("--max-train-files", type=int, default=None)
    parser.add_argument("--max-validation-files", type=int, default=None)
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
    parser.add_argument("--optuna-trials", type=int, default=30)
    parser.add_argument("--optuna-timeout", type=int, default=None)
    parser.add_argument(
        "--optuna-study-name",
        default="case9_tgt_unexp_death_xgbclassifier_gap6_h24",
    )
    parser.add_argument(
        "--optuna-metric",
        default="auprc",
        choices=["auprc", "roc_auc"],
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


def excluded_columns(columns: list[str]) -> set[str]:
    excluded = case5_numpy.excluded_columns(columns)
    excluded |= {col for col in columns if col.startswith("cur_sofa_")}
    excluded |= CASE9_EXCLUDED_PROXY_COLS
    return excluded


def infer_case9_feature_columns(first_csv: Path) -> tuple[list[str], list[str], list[str]]:
    import pandas as pd

    sample = pd.read_csv(first_csv, nrows=5000, low_memory=False)
    columns = sample.columns.tolist()
    required = {
        case5_numpy.GROUP_COL,
        case5_numpy.TIME_COL,
        SOURCE_TARGET_COL,
        REF_TTE_COL,
    }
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
        col
        for col in columns
        if col in case5_numpy.STATIC_NUMERIC_COLS and col in numeric_candidates
    ]
    dynamic_cols = [col for col in numeric_candidates if col not in static_cols]
    usecols = [
        case5_numpy.GROUP_COL,
        case5_numpy.TIME_COL,
        SOURCE_TARGET_COL,
        REF_TTE_COL,
    ]
    usecols += static_cols + dynamic_cols
    return static_cols, dynamic_cols, usecols


def case9_label_transform(df):
    return pipeline_utils.build_gap_window_binary_target(
        df,
        ref_tte_col=REF_TTE_COL,
        lead_hours=LEAD_HOURS,
        horizon_hours=HORIZON_HOURS,
    )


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
        label_transform=case9_label_transform,
    )
    builder.process_csv_files(csv_files)
    merged = builder.merge_parts()
    metadata = {
        "case": "case9_xgbclassifier_gap6_h24",
        "split": split_name,
        "data_dir": str(csv_files[0].parent) if csv_files else "",
        "csv_pattern": CSV_PATTERN,
        "file_count": len(csv_files),
        "csv_files": [str(path) for path in csv_files],
        "source_target_col": SOURCE_TARGET_COL,
        "ref_tte_col": REF_TTE_COL,
        "lead_hours": LEAD_HOURS,
        "horizon_hours": HORIZON_HOURS,
        "case9_excluded_proxy_columns": sorted(CASE9_EXCLUDED_PROXY_COLS),
        **builder.metadata(merged),
    }
    pipeline_utils.write_json(metadata_path, metadata)
    return metadata


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = pipeline_utils.setup_run_logging(args.output_dir, args)
    current_stage = "initialize"

    try:
        max_train_files = max_files_from_n_trials(args.max_train_files, args.all_files)
        max_validation_files = max_files_from_n_trials(
            args.max_validation_files,
            args.all_files,
        )
        moment_features = pipeline_utils.parse_moment_features(args.moment_features)

        current_stage = "List split CSV files"
        with pipeline_utils.timed_step(current_stage):
            train_files = case5_train.list_split_files(
                args.train_dir,
                args.csv_pattern,
                max_train_files,
            )
            validation_files = case5_train.list_split_files(
                args.validation_dir,
                args.csv_pattern,
                max_validation_files,
            )
            print(f"train files: {len(train_files)}")
            print(f"validation files: {len(validation_files)}")

        current_stage = "Infer Case9 numeric feature columns"
        with pipeline_utils.timed_step(current_stage):
            static_cols, dynamic_cols, usecols = infer_case9_feature_columns(train_files[0])
            print(f"static numeric columns: {len(static_cols)}")
            print(f"dynamic numeric columns: {len(dynamic_cols)}")
            print("excluded proxy columns:", sorted(CASE9_EXCLUDED_PROXY_COLS))

        current_stage = "Build train NumPy dataset"
        with pipeline_utils.timed_step(current_stage):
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

        current_stage = "Build validation NumPy dataset"
        with pipeline_utils.timed_step(current_stage):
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

        current_stage = "Load NumPy memmaps"
        with pipeline_utils.timed_step(current_stage):
            X_train, y_train, _ = case5_train.load_xy(train_metadata)
            X_validation, y_validation, validation_groups = case5_train.load_xy(
                validation_metadata
            )

        scale_pos_weight = case5_train.positive_weight_from_y(y_train)
        optuna_summary = None
        if args.use_optuna:
            current_stage = "Run Optuna hyperparameter search"
            with pipeline_utils.timed_step(current_stage):
                best_optuna_params, optuna_summary = case5_train.run_optuna(
                    args=args,
                    X_train=X_train,
                    y_train=y_train,
                    X_validation=X_validation,
                    y_validation=y_validation,
                    scale_pos_weight=scale_pos_weight,
                    output_dir=args.output_dir,
                )
            model = case5_train.build_classifier_from_params(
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
            model = case5_train.build_classifier(args, scale_pos_weight)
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

        current_stage = "Train XGBClassifier"
        with pipeline_utils.timed_step(current_stage):
            model.fit(
                X_train,
                y_train.astype(int),
                eval_set=[(X_validation, y_validation.astype(int))],
                verbose=True,
            )

        current_stage = "Predict validation probabilities"
        with pipeline_utils.timed_step(current_stage):
            validation_probability = case5_train.predict_probability(model, X_validation)

        current_stage = "Tune binary threshold"
        with pipeline_utils.timed_step(current_stage):
            threshold, threshold_summary = case5_train.tune_threshold(
                y_validation,
                validation_probability,
                args.threshold_trials,
                args.recall_target,
                args.output_dir,
            )

        current_stage = "Evaluate metrics"
        with pipeline_utils.timed_step(current_stage):
            metrics = {
                "default_threshold": case5_train.evaluate_binary(
                    y_validation,
                    validation_probability,
                    case5_train.DEFAULT_THRESHOLD,
                ),
                "tuned_threshold": case5_train.evaluate_binary(
                    y_validation,
                    validation_probability,
                    threshold,
                ),
                "threshold_optimization": threshold_summary,
                "stay_level": {
                    "tuned_threshold": case5_train.evaluate_stay_level(
                        validation_groups,
                        y_validation,
                        validation_probability,
                        threshold,
                        args.output_dir,
                    )
                },
            }

        current_stage = "Save metric plots"
        with pipeline_utils.timed_step(current_stage):
            case5_train.save_confusion_matrix_plot(
                args.output_dir / "confusion_matrix_default_threshold.png",
                metrics["default_threshold"],
                "Case9 Default Threshold Confusion Matrix",
            )
            case5_train.save_confusion_matrix_plot(
                args.output_dir / "confusion_matrix_tuned_threshold.png",
                metrics["tuned_threshold"],
                "Case9 Tuned Threshold Confusion Matrix",
            )
            case5_train.save_auc_curves(
                args.output_dir / "auc_roc_pr_curves.png",
                y_validation,
                validation_probability,
            )

        current_stage = "Save artifacts"
        with pipeline_utils.timed_step(current_stage):
            model_path = args.output_dir / "xgboost_tgt_unexp_death_case9.json"
            model.save_model(model_path)
            joblib.dump(
                {
                    "model": model,
                    "feature_names": train_metadata["feature_names"],
                    "feature_index": train_metadata["feature_index"],
                    "threshold": threshold,
                    "target": TARGET_COL,
                    "source_target_col": SOURCE_TARGET_COL,
                    "ref_tte_col": REF_TTE_COL,
                    "lead_hours": LEAD_HOURS,
                    "horizon_hours": HORIZON_HOURS,
                    "excluded_proxy_columns": sorted(CASE9_EXCLUDED_PROXY_COLS),
                },
                args.output_dir / "xgboost_tgt_unexp_death_case9.joblib",
            )
            case5_train.save_validation_predictions(
                args.output_dir,
                validation_groups,
                y_validation,
                validation_probability,
                threshold,
            )

        train_label_meta = train_metadata.get("label_transform_metadata") or {}
        validation_label_meta = validation_metadata.get("label_transform_metadata") or {}
        run_metadata = {
            "case_name": "case9_tgt_unexp_death_xgbclassifier_gap6_h24",
            "design_doc": "codex_md/xgboost_case5_v17_unexp_death_large_split_design.md",
            "target": TARGET_COL,
            "source_target_col": SOURCE_TARGET_COL,
            "ref_tte_col": REF_TTE_COL,
            "lead_hours": LEAD_HOURS,
            "horizon_hours": HORIZON_HOURS,
            "target_window": validation_label_meta.get("target_window"),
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
            "excluded_proxy_columns": sorted(CASE9_EXCLUDED_PROXY_COLS),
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
                "excluded_proxy_columns": sorted(CASE9_EXCLUDED_PROXY_COLS),
                "lead_hours": LEAD_HOURS,
                "horizon_hours": HORIZON_HOURS,
                "target_window": validation_label_meta.get("target_window"),
            },
        )

        print("Training complete")
        print(json.dumps(run_metadata, ensure_ascii=False, indent=2))
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        pipeline_utils.log_run_complete(
            "case9 main",
            {
                "stage": current_stage,
                "output_dir": str(args.output_dir),
                "log_file": str(log_path),
            },
        )
    except BaseException:
        pipeline_utils.log_current_exception(
            "case9 main",
            {
                "stage": current_stage,
                "output_dir": str(args.output_dir),
                "log_file": str(log_path),
                "train_dir": str(args.train_dir),
                "validation_dir": str(args.validation_dir),
                "use_optuna": bool(args.use_optuna),
                "reuse_numpy": bool(args.reuse_numpy),
            },
        )
        raise


if __name__ == "__main__":
    main()
