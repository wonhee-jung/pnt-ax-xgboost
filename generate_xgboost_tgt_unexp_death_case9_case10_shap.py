#!/usr/bin/env python3
"""
Generate XGBoost built-in SHAP contribution artifacts for trained Case9/Case10 models.

This script does not retrain the model. It rebuilds or reuses the validation NumPy
feature matrix, loads the saved model artifact, predicts validation probabilities,
and writes contribution CSV/plots into the existing output directory.

Default execution is controlled by the module-level constants below. Do not pass
routine settings as a long CLI option list; change the constants instead.
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import joblib

import train_xgboost_tgt_unexp_death_case5 as case5_train
import train_xgboost_tgt_unexp_death_case9 as case9_train
import train_xgboost_tgt_unexp_death_case10 as case10_train
import xgboost_pipeline_utils as pipeline_utils


CASE_MODULES = {
    "case9": case9_train,
    "case10": case10_train,
}

# Default run configuration. Change these constants for normal repeated runs.
CASE_NAME = "case10"  # "case9" or "case10"
VALIDATION_DIR: Path | None = None  # None uses the selected case default.
OUTPUT_DIR: Path | None = None  # None uses the selected case default.
CSV_PATTERN: str | None = None  # None uses the selected case default.
WINDOW_SIZE: int | None = None  # None uses the training default.
MOMENT_MIN_PERIODS = 4
MOMENT_FEATURES = "mean,var,skew,kurt,latest,delta"
REUSE_NUMPY = True
DELETE_NUMPY_PARTS = False
MAX_VALIDATION_FILES: int | None = None
SHAP_SAMPLE_SIZE = 0
MAX_WINDOWS_PER_GROUP = 100
MAX_HEATMAP_STAYS = 40
GLOBAL_TOP_N = 20
GLOBAL_BOTTOM_N = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate SHAP contribution artifacts for trained Case9/Case10. "
            "Routine settings should be changed in module-level constants."
        )
    )
    parser.add_argument("--case", choices=sorted(CASE_MODULES), default=CASE_NAME)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-pattern", default=CSV_PATTERN)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--moment-min-periods", type=int, default=MOMENT_MIN_PERIODS)
    parser.add_argument(
        "--moment-features",
        default=MOMENT_FEATURES,
        help="Comma-separated rolling features to materialize.",
    )
    parser.add_argument(
        "--reuse-numpy",
        action=argparse.BooleanOptionalAction,
        default=REUSE_NUMPY,
        help="Reuse validation NumPy artifacts if they already exist.",
    )
    parser.add_argument(
        "--delete-numpy-parts",
        action=argparse.BooleanOptionalAction,
        default=DELETE_NUMPY_PARTS,
        help="Delete per-CSV part .npy files after merged validation arrays are written.",
    )
    parser.add_argument(
        "--max-validation-files",
        type=int,
        default=MAX_VALIDATION_FILES,
        help="Limit validation CSV files for smoke tests. Default uses all files.",
    )
    parser.add_argument(
        "--shap-sample-size",
        type=int,
        default=SHAP_SAMPLE_SIZE,
        help=(
            "Validation rows for global SHAP. Use 0 or negative for all rows; "
            "large values create large CSV/heatmap files."
        ),
    )
    parser.add_argument(
        "--max-windows-per-group",
        type=int,
        default=MAX_WINDOWS_PER_GROUP,
        help="Representative success/failure rows per group for individual SHAP plots.",
    )
    parser.add_argument(
        "--max-heatmap-stays",
        type=int,
        default=MAX_HEATMAP_STAYS,
        help="Maximum stay_id columns to include in the by-stay SHAP heatmap.",
    )
    parser.add_argument(
        "--global-top-n",
        type=int,
        default=GLOBAL_TOP_N,
        help="Number of global SHAP features to include in summary plots.",
    )
    parser.add_argument(
        "--global-bottom-n",
        type=int,
        default=GLOBAL_BOTTOM_N,
        help="Number of least-contributing global SHAP features to include.",
    )
    return parser.parse_args()


def model_joblib_path(case_name: str, output_dir: Path) -> Path:
    if case_name == "case9":
        return output_dir / "xgboost_tgt_unexp_death_case9.joblib"
    if case_name == "case10":
        return output_dir / "xgboost_tgt_unexp_death_case10.joblib"
    raise ValueError(f"Unsupported case: {case_name}")


def validate_output_artifacts_for_shap(
    *,
    case_name: str,
    output_dir: Path,
    reuse_numpy: bool,
) -> Path:
    model_path = model_joblib_path(case_name, output_dir)
    if not output_dir.exists():
        raise FileNotFoundError(
            f"Output directory does not exist: {output_dir}. "
            "Pass the trained model output directory, not a new directory."
        )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model joblib not found: {model_path}. "
            "SHAP generation must point to the directory that contains the trained joblib."
        )
    if reuse_numpy:
        metadata_path = (
            output_dir
            / "numpy_dataset"
            / "validation"
            / "validation_numpy_dataset_metadata.json"
        )
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Validation NumPy metadata not found: {metadata_path}. "
                "Use the trained output directory with validation NumPy artifacts, "
                "or rerun with --no-reuse-numpy to rebuild validation features."
            )
    return model_path


def infer_feature_columns(module, first_csv: Path):
    if module is case9_train:
        return module.infer_case9_feature_columns(first_csv)
    if module is case10_train:
        return module.infer_feature_columns(first_csv)
    raise ValueError(f"Unsupported module: {module.__name__}")


def parse_case_moment_features(module, value: str):
    if module is case10_train:
        return module.parse_moment_features(value)
    return pipeline_utils.parse_moment_features(value)


def case_window_size(module, override: int | None) -> int:
    if override is not None:
        return override
    if hasattr(module, "WINDOW_SIZE"):
        return int(module.WINDOW_SIZE)
    return int(case5_train.case5_numpy.WINDOW_SIZE)


def load_case_xy(module, metadata: dict):
    if hasattr(module, "load_xy"):
        return module.load_xy(metadata)
    return case5_train.load_xy(metadata)


def save_shap_summary_compatible(
    *,
    model,
    X_validation,
    feature_names,
    output_dir,
    validation_groups,
    y_validation,
    validation_probability,
    threshold: float,
    args: argparse.Namespace,
):
    kwargs = {
        "groups": validation_groups,
        "y_true": y_validation,
        "y_probability": validation_probability,
        "threshold": threshold,
        "sample_size": args.shap_sample_size,
        "max_windows_per_group": args.max_windows_per_group,
        "max_heatmap_stays": args.max_heatmap_stays,
        "global_top_n": args.global_top_n,
        "global_bottom_n": args.global_bottom_n,
    }
    supported = set(inspect.signature(case5_train.save_shap_summary_binary).parameters)
    compatible_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key in supported
    }
    skipped_kwargs = sorted(set(kwargs) - set(compatible_kwargs))
    if skipped_kwargs:
        print(f"skip unsupported SHAP args: {skipped_kwargs}")
    return case5_train.save_shap_summary_binary(
        model,
        X_validation,
        feature_names,
        output_dir,
        **compatible_kwargs,
    )


def main() -> None:
    args = parse_args()
    module = CASE_MODULES[args.case]
    output_dir = args.output_dir or module.OUTPUT_DIR
    validation_dir = args.validation_dir or module.VALIDATION_DIR
    csv_pattern = args.csv_pattern or module.CSV_PATTERN
    window_size = case_window_size(module, args.window_size)
    model_path = validate_output_artifacts_for_shap(
        case_name=args.case,
        output_dir=output_dir,
        reuse_numpy=args.reuse_numpy,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    moment_features = parse_case_moment_features(module, args.moment_features)

    with pipeline_utils.timed_step("List validation CSV files"):
        validation_files = case5_train.list_split_files(
            validation_dir,
            csv_pattern,
            args.max_validation_files,
        )
        print(f"validation files: {len(validation_files)}")

    with pipeline_utils.timed_step("Infer numeric feature columns"):
        static_cols, dynamic_cols, usecols = infer_feature_columns(
            module,
            validation_files[0],
        )
        print(f"static numeric columns: {len(static_cols)}")
        print(f"dynamic numeric columns: {len(dynamic_cols)}")

    with pipeline_utils.timed_step("Build or load validation NumPy dataset"):
        validation_metadata = module.build_or_load_numpy_dataset(
            split_name="validation",
            csv_files=validation_files,
            output_dir=output_dir,
            static_cols=static_cols,
            dynamic_cols=dynamic_cols,
            usecols=usecols,
            window_size=window_size,
            moment_min_periods=args.moment_min_periods,
            moment_features=moment_features,
            delete_numpy_parts=args.delete_numpy_parts,
            reuse_numpy=args.reuse_numpy,
        )

    with pipeline_utils.timed_step("Load validation NumPy memmaps"):
        X_validation, y_validation, validation_groups = load_case_xy(
            module,
            validation_metadata,
        )

    with pipeline_utils.timed_step("Load trained model"):
        payload = joblib.load(model_path)
        model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        threshold = (
            float(payload.get("threshold", case5_train.DEFAULT_THRESHOLD))
            if isinstance(payload, dict)
            else case5_train.DEFAULT_THRESHOLD
        )
        feature_names = (
            payload.get("feature_names")
            if isinstance(payload, dict)
            else None
        ) or validation_metadata["feature_names"]
        print(f"model: {model_path}")
        print(f"threshold: {threshold}")
        print(f"features: {len(feature_names)}")

    with pipeline_utils.timed_step("Predict validation probabilities"):
        validation_probability = case5_train.predict_probability(model, X_validation)

    with pipeline_utils.timed_step("Save SHAP summary"):
        shap_output = save_shap_summary_compatible(
            model=model,
            X_validation=X_validation,
            feature_names=feature_names,
            output_dir=output_dir,
            validation_groups=validation_groups,
            y_validation=y_validation,
            validation_probability=validation_probability,
            threshold=threshold,
            args=args,
        )

    pipeline_utils.write_json(output_dir / "shap_metadata.json", shap_output)
    print("SHAP complete")
    print(shap_output)


if __name__ == "__main__":
    main()
