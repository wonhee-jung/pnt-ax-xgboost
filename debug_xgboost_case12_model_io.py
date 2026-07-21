#!/usr/bin/env python3
"""
VS Code debug entrypoint for Case12 model I/O.

This script reads one train CSV part and one validation CSV part, then builds
the exact Case12 model input arrays up to the model.fit() boundary.
No model training and no artifact writing are performed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import icu_data_loader as loader


TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
CSV_PATTERN = "v17_part_*.csv"


def first_csv(data_dir: Path) -> Path:
    files = sorted(data_dir.glob(CSV_PATTERN))
    if not files:
        raise FileNotFoundError(f"No CSV files found: {data_dir}/{CSV_PATTERN}")
    return files[0]


def build_case12_arrays(csv_path: Path) -> dict[str, Any]:
    columns = loader.case12_validate_required_columns(csv_path)
    except_cols = loader.case12_infer_except_cols(columns)

    df = pd.read_csv(csv_path, usecols=loader.case12_required_columns(), low_memory=False)
    df[loader.CASE12_WINDOW_START_COL] = pd.to_datetime(
        df[loader.CASE12_WINDOW_START_COL],
        errors="raise",
    )
    df[loader.CASE12_TIME_COL] = pd.to_datetime(df[loader.CASE12_TIME_COL], errors="raise")
    df = df.sort_values(
        [loader.CASE12_GROUP_COL, loader.CASE12_TIME_COL],
        kind="mergesort",
    ).reset_index(drop=True)

    y_full, keep_mask, label_stats = loader.build_case12_tplus6_target(df)
    x_dynamic = loader.build_case12_dynamic_matrix(df)
    x_static = loader.build_case12_static_matrix(df)
    x_trend = loader.build_case12_trend_matrix(df)
    x_categorical = loader.build_case12_categorical_matrix(df)

    # Break here to inspect raw feature blocks before model input assembly.
    x = np.hstack([x_dynamic, x_static, x_trend, x_categorical]).astype(
        np.float32,
        copy=False,
    )
    debug_feature_blocks = {
        "x_dynamic": x_dynamic,
        "x_static": x_static,
        "x_trend": x_trend,
        "x_categorical": x_categorical,
        "x_assembled_before_label_filter": x,
        "feature_names": loader.case12_feature_names(),
        "shapes": {
            "x_dynamic": x_dynamic.shape,
            "x_static": x_static.shape,
            "x_trend": x_trend.shape,
            "x_categorical": x_categorical.shape,
            "x_assembled_before_label_filter": x.shape,
        },
    }

    groups_full = (
        pd.to_numeric(df[loader.CASE12_GROUP_COL], errors="raise")
        .astype(np.int64)
        .to_numpy()
    )
    X = x[keep_mask]
    y = y_full[keep_mask]
    groups = groups_full[keep_mask]
    debug_model_inputs = {
        "X": X,
        "y": y,
        "groups": groups,
        "feature_names": loader.case12_feature_names(),
        "shapes": {
            "X": X.shape,
            "y": y.shape,
            "groups": groups.shape,
        },
    }

    return {
        "csv_path": csv_path,
        "df": df,
        "except_cols": except_cols,
        "label_stats": label_stats,
        "keep_mask": keep_mask,
        "x_dynamic": x_dynamic,
        "x_static": x_static,
        "x_trend": x_trend,
        "x_categorical": x_categorical,
        "X": X,
        "y": y,
        "groups": groups,
        "feature_names": loader.case12_feature_names(),
        "debug_feature_blocks": debug_feature_blocks,
        "debug_model_inputs": debug_model_inputs,
    }


def prepare_model_io() -> dict[str, Any]:
    train = build_case12_arrays(first_csv(TRAIN_DIR))
    validation = build_case12_arrays(first_csv(VALIDATION_DIR))
    if train["feature_names"] != validation["feature_names"]:
        raise ValueError("Train/validation feature_names mismatch.")

    model_inputs = {
        "X_train": train["X"],
        "y_train": train["y"],
        "X_validation": validation["X"],
        "y_validation": validation["y"],
    }
    model_context = {
        "train_groups": train["groups"],
        "validation_groups": validation["groups"],
        "feature_names": train["feature_names"],
        "train_debug": train,
        "validation_debug": validation,
    }
    model_outputs = {
        "fitted_model": None,
        "validation_probability": None,
        "validation_metrics": None,
    }
    return {
        "model_inputs": model_inputs,
        "model_context": model_context,
        "model_outputs": model_outputs,
    }


def main() -> dict[str, Any]:
    bundle = prepare_model_io()
    debug_anchor = bundle
    return debug_anchor


if __name__ == "__main__":
    main()
