#!/usr/bin/env python3
'''
sample/v16/icu_training_data_v16.csv 샘플 데이터로 XGBoost Case3 학습
주요 사항
- Case2 설계/실행 구조를 기준으로 사용
- Rolling masking 적용 데이터 사용
- 24시간 대표값 feature 사용
- 수치형 dynamic feature에 3차/4차 moment(skew/kurt) 추가
- XGBRegressor 순서형 회귀 사용
- validation 예측값 고정 후 threshold 최적화
'''

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import train_xgboost_tgt_fut_rg_clinical_case2 as case2

# Moment 구성시 24시간 이내 최소 4개 값이 관측되어야함
MOMENT_MIN_PERIODS = 4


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
    rolling = numeric.rolling(window=case2.LAG_HOURS, min_periods=1)
    moment_rolling = numeric.rolling(
        window=case2.LAG_HOURS,
        min_periods=MOMENT_MIN_PERIODS,
    )

    parts = [
        numeric.add_suffix("_last"),
        rolling.mean().add_suffix("_mean_24h"),
        rolling.min().add_suffix("_min_24h"),
        rolling.max().add_suffix("_max_24h"),
        rolling.std().add_suffix("_std_24h"),
        (numeric - numeric.shift(case2.LAG_HOURS - 1)).add_suffix("_delta_24h"),
        moment_rolling.skew().add_suffix("_skew_24h"),
        moment_rolling.kurt().add_suffix("_kurt_24h"),
    ]

    threshold_parts = []
    for source_col, (feature_name, operator, threshold) in case2.THRESHOLD_COUNT_SPECS.items():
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
            .rolling(window=case2.LAG_HOURS, min_periods=1)
            .sum()
            .rename(feature_name)
        )

    if threshold_parts:
        parts.append(pd.concat(threshold_parts, axis=1))

    return pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan)


_case2_build_row_feature_frames = case2.build_row_feature_frames


def build_row_feature_frames(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train_row_frame, validation_row_frame, metadata = _case2_build_row_feature_frames(
        train_df,
        validation_df,
    )
    metadata.update(
        {
            "moment_feature_scope": "numeric_dynamic_only",
            "moment_min_periods": MOMENT_MIN_PERIODS,
            "categorical_moments": False,
            "base_design_doc": (
                "codex_md/XGBoost_tgt_fut_rg_clinical_모델_설계_case2.md"
            ),
            "base_training_script": "train_xgboost_tgt_fut_rg_clinical_case2.py",
            "case3_design_doc": (
                "codex_md/xgboost_case3_numeric_moments_pipeline_design.md"
            ),
        }
    )
    return train_row_frame, validation_row_frame, metadata


def configure_case3() -> None:
    case2.CASE_NAME = "case3_numeric_moments"
    case2.CASE_DESCRIPTION = (
        "Rolling masking + 24h representative summary features "
        "+ numeric skew/kurt moments"
    )
    case2.SUMMARY_STATS = (
        "last",
        "mean_24h",
        "min_24h",
        "max_24h",
        "std_24h",
        "delta_24h",
        "skew_24h",
        "kurt_24h",
    )
    case2.OUTPUT_DIR = Path(
        "outputs/outputs_xgboost_tgt_fut_rg_clinical_case3_numeric_moments"
    )
    case2.build_summary_feature_frame = build_summary_feature_frame
    case2.build_row_feature_frames = build_row_feature_frames


def main() -> None:
    configure_case3()
    case2.main()


if __name__ == "__main__":
    main()
