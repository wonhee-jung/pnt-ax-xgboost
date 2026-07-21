#!/usr/bin/env python3
"""
Audit how var_heart_rate_6h / var_map_6h / var_resp_rate_6h / var_spo2_6h
appear to be computed on extracted per-stay sample CSVs.

This script compares multiple candidate definitions:
1. End-anchored 6-row window: rows [t-5, t]
2. Start-anchored 6-row window: rows [t, t+5]

For each direction it computes:
- population variance (ddof=0)
- sample variance (ddof=1)
- population std (ddof=0)
- sample std (ddof=1)

The goal is to see which candidate best matches the existing stored var_*_6h
columns in the CSV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_DIR = Path("outputs/v17_death_label_audit_run2/per_stay_samples")
OUTPUT_DIR = Path("outputs/v17_var6h_direction_audit")
CSV_GLOB = "*/stay_*.csv"
TIME_COL = "window_end"
GROUP_COL = "stay_id"
WINDOW_SIZE = 6
MIN_PERIODS = 2

BASE_TO_VAR_COL = {
    "heart_rate": "var_heart_rate_6h",
    "map_calculated": "var_map_6h",
    "respiratory_rate": "var_resp_rate_6h",
    "spo2": "var_spo2_6h",
}


def parse_args() -> argparse.Namespace:
    # Parse input/output locations for the rolling-variance audit run.
    parser = argparse.ArgumentParser(
        description="Compare candidate 6h rolling variance/std definitions on sample stay CSVs."
    )
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-glob", default=CSV_GLOB)
    return parser.parse_args()


def list_sample_files(input_dir: Path, csv_glob: str) -> list[Path]:
    # Collect per-stay sample CSVs produced by the earlier extraction step.
    files = sorted(input_dir.glob(csv_glob))
    if not files:
        raise FileNotFoundError(f"No sample CSV files found: {input_dir}/{csv_glob}")
    return files


def safe_stat(values: pd.Series, kind: str) -> float:
    # Compute one candidate statistic only when the window has enough observed values.
    valid = values.dropna().astype(float)
    if len(valid) < MIN_PERIODS:
        return np.nan
    if kind == "var_pop":
        return float(np.var(valid.to_numpy(), ddof=0))
    if kind == "var_sample":
        return float(np.var(valid.to_numpy(), ddof=1))
    if kind == "std_pop":
        return float(np.std(valid.to_numpy(), ddof=0))
    if kind == "std_sample":
        return float(np.std(valid.to_numpy(), ddof=1))
    raise ValueError(f"Unsupported stat kind: {kind}")


def compute_anchor_series(series: pd.Series, direction: str, stat_kind: str) -> pd.Series:
    # Recompute the stored feature under one anchoring rule across every row in the stay.
    values = []
    n = len(series)
    for idx in range(n):
        # Case1: treat the current row as the end of the 6-row window.
        if direction == "end_anchor":
            start = max(0, idx - WINDOW_SIZE + 1)
            end = idx + 1
        # Case2: treat the current row as the start of the 6-row window.
        elif direction == "start_anchor":
            start = idx
            end = min(n, idx + WINDOW_SIZE)
        else:
            raise ValueError(f"Unsupported direction: {direction}")
        window = series.iloc[start:end]
        values.append(safe_stat(window, stat_kind))
    return pd.Series(values, index=series.index, dtype="float64")


def evaluate_candidate(observed: pd.Series, candidate: pd.Series) -> dict[str, float]:
    # Score how closely one recomputed candidate matches the stored var_*_6h column.
    mask = observed.notna() & candidate.notna()
    if not mask.any():
        return {
            "matched_rows": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "max_abs_error": np.nan,
            "exact_match_ratio_1e-9": np.nan,
        }
    diff = (observed[mask] - candidate[mask]).abs()
    return {
        "matched_rows": int(mask.sum()),
        "mae": float(diff.mean()),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "max_abs_error": float(diff.max()),
        "exact_match_ratio_1e-9": float((diff <= 1e-9).mean()),
    }


def analyze_file(csv_path: Path) -> tuple[pd.DataFrame, list[dict[str, object]], dict[str, object]]:
    # Compare all candidate definitions against one per-stay sample CSV.
    df = pd.read_csv(csv_path, low_memory=False)
    required_cols = {TIME_COL, GROUP_COL, *BASE_TO_VAR_COL.keys(), *BASE_TO_VAR_COL.values()}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    # Sort by time so rolling windows are evaluated in the actual temporal order.
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)

    direction_summaries: list[dict[str, object]] = []
    detailed_frames = [df[[GROUP_COL, TIME_COL]].copy()]

    # Confirm whether the sampled stay rows are effectively spaced at 1-hour intervals.
    timestamp_gaps = df[TIME_COL].diff().dropna().dt.total_seconds().div(3600.0)
    gap_summary = {
        "row_count": int(len(df)),
        "min_gap_hours": float(timestamp_gaps.min()) if not timestamp_gaps.empty else np.nan,
        "max_gap_hours": float(timestamp_gaps.max()) if not timestamp_gaps.empty else np.nan,
        "all_gaps_equal_1h": bool((timestamp_gaps.round(6) == 1.0).all())
        if not timestamp_gaps.empty
        else True,
    }

    for base_col, var_col in BASE_TO_VAR_COL.items():
        # Read the stored feature column that we want to reverse-engineer.
        observed = pd.to_numeric(df[var_col], errors="coerce")
        detailed_frames.append(pd.DataFrame({var_col: observed}))

        for direction in ("end_anchor", "start_anchor"):
            for stat_kind in ("var_pop", "var_sample", "std_pop", "std_sample"):
                # Materialize one candidate series under a specific direction/statistic pair.
                candidate_col = f"{base_col}__{direction}__{stat_kind}"
                candidate = compute_anchor_series(
                    pd.to_numeric(df[base_col], errors="coerce"),
                    direction=direction,
                    stat_kind=stat_kind,
                )
                detailed_frames.append(pd.DataFrame({candidate_col: candidate}))
                # Summarize the mismatch between stored values and this candidate definition.
                metrics = evaluate_candidate(observed, candidate)
                direction_summaries.append(
                    {
                        "sample_file": str(csv_path),
                        "stay_id": int(df[GROUP_COL].iloc[0]),
                        "base_col": base_col,
                        "stored_col": var_col,
                        "direction": direction,
                        "stat_kind": stat_kind,
                        **metrics,
                    }
                )

    # Pick the best-matching candidate per base variable for this stay.
    detailed_df = pd.concat(detailed_frames, axis=1)
    best_rows = (
        pd.DataFrame(direction_summaries)
        .sort_values(
            ["base_col", "mae", "rmse", "max_abs_error", "stat_kind", "direction"],
            kind="mergesort",
        )
        .groupby("base_col", as_index=False)
        .head(1)
        .to_dict(orient="records")
    )
    return detailed_df, direction_summaries, {"sample_file": str(csv_path), "best_candidates": best_rows, **gap_summary}


def main() -> None:
    # Run the audit over every extracted stay sample and persist both detailed and aggregate outputs.
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sample_files = list_sample_files(args.input_dir, args.csv_glob)
    all_summary_rows: list[dict[str, object]] = []
    all_best_rows: list[dict[str, object]] = []
    file_meta_rows: list[dict[str, object]] = []

    for csv_path in sample_files:
        # Analyze one stay and save its row-level candidate comparison table.
        detailed_df, summary_rows, file_meta = analyze_file(csv_path)
        all_summary_rows.extend(summary_rows)
        file_meta_rows.append(file_meta)
        all_best_rows.extend(file_meta["best_candidates"])

        split_name = csv_path.parent.name
        per_file_output_dir = args.output_dir / split_name
        per_file_output_dir.mkdir(parents=True, exist_ok=True)
        detailed_df.to_csv(per_file_output_dir / csv_path.name, index=False)

    # Build aggregate views for ranking candidate definitions across all sampled stays.
    summary_df = pd.DataFrame(all_summary_rows)
    best_df = pd.DataFrame(all_best_rows)
    file_meta_df = pd.DataFrame(file_meta_rows)

    summary_df.to_csv(args.output_dir / "candidate_comparison_summary.csv", index=False)
    best_df.to_csv(args.output_dir / "best_candidate_by_sample.csv", index=False)
    file_meta_df.to_csv(args.output_dir / "sample_gap_metadata.csv", index=False)

    # Rank candidate definitions globally by average error and exact-match behavior.
    global_best = (
        summary_df.groupby(["base_col", "direction", "stat_kind"], as_index=False)
        .agg(
            sample_count=("sample_file", "nunique"),
            matched_rows=("matched_rows", "sum"),
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            max_abs_error=("max_abs_error", "max"),
            mean_exact_match_ratio=("exact_match_ratio_1e-9", "mean"),
        )
        .sort_values(
            ["base_col", "mean_mae", "mean_rmse", "max_abs_error", "stat_kind", "direction"],
            kind="mergesort",
        )
    )
    global_best.to_csv(args.output_dir / "global_candidate_ranking.csv", index=False)

    # Save lightweight run metadata so the audit assumptions are explicit.
    output_summary = {
        "input_dir": str(args.input_dir),
        "sample_file_count": len(sample_files),
        "window_size_rows": WINDOW_SIZE,
        "min_periods": MIN_PERIODS,
        "interpretation_note": (
            "If std_sample or std_pop matches better than var_sample/var_pop, "
            "the current var_*_6h columns are likely standard deviation despite the var_ name."
        ),
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(output_summary, indent=2),
        encoding="utf-8",
    )

    print(f"sample files analyzed: {len(sample_files)}")
    print(f"summary saved to: {args.output_dir / 'candidate_comparison_summary.csv'}")
    print(f"global ranking saved to: {args.output_dir / 'global_candidate_ranking.csv'}")
    print(f"best candidate summary saved to: {args.output_dir / 'best_candidate_by_sample.csv'}")


if __name__ == "__main__":
    main()
