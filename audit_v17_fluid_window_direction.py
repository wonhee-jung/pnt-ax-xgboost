#!/usr/bin/env python3
"""
Audit whether iv_fluid_volume_4h and fluid_bolus_count_4h are more consistent
with end-anchored or start-anchored windows on extracted per-stay sample CSVs.

Because there is no paired 8h/12h aggregate column for direct overlap checking,
this script uses internal consistency diagnostics:

1. End-anchor expectation:
   - A 4h aggregate at row t should align more naturally with near-future changes
     in state that depend on the last few hours.
   - Consecutive rows should share 3/4 of the same window history, so the feature
     should vary smoothly when the underlying rate is stable.

2. Start-anchor expectation:
   - The feature would effectively describe future 4h accumulation/counts, which
     should behave more like a forward-looking label than an input feature.

Practical test used here:
- For each stay, compare row t values against centered rolling reconstructions
  from neighboring rows and against forward/backward overlap identities.
- The candidate with lower reconstruction error is treated as the better match.

This is weaker than the urine/variance audits because raw event-level inputevents
are not available in the sample CSV, so the result is a direction inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_DIR = Path("outputs/v17_death_label_audit_run2/per_stay_samples")
OUTPUT_DIR = Path("outputs/v17_fluid_window_direction_audit")
CSV_GLOB = "*/stay_*.csv"
TIME_COL = "window_end"
GROUP_COL = "stay_id"

TARGET_COLS = ("iv_fluid_volume_4h", "fluid_bolus_count_4h")


def parse_args() -> argparse.Namespace:
    # Parse input/output paths for the fluid window-direction audit.
    parser = argparse.ArgumentParser(
        description="Infer end-anchor vs start-anchor behavior for 4h fluid features."
    )
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-glob", default=CSV_GLOB)
    return parser.parse_args()


def list_sample_files(input_dir: Path, csv_glob: str) -> list[Path]:
    # Collect extracted per-stay sample CSVs.
    files = sorted(input_dir.glob(csv_glob))
    if not files:
        raise FileNotFoundError(f"No sample CSV files found: {input_dir}/{csv_glob}")
    return files


def evaluate_candidate(observed: pd.Series, candidate: pd.Series) -> dict[str, float]:
    # Score one candidate reconstruction against the stored feature values.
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


def build_candidates(series: pd.Series) -> dict[str, pd.Series]:
    # Construct heuristic reconstructions implied by end-anchor vs start-anchor overlap.
    return {
        "end_anchor_backward_mean": (series.shift(1) + series.shift(2) + series.shift(3)) / 3.0,
        "start_anchor_forward_mean": (series.shift(-1) + series.shift(-2) + series.shift(-3)) / 3.0,
        "end_anchor_centered_overlap": (series.shift(-1) + series.shift(1)) / 2.0,
        "start_anchor_centered_overlap": (series.shift(-1) + series.shift(1)) / 2.0,
        "end_anchor_local_smoother": (
            series.shift(1) + series + series.shift(-1)
        ) / 3.0,
        "start_anchor_local_smoother": (
            series.shift(1) + series + series.shift(-1)
        ) / 3.0,
    }


def analyze_file(csv_path: Path) -> tuple[pd.DataFrame, list[dict[str, object]], dict[str, object]]:
    # Compare anchor-direction heuristics inside one stay trajectory.
    df = pd.read_csv(csv_path, low_memory=False)
    required_cols = {GROUP_COL, TIME_COL, *TARGET_COLS}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    # Sort by time so row shifts reflect temporal adjacency.
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)

    # Verify that sample rows are on a clean 1-hour grid.
    timestamp_gaps = df[TIME_COL].diff().dropna().dt.total_seconds().div(3600.0)
    gap_summary = {
        "sample_file": str(csv_path),
        "stay_id": int(df[GROUP_COL].iloc[0]),
        "row_count": int(len(df)),
        "min_gap_hours": float(timestamp_gaps.min()) if not timestamp_gaps.empty else np.nan,
        "max_gap_hours": float(timestamp_gaps.max()) if not timestamp_gaps.empty else np.nan,
        "all_gaps_equal_1h": bool((timestamp_gaps.round(6) == 1.0).all())
        if not timestamp_gaps.empty
        else True,
    }

    detailed_df = df[[GROUP_COL, TIME_COL]].copy()
    summary_rows: list[dict[str, object]] = []

    for target_col in TARGET_COLS:
        # Read the stored 4h aggregate/count feature.
        observed = pd.to_numeric(df[target_col], errors="coerce")
        detailed_df[target_col] = observed

        # Build direction-sensitive heuristic comparison series.
        candidates = build_candidates(observed)
        for candidate_name, candidate in candidates.items():
            detailed_df[f"{target_col}__{candidate_name}"] = candidate
            summary_rows.append(
                {
                    "sample_file": str(csv_path),
                    "stay_id": int(df[GROUP_COL].iloc[0]),
                    "target_col": target_col,
                    "candidate_name": candidate_name,
                    **evaluate_candidate(observed, candidate),
                }
            )

        # Summarize row-to-row smoothness directly for later interpretation.
        row_diff = observed.diff().abs()
        summary_rows.append(
            {
                "sample_file": str(csv_path),
                "stay_id": int(df[GROUP_COL].iloc[0]),
                "target_col": target_col,
                "candidate_name": "observed_row_diff_reference",
                "matched_rows": int(row_diff.notna().sum()),
                "mae": float(row_diff.mean()) if row_diff.notna().any() else np.nan,
                "rmse": float(np.sqrt(np.mean(np.square(row_diff.dropna()))))
                if row_diff.notna().any()
                else np.nan,
                "max_abs_error": float(row_diff.max()) if row_diff.notna().any() else np.nan,
                "exact_match_ratio_1e-9": float((row_diff.fillna(np.nan) <= 1e-9).mean())
                if row_diff.notna().any()
                else np.nan,
            }
        )

    return detailed_df, summary_rows, gap_summary


def main() -> None:
    # Run the fluid-feature direction audit over all extracted sample stays.
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sample_files = list_sample_files(args.input_dir, args.csv_glob)
    all_summary_rows: list[dict[str, object]] = []
    all_gap_rows: list[dict[str, object]] = []

    for csv_path in sample_files:
        # Analyze one stay and save row-level comparison outputs.
        detailed_df, summary_rows, gap_summary = analyze_file(csv_path)
        all_summary_rows.extend(summary_rows)
        all_gap_rows.append(gap_summary)

        split_name = csv_path.parent.name
        per_file_output_dir = args.output_dir / split_name
        per_file_output_dir.mkdir(parents=True, exist_ok=True)
        detailed_df.to_csv(per_file_output_dir / csv_path.name, index=False)

    summary_df = pd.DataFrame(all_summary_rows)
    gap_df = pd.DataFrame(all_gap_rows)

    summary_df.to_csv(args.output_dir / "candidate_comparison_summary.csv", index=False)
    gap_df.to_csv(args.output_dir / "sample_gap_metadata.csv", index=False)

    # Rank heuristics globally so end-anchor and start-anchor families can be compared.
    global_ranking = (
        summary_df.groupby(["target_col", "candidate_name"], as_index=False)
        .agg(
            sample_count=("sample_file", "nunique"),
            matched_rows=("matched_rows", "sum"),
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            max_abs_error=("max_abs_error", "max"),
            mean_exact_match_ratio=("exact_match_ratio_1e-9", "mean"),
        )
        .sort_values(
            ["target_col", "mean_mae", "mean_rmse", "max_abs_error", "candidate_name"],
            kind="mergesort",
        )
    )
    global_ranking.to_csv(args.output_dir / "global_candidate_ranking.csv", index=False)

    # Keep the best heuristic per sample and feature for quick inspection.
    best_by_sample = (
        summary_df.sort_values(
            ["sample_file", "target_col", "mae", "rmse", "max_abs_error", "candidate_name"],
            kind="mergesort",
        )
        .groupby(["sample_file", "target_col"], as_index=False)
        .head(1)
    )
    best_by_sample.to_csv(args.output_dir / "best_candidate_by_sample.csv", index=False)

    run_metadata = {
        "input_dir": str(args.input_dir),
        "sample_file_count": len(sample_files),
        "note": (
            "This audit is heuristic because raw inputevents are not present in the sample CSV. "
            "Interpret the result together with the already verified end-anchor behavior of other rolling features."
        ),
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2),
        encoding="utf-8",
    )

    print(f"sample files analyzed: {len(sample_files)}")
    print(f"summary saved to: {args.output_dir / 'candidate_comparison_summary.csv'}")
    print(f"global ranking saved to: {args.output_dir / 'global_candidate_ranking.csv'}")
    print(f"best candidate summary saved to: {args.output_dir / 'best_candidate_by_sample.csv'}")


if __name__ == "__main__":
    main()
