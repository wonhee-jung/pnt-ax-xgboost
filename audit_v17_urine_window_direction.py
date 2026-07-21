#!/usr/bin/env python3
"""
Audit whether urine_ml_kg_hr_6h / 12h / 24h behave like end-anchored or
start-anchored rolling windows on extracted per-stay sample CSVs.

Key idea:
- If windows are end-anchored on hourly rows,
  urine_12h(t) ~= (urine_6h(t) + urine_6h(t-6)) / 2
  urine_24h(t) ~= (urine_12h(t) + urine_12h(t-12)) / 2
- If windows are start-anchored,
  urine_12h(t) ~= (urine_6h(t) + urine_6h(t+6)) / 2
  urine_24h(t) ~= (urine_12h(t) + urine_12h(t+12)) / 2

This avoids needing raw outputevents while still testing the implied direction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_DIR = Path("outputs/v17_death_label_audit_run2/per_stay_samples")
OUTPUT_DIR = Path("outputs/v17_urine_window_direction_audit")
CSV_GLOB = "*/stay_*.csv"
TIME_COL = "window_end"
GROUP_COL = "stay_id"

U6_COL = "urine_ml_kg_hr_6h"
U12_COL = "urine_ml_kg_hr_12h"
U24_COL = "urine_ml_kg_hr_24h"


def parse_args() -> argparse.Namespace:
    # Parse input/output locations for the urine window-direction audit.
    parser = argparse.ArgumentParser(
        description="Compare start-anchor vs end-anchor hypotheses for urine 6h/12h/24h features."
    )
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv-glob", default=CSV_GLOB)
    return parser.parse_args()


def list_sample_files(input_dir: Path, csv_glob: str) -> list[Path]:
    # Collect previously extracted per-stay sample CSVs.
    files = sorted(input_dir.glob(csv_glob))
    if not files:
        raise FileNotFoundError(f"No sample CSV files found: {input_dir}/{csv_glob}")
    return files


def evaluate_candidate(observed: pd.Series, candidate: pd.Series) -> dict[str, float]:
    # Score one algebraic candidate against the stored urine feature column.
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
    # Compare end-anchor vs start-anchor identities inside one stay trajectory.
    df = pd.read_csv(csv_path, low_memory=False)
    required_cols = {GROUP_COL, TIME_COL, U6_COL, U12_COL, U24_COL}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    # Sort by time so row shifts correspond to actual temporal shifts.
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)

    # Confirm whether the sampled stay is effectively on an hourly grid.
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

    u6 = pd.to_numeric(df[U6_COL], errors="coerce")
    u12 = pd.to_numeric(df[U12_COL], errors="coerce")
    u24 = pd.to_numeric(df[U24_COL], errors="coerce")

    # End-anchor identities use earlier blocks.
    end_u12_from_u6 = (u6 + u6.shift(6)) / 2.0
    end_u24_from_u12 = (u12 + u12.shift(12)) / 2.0
    end_u24_from_u6 = (u6 + u6.shift(6) + u6.shift(12) + u6.shift(18)) / 4.0

    # Start-anchor identities use future blocks.
    start_u12_from_u6 = (u6 + u6.shift(-6)) / 2.0
    start_u24_from_u12 = (u12 + u12.shift(-12)) / 2.0
    start_u24_from_u6 = (u6 + u6.shift(-6) + u6.shift(-12) + u6.shift(-18)) / 4.0

    candidate_specs = [
        ("urine_12h", "end_anchor_from_6h", u12, end_u12_from_u6),
        ("urine_12h", "start_anchor_from_6h", u12, start_u12_from_u6),
        ("urine_24h", "end_anchor_from_12h", u24, end_u24_from_u12),
        ("urine_24h", "start_anchor_from_12h", u24, start_u24_from_u12),
        ("urine_24h", "end_anchor_from_6h_blocks", u24, end_u24_from_u6),
        ("urine_24h", "start_anchor_from_6h_blocks", u24, start_u24_from_u6),
    ]

    summary_rows: list[dict[str, object]] = []
    for target_name, candidate_name, observed, candidate in candidate_specs:
        summary_rows.append(
            {
                "sample_file": str(csv_path),
                "stay_id": int(df[GROUP_COL].iloc[0]),
                "target_name": target_name,
                "candidate_name": candidate_name,
                **evaluate_candidate(observed, candidate),
            }
        )

    # Save row-level candidate columns for manual inspection when needed.
    detailed_df = pd.DataFrame(
        {
            GROUP_COL: df[GROUP_COL],
            TIME_COL: df[TIME_COL],
            U6_COL: u6,
            U12_COL: u12,
            U24_COL: u24,
            "end_u12_from_u6": end_u12_from_u6,
            "start_u12_from_u6": start_u12_from_u6,
            "end_u24_from_u12": end_u24_from_u12,
            "start_u24_from_u12": start_u24_from_u12,
            "end_u24_from_u6": end_u24_from_u6,
            "start_u24_from_u6": start_u24_from_u6,
        }
    )
    return detailed_df, summary_rows, gap_summary


def main() -> None:
    # Run the anchor-direction audit on every extracted stay sample.
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sample_files = list_sample_files(args.input_dir, args.csv_glob)
    all_summary_rows: list[dict[str, object]] = []
    all_gap_rows: list[dict[str, object]] = []

    for csv_path in sample_files:
        # Analyze one stay and persist its row-level comparison table.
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

    # Build an aggregate ranking of the anchor-direction hypotheses.
    global_ranking = (
        summary_df.groupby(["target_name", "candidate_name"], as_index=False)
        .agg(
            sample_count=("sample_file", "nunique"),
            matched_rows=("matched_rows", "sum"),
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            max_abs_error=("max_abs_error", "max"),
            mean_exact_match_ratio=("exact_match_ratio_1e-9", "mean"),
        )
        .sort_values(
            ["target_name", "mean_mae", "mean_rmse", "max_abs_error", "candidate_name"],
            kind="mergesort",
        )
    )
    global_ranking.to_csv(args.output_dir / "global_candidate_ranking.csv", index=False)

    # Pick the best candidate per sample and target for easy scanning.
    best_by_sample = (
        summary_df.sort_values(
            ["sample_file", "target_name", "mae", "rmse", "max_abs_error", "candidate_name"],
            kind="mergesort",
        )
        .groupby(["sample_file", "target_name"], as_index=False)
        .head(1)
    )
    best_by_sample.to_csv(args.output_dir / "best_candidate_by_sample.csv", index=False)

    run_metadata = {
        "input_dir": str(args.input_dir),
        "sample_file_count": len(sample_files),
        "assumption": (
            "Rows are expected to be 1-hour spaced. Algebraic overlap identities are used "
            "instead of raw outputevents."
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
