#!/usr/bin/env python3
"""Sample stays from two ICU CSV files and report columns containing missing values.

Each input file is sampled independently. By default, only the first 100,000
rows of each file are read; the full CSV is never rescanned.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd


# 1. Experiment/input constants and validation guards
DEFAULT_V16_PATH = Path("icu_training_data_v16_nopostdeath.csv")
DEFAULT_V17_PATH = Path("v17_part_001.csv")
DEFAULT_SAMPLE_SIZE = 5
DEFAULT_RANDOM_SEED = 42
DEFAULT_MAX_ROWS = 100_000
DEFAULT_OUTPUT_JSON = Path("outputs/sample_stay_missing_columns.json")
DEFAULT_OUTPUT_CSV = Path("outputs/sample_stay_missing_columns.csv")
STAY_ID_COLUMN = "stay_id"


# Validate that the input exists and contains a stay identifier.
def read_header(csv_path: Path) -> list[str]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), None)
    if not header:
        raise ValueError(f"CSV file is empty: {csv_path}")
    if STAY_ID_COLUMN not in header:
        raise ValueError(f"{STAY_ID_COLUMN!r} is missing from {csv_path}")
    return header


# Normalize stay IDs so the sampling and filtering passes use the same values.
def normalize_stay_ids(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


# Uniformly sample unique stay IDs from the already loaded subset.
def sample_stay_ids_from_frame(
    frame: pd.DataFrame,
    sample_size: int,
    seed: int,
) -> list[str]:
    unique_ids = sorted(
        str(value)
        for value in normalize_stay_ids(frame[STAY_ID_COLUMN]).dropna().unique()
    )
    if len(unique_ids) < sample_size:
        raise ValueError(
            f"The sampled rows have only {len(unique_ids)} unique non-null stay_id values; "
            f"cannot sample {sample_size}."
        )
    return sorted(random.Random(seed).sample(unique_ids, sample_size))


# Extract per-stay missing-column counts from the already loaded subset.
def collect_missing_columns_from_frame(
    frame: pd.DataFrame,
    selected_stay_ids: list[str],
) -> tuple[list[dict[str, Any]], int]:
    selected = set(selected_stay_ids)
    header = frame.columns.tolist()
    missing_counts = {
        stay_id: {column: 0 for column in header if column != STAY_ID_COLUMN}
        for stay_id in selected_stay_ids
    }
    row_counts = {stay_id: 0 for stay_id in selected_stay_ids}

    normalized_ids = normalize_stay_ids(frame[STAY_ID_COLUMN])
    selected_rows = frame.loc[normalized_ids.isin(selected)].copy()
    selected_normalized_ids = normalized_ids.loc[selected_rows.index]

    for stay_id, row_index in selected_normalized_ids.groupby(selected_normalized_ids).groups.items():
        stay_id = str(stay_id)
        stay_rows = selected_rows.loc[row_index]
        row_counts[stay_id] += len(stay_rows)
        null_counts = stay_rows.drop(columns=[STAY_ID_COLUMN]).isna().sum()
        for column, count in null_counts.items():
            missing_counts[stay_id][column] += int(count)

    rows = []
    for stay_id in selected_stay_ids:
        columns_with_missing = {
            column: count
            for column, count in missing_counts[stay_id].items()
            if count > 0
        }
        rows.append(
            {
                "stay_id": stay_id,
                "row_count": row_counts[stay_id],
                "missing_column_count": len(columns_with_missing),
                "missing_columns": sorted(columns_with_missing),
                "missing_counts": dict(sorted(columns_with_missing.items())),
            }
        )
    return rows, sum(row_counts.values())


# Build the complete JSON-serializable report for both input files.
def build_report(
    input_files: list[Path],
    sample_size: int,
    seed: int,
    max_rows: int,
) -> dict[str, Any]:
    file_reports = []
    for file_index, csv_path in enumerate(input_files):
        header = read_header(csv_path)
        frame = pd.read_csv(
            csv_path,
            nrows=max_rows,
            usecols=header,
            low_memory=False,
        )
        selected_ids = sample_stay_ids_from_frame(
            frame,
            sample_size=sample_size,
            seed=seed + file_index,
        )
        stay_reports, selected_row_count = collect_missing_columns_from_frame(
            frame,
            selected_stay_ids=selected_ids,
        )
        file_reports.append(
            {
                "file": str(csv_path),
                "sample_seed": seed + file_index,
                "rows_read": len(frame),
                "sampled_stay_ids": selected_ids,
                "selected_row_count": selected_row_count,
                "stays": stay_reports,
            }
        )

    return {
        "sample_size": sample_size,
        "random_seed": seed,
        "max_rows_per_file": max_rows,
        "files": file_reports,
    }


# Print a compact summary while retaining full details in the JSON/CSV files.
def print_report(report: dict[str, Any]) -> None:
    for file_report in report["files"]:
        print(f"\n파일: {file_report['file']}")
        print(f"추출 stay_id: {', '.join(file_report['sampled_stay_ids'])}")
        for stay_report in file_report["stays"]:
            columns = stay_report["missing_columns"]
            print(
                f"  stay_id={stay_report['stay_id']}, "
                f"rows={stay_report['row_count']}, "
                f"결측 컬럼={stay_report['missing_column_count']}"
            )
            print(f"    {', '.join(columns) if columns else '-'}")


# Flatten the report into one row per file/stay/missing-column for filtering.
def write_flat_csv(report: dict[str, Any], output_path: Path) -> None:
    output_rows = []
    for file_report in report["files"]:
        for stay_report in file_report["stays"]:
            for column, missing_count in stay_report["missing_counts"].items():
                output_rows.append(
                    {
                        "file": file_report["file"],
                        "stay_id": stay_report["stay_id"],
                        "row_count": stay_report["row_count"],
                        "column": column,
                        "missing_count": missing_count,
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        output_rows,
        columns=["file", "stay_id", "row_count", "column", "missing_count"],
    ).to_csv(output_path, index=False)


# Keep normal execution short; paths and sampling defaults remain in code constants.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v16", type=Path, default=DEFAULT_V16_PATH)
    parser.add_argument("--v17", type=Path, default=DEFAULT_V17_PATH)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_MAX_ROWS,
        help="Read only this many rows from the beginning of each CSV",
    )
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sample_size <= 0 or args.max_rows <= 0:
        raise ValueError("--sample-size and --max-rows must be positive")

    report = build_report(
        [args.v16, args.v17],
        sample_size=args.sample_size,
        seed=args.seed,
        max_rows=args.max_rows,
    )
    print_report(report)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_flat_csv(report, args.output_csv)
    print(f"JSON 저장: {args.output_json}")
    print(f"CSV 저장: {args.output_csv}")


if __name__ == "__main__":
    main()
