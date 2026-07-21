#!/usr/bin/env python3
"""Compare the column schemas of the v16 and v17 CSV files.

The script reads only CSV headers, so it does not load the large data files.
    It reports column counts, common/missing/extra columns, all order differences,
duplicate column names, and can optionally save the result as JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


# 1. Experiment/input constants and validation guards
DEFAULT_V16_PATH = Path("icu_training_data_v16_nopostdeath.csv")
DEFAULT_V17_PATH = Path("v17_part_001.csv")


# Read only the first CSV record, which is the header row.
def read_csv_header(csv_path: Path) -> list[str]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    if not csv_path.is_file():
        raise ValueError(f"CSV path is not a file: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        try:
            header = next(csv.reader(handle))
        except StopIteration as exc:
            raise ValueError(f"CSV file is empty: {csv_path}") from exc

    header = [column.strip() for column in header]
    if any(not column for column in header):
        raise ValueError(f"Blank column name found in: {csv_path}")
    return header


# Find the first positions where the two ordered header lists differ.
def find_order_differences(
    v16_columns: list[str],
    v17_columns: list[str],
) -> list[dict[str, Any]]:
    differences = []
    for index in range(max(len(v16_columns), len(v17_columns))):
        v16_column = v16_columns[index] if index < len(v16_columns) else None
        v17_column = v17_columns[index] if index < len(v17_columns) else None
        if v16_column != v17_column:
            differences.append(
                {
                    "zero_based_index": index,
                    "one_based_position": index + 1,
                    "v16": v16_column,
                    "v17": v17_column,
                }
            )
    return differences


# Build a JSON-serializable schema comparison result.
def compare_columns(v16_path: Path, v17_path: Path) -> dict[str, Any]:
    v16_columns = read_csv_header(v16_path)
    v17_columns = read_csv_header(v17_path)
    v16_set = set(v16_columns)
    v17_set = set(v17_columns)

    return {
        "v16_file": str(v16_path),
        "v17_file": str(v17_path),
        "v16_column_count": len(v16_columns),
        "v17_column_count": len(v17_columns),
        "common_column_count": len(v16_set & v17_set),
        "same_column_set": v16_set == v17_set,
        "same_column_order": v16_columns == v17_columns,
        "v16_only_columns": sorted(v16_set - v17_set),
        "v17_only_columns": sorted(v17_set - v16_set),
        "duplicate_v16_columns": sorted(
            column for column, count in Counter(v16_columns).items() if count > 1
        ),
        "duplicate_v17_columns": sorted(
            column for column, count in Counter(v17_columns).items() if count > 1
        ),
        "order_differences": find_order_differences(v16_columns, v17_columns),
        "v16_columns_in_order": v16_columns,
        "v17_columns_in_order": v17_columns,
    }


# Print the key schema differences in a review-friendly format.
def print_result(result: dict[str, Any]) -> None:
    print(f"v16: {result['v16_file']} ({result['v16_column_count']} columns)")
    print(f"v17: {result['v17_file']} ({result['v17_column_count']} columns)")
    print(f"공통 컬럼: {result['common_column_count']}")
    print(f"컬럼 집합 일치: {'예' if result['same_column_set'] else '아니오'}")
    print(f"컬럼 순서 일치: {'예' if result['same_column_order'] else '아니오'}")
    print(f"v16에만 존재 ({len(result['v16_only_columns'])}): {', '.join(result['v16_only_columns']) or '-'}")
    print(f"v17에만 존재 ({len(result['v17_only_columns'])}): {', '.join(result['v17_only_columns']) or '-'}")

    if result["duplicate_v16_columns"] or result["duplicate_v17_columns"]:
        print(f"중복 컬럼(v16): {', '.join(result['duplicate_v16_columns']) or '-'}")
        print(f"중복 컬럼(v17): {', '.join(result['duplicate_v17_columns']) or '-'}")

    if result["order_differences"]:
        print(f"전체 순서 차이 ({len(result['order_differences'])}개):")
        for difference in result["order_differences"]:
            print(
                f"  위치 {difference['one_based_position']}: "
                f"v16={difference['v16']!r}, v17={difference['v17']!r}"
            )


# Parse short command-line overrides while keeping normal execution simple.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v16", type=Path, default=DEFAULT_V16_PATH)
    parser.add_argument("--v17", type=Path, default=DEFAULT_V17_PATH)
    parser.add_argument("--output-json", type=Path, default=None, help="Save comparison result as JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = compare_columns(args.v16, args.v17)
    print_result(result)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"JSON 저장: {args.output_json}")


if __name__ == "__main__":
    main()
