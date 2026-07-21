#!/usr/bin/env python3
"""
Audit whether v17 tgt_fut_death / tgt_unexp_death labels are consistent with
their documented 6h / 24h definitions.

What this script can verify from the current CSV:
1. Necessary time-window conditions using ref_tte_death.
2. Logical inclusion relation: tgt_fut_death=1 should imply tgt_unexp_death=1.
3. Suspicious palliative/DNR proxy rows using text/code fields available in CSV.

What this script cannot fully reconstruct:
1. The original 9_filter_pass boolean.
2. The exact palliative_filter implementation.

So the audit result distinguishes:
- strict violations: impossible under the documented definition
- proxy exclusions: rows that look palliative/DNR-related from available text
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
CSV_PATTERN = "v17_part_*.csv"
OUTPUT_DIR = Path("outputs/v17_death_definition_audit")

GROUP_COL = "stay_id"
TIME_COL = "window_end"
REF_TTE_DEATH_COL = "ref_tte_death"
FUT_DEATH_COL = "tgt_fut_death"
UNEXP_DEATH_COL = "tgt_unexp_death"
CENSORING_COL = "censoring_type"

FUT_WINDOW_HOURS = 6.0
UNEXP_WINDOW_HOURS = 24.0
SAMPLE_ROWS_PER_ISSUE = 2000

TEXT_PROXY_COLS = (
    "primary_diagnosis_category",
    "primary_diagnosis_label",
    "secondary_diagnosis_1",
    "secondary_diagnosis_2",
    "secondary_diagnosis_3",
    "secondary_diagnosis_4",
    "primary_procedure_label",
    "primary_procedure_category",
    "secondary_procedure_1",
    "secondary_procedure_2",
    "cur_service",
)

PALLIATIVE_PROXY_PATTERN = re.compile(
    r"palliative|comfort\s*care|hospice|dnr|cmo|withdraw|terminal|end\s*of\s*life|z51",
    re.IGNORECASE,
)

REQUIRED_COLS = (
    GROUP_COL,
    TIME_COL,
    REF_TTE_DEATH_COL,
    FUT_DEATH_COL,
    UNEXP_DEATH_COL,
    CENSORING_COL,
    *TEXT_PROXY_COLS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit v17 death labels against documented 6h/24h definitions."
    )
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--csv-pattern", default=CSV_PATTERN)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def list_csv_files(data_dir: Path, csv_pattern: str) -> list[Path]:
    files = sorted(data_dir.glob(csv_pattern))
    if not files:
        raise FileNotFoundError(f"No CSV files found: {data_dir}/{csv_pattern}")
    return files


def empty_issue_counts() -> dict[str, int]:
    return {
        "rows_total": 0,
        "tgt_fut_death_positive_rows": 0,
        "tgt_unexp_death_positive_rows": 0,
        "both_positive_rows": 0,
        "labels_equal_rows": 0,
        "fut_positive_ref_tte_missing": 0,
        "fut_positive_ref_tte_gt_6h": 0,
        "unexp_positive_ref_tte_missing": 0,
        "unexp_positive_ref_tte_gt_24h": 0,
        "fut_positive_unexp_zero": 0,
        "six_to_twentyfour_positive_gap_expected": 0,
        "six_to_twentyfour_equal_positive": 0,
        "proxy_palliative_rows": 0,
        "proxy_palliative_fut_positive": 0,
        "proxy_palliative_unexp_positive": 0,
        "censoring2_fut_zero": 0,
        "censoring2_unexp_zero": 0,
    }


def make_example_store() -> dict[str, list[dict[str, object]]]:
    return {
        "fut_positive_ref_tte_gt_6h": [],
        "unexp_positive_ref_tte_gt_24h": [],
        "fut_positive_unexp_zero": [],
        "six_to_twentyfour_equal_positive": [],
        "proxy_palliative_fut_positive": [],
        "proxy_palliative_unexp_positive": [],
    }


def append_examples(
    store: list[dict[str, object]],
    frame: pd.DataFrame,
    sample_cols: list[str],
) -> None:
    remaining = SAMPLE_ROWS_PER_ISSUE - len(store)
    if remaining <= 0 or frame.empty:
        return
    safe_frame = frame.copy()
    for col in sample_cols:
        if col not in safe_frame.columns:
            safe_frame[col] = ""
    records = safe_frame.loc[:, sample_cols].head(remaining).to_dict(orient="records")
    store.extend(records)


def build_proxy_flags(df: pd.DataFrame) -> pd.Series:
    text_frame = df.reindex(columns=TEXT_PROXY_COLS).fillna("").astype(str)
    flag = pd.Series(False, index=df.index)
    for column in TEXT_PROXY_COLS:
        flag |= text_frame[column].str.contains(PALLIATIVE_PROXY_PATTERN, na=False)
    return flag


def build_proxy_text_subset(df: pd.DataFrame) -> pd.Series:
    text_frame = df.reindex(columns=TEXT_PROXY_COLS).fillna("").astype(str)
    return text_frame.agg(" | ".join, axis=1)


def normalize_chunk(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized[GROUP_COL] = pd.to_numeric(normalized[GROUP_COL], errors="coerce").astype("Int64")
    normalized[REF_TTE_DEATH_COL] = pd.to_numeric(
        normalized[REF_TTE_DEATH_COL], errors="coerce"
    )
    normalized[FUT_DEATH_COL] = pd.to_numeric(
        normalized[FUT_DEATH_COL], errors="coerce"
    ).fillna(0).astype(int)
    normalized[UNEXP_DEATH_COL] = pd.to_numeric(
        normalized[UNEXP_DEATH_COL], errors="coerce"
    ).fillna(0).astype(int)
    normalized[CENSORING_COL] = pd.to_numeric(
        normalized[CENSORING_COL], errors="coerce"
    )
    normalized["proxy_palliative_flag"] = build_proxy_flags(normalized)
    return normalized


def audit_split(split_name: str, csv_files: list[Path], output_dir: Path) -> dict[str, object]:
    issue_counts = empty_issue_counts()
    examples = make_example_store()
    sample_cols = [
        GROUP_COL,
        TIME_COL,
        REF_TTE_DEATH_COL,
        FUT_DEATH_COL,
        UNEXP_DEATH_COL,
        CENSORING_COL,
        "proxy_text",
        "source_file",
    ]

    for csv_path in csv_files:
        chunk = pd.read_csv(csv_path, usecols=list(REQUIRED_COLS), low_memory=False)
        chunk["source_file"] = csv_path.name
        df = normalize_chunk(chunk)

        issue_counts["rows_total"] += int(len(df))
        issue_counts["tgt_fut_death_positive_rows"] += int((df[FUT_DEATH_COL] == 1).sum())
        issue_counts["tgt_unexp_death_positive_rows"] += int((df[UNEXP_DEATH_COL] == 1).sum())
        issue_counts["both_positive_rows"] += int(
            ((df[FUT_DEATH_COL] == 1) & (df[UNEXP_DEATH_COL] == 1)).sum()
        )
        issue_counts["labels_equal_rows"] += int((df[FUT_DEATH_COL] == df[UNEXP_DEATH_COL]).sum())

        fut_positive = df[FUT_DEATH_COL] == 1
        unexp_positive = df[UNEXP_DEATH_COL] == 1
        ref_missing = df[REF_TTE_DEATH_COL].isna()
        ref_gt_6h = df[REF_TTE_DEATH_COL] > FUT_WINDOW_HOURS
        ref_gt_24h = df[REF_TTE_DEATH_COL] > UNEXP_WINDOW_HOURS
        between_6h_24h = (
            df[REF_TTE_DEATH_COL].notna()
            & (df[REF_TTE_DEATH_COL] > FUT_WINDOW_HOURS)
            & (df[REF_TTE_DEATH_COL] <= UNEXP_WINDOW_HOURS)
        )
        proxy_palliative = df["proxy_palliative_flag"]
        censoring2 = df[CENSORING_COL] == 2

        fut_positive_ref_missing_df = df[fut_positive & ref_missing]
        fut_positive_ref_gt_6h_df = df[fut_positive & ref_gt_6h]
        unexp_positive_ref_missing_df = df[unexp_positive & ref_missing]
        unexp_positive_ref_gt_24h_df = df[unexp_positive & ref_gt_24h]
        fut_positive_unexp_zero_df = df[fut_positive & (df[UNEXP_DEATH_COL] == 0)]
        six_to_twentyfour_equal_positive_df = df[
            between_6h_24h & fut_positive & unexp_positive
        ]
        proxy_palliative_fut_positive_df = df[proxy_palliative & fut_positive].copy()
        proxy_palliative_unexp_positive_df = df[proxy_palliative & unexp_positive].copy()

        for proxy_df in (proxy_palliative_fut_positive_df, proxy_palliative_unexp_positive_df):
            if not proxy_df.empty and "proxy_text" not in proxy_df.columns:
                proxy_df.loc[:, "proxy_text"] = build_proxy_text_subset(proxy_df)

        issue_counts["fut_positive_ref_tte_missing"] += int(len(fut_positive_ref_missing_df))
        issue_counts["fut_positive_ref_tte_gt_6h"] += int(len(fut_positive_ref_gt_6h_df))
        issue_counts["unexp_positive_ref_tte_missing"] += int(len(unexp_positive_ref_missing_df))
        issue_counts["unexp_positive_ref_tte_gt_24h"] += int(len(unexp_positive_ref_gt_24h_df))
        issue_counts["fut_positive_unexp_zero"] += int(len(fut_positive_unexp_zero_df))
        issue_counts["six_to_twentyfour_positive_gap_expected"] += int(
            (between_6h_24h & unexp_positive).sum()
        )
        issue_counts["six_to_twentyfour_equal_positive"] += int(
            len(six_to_twentyfour_equal_positive_df)
        )
        issue_counts["proxy_palliative_rows"] += int(proxy_palliative.sum())
        issue_counts["proxy_palliative_fut_positive"] += int(len(proxy_palliative_fut_positive_df))
        issue_counts["proxy_palliative_unexp_positive"] += int(
            len(proxy_palliative_unexp_positive_df)
        )
        issue_counts["censoring2_fut_zero"] += int((censoring2 & (df[FUT_DEATH_COL] == 0)).sum())
        issue_counts["censoring2_unexp_zero"] += int((censoring2 & (df[UNEXP_DEATH_COL] == 0)).sum())

        append_examples(examples["fut_positive_ref_tte_gt_6h"], fut_positive_ref_gt_6h_df, sample_cols)
        append_examples(
            examples["unexp_positive_ref_tte_gt_24h"], unexp_positive_ref_gt_24h_df, sample_cols
        )
        append_examples(examples["fut_positive_unexp_zero"], fut_positive_unexp_zero_df, sample_cols)
        append_examples(
            examples["six_to_twentyfour_equal_positive"],
            six_to_twentyfour_equal_positive_df,
            sample_cols,
        )
        append_examples(
            examples["proxy_palliative_fut_positive"],
            proxy_palliative_fut_positive_df,
            sample_cols,
        )
        append_examples(
            examples["proxy_palliative_unexp_positive"],
            proxy_palliative_unexp_positive_df,
            sample_cols,
        )

    split_output_dir = output_dir / split_name
    split_output_dir.mkdir(parents=True, exist_ok=True)

    for issue_name, records in examples.items():
        pd.DataFrame(records).to_csv(split_output_dir / f"{issue_name}.csv", index=False)

    result = {
        "split": split_name,
        "counts": issue_counts,
        "example_files": {
            issue_name: str(split_output_dir / f"{issue_name}.csv")
            for issue_name in examples
        },
    }
    return result


def build_global_summary(split_results: list[dict[str, object]]) -> dict[str, object]:
    total_counts = empty_issue_counts()
    for split_result in split_results:
        counts = split_result["counts"]
        for key in total_counts:
            total_counts[key] += int(counts[key])

    interpretation = {
        "strict_definition_checks": {
            "tgt_fut_death_requires_ref_tte_death_le_6h": total_counts["fut_positive_ref_tte_gt_6h"] == 0
            and total_counts["fut_positive_ref_tte_missing"] == 0,
            "tgt_unexp_death_requires_ref_tte_death_le_24h": total_counts["unexp_positive_ref_tte_gt_24h"] == 0
            and total_counts["unexp_positive_ref_tte_missing"] == 0,
            "tgt_fut_death_implies_tgt_unexp_death": total_counts["fut_positive_unexp_zero"] == 0,
        },
        "diagnostic_signals": {
            "rows_in_6_to_24h_band_with_unexp_positive": total_counts[
                "six_to_twentyfour_positive_gap_expected"
            ],
            "rows_in_6_to_24h_band_with_both_positive": total_counts[
                "six_to_twentyfour_equal_positive"
            ],
            "proxy_palliative_fut_positive_rows": total_counts["proxy_palliative_fut_positive"],
            "proxy_palliative_unexp_positive_rows": total_counts["proxy_palliative_unexp_positive"],
        },
        "limitation": (
            "The CSV does not expose the original palliative_filter or 9_filter_pass booleans. "
            "Proxy palliative rows are suspicion-only, not definitive filter failures."
        ),
    }
    return {"total_counts": total_counts, "interpretation": interpretation}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split_results = []
    for split_name, split_dir in {
        "train": args.train_dir,
        "validation": args.validation_dir,
    }.items():
        csv_files = list_csv_files(split_dir, args.csv_pattern)
        result = audit_split(split_name, csv_files, args.output_dir)
        split_results.append(result)

    summary = {
        "definition_reference": {
            FUT_DEATH_COL: {
                "window_hours": FUT_WINDOW_HOURS,
                "formula": "1 if ref_tte_death <= 6h AND palliative_filter = PASS",
            },
            UNEXP_DEATH_COL: {
                "window_hours": UNEXP_WINDOW_HOURS,
                "formula": "1 if ref_tte_death <= 24h AND 9_filter_pass = TRUE",
            },
        },
        "splits": split_results,
        "global_summary": build_global_summary(split_results),
    }

    summary_path = args.output_dir / "death_label_definition_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"summary saved to: {summary_path}")
    for split_result in split_results:
        counts = split_result["counts"]
        print(f"[{split_result['split']}]")
        print(f"rows_total: {counts['rows_total']}")
        print(f"tgt_fut_death_positive_rows: {counts['tgt_fut_death_positive_rows']}")
        print(f"tgt_unexp_death_positive_rows: {counts['tgt_unexp_death_positive_rows']}")
        print(f"fut_positive_ref_tte_gt_6h: {counts['fut_positive_ref_tte_gt_6h']}")
        print(f"unexp_positive_ref_tte_gt_24h: {counts['unexp_positive_ref_tte_gt_24h']}")
        print(f"fut_positive_unexp_zero: {counts['fut_positive_unexp_zero']}")
        print(f"six_to_twentyfour_positive_gap_expected: {counts['six_to_twentyfour_positive_gap_expected']}")
        print(f"six_to_twentyfour_equal_positive: {counts['six_to_twentyfour_equal_positive']}")
        print(f"proxy_palliative_fut_positive: {counts['proxy_palliative_fut_positive']}")
        print(f"proxy_palliative_unexp_positive: {counts['proxy_palliative_unexp_positive']}")
        print()


if __name__ == "__main__":
    main()
