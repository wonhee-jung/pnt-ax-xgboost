#!/usr/bin/env python3
"""
Count v17 death-label positives and export stay-level sample CSVs.

Default behavior:
1. Count row-level positives for tgt_fut_death and tgt_unexp_death
   in sample/v17/train and sample/v17/validation.
2. Count stay-level positives where a stay is positive if any row has label 1.
3. Export rows where both labels are 1.
4. Select 100 stay_id samples from the both-positive pool and write
   one CSV per stay_id containing the full stay rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


TRAIN_DIR = Path("sample/v17/train")
VALIDATION_DIR = Path("sample/v17/validation")
CSV_PATTERN = "v17_part_*.csv"
GROUP_COL = "stay_id"
TARGET_COLS = ("tgt_fut_death", "tgt_unexp_death")
EXPORT_MODE = "both_positive"
EXPORT_SAMPLE_COUNT = 100
SAMPLE_SEED = 42
OUTPUT_DIR = Path("outputs/v17_death_label_audit")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Count tgt_fut_death/tgt_unexp_death positives in sample/v17 train/validation "
            "and export stay-level sample CSVs."
        )
    )
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--csv-pattern", default=CSV_PATTERN)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--export-mode",
        choices=["both_positive", "tgt_fut_death", "tgt_unexp_death", "either_positive"],
        default=EXPORT_MODE,
        help=(
            "Stay selection rule for per-stay CSV export. "
            "Default exports stays that contain at least one row with both labels = 1."
        ),
    )
    parser.add_argument("--sample-count", type=int, default=EXPORT_SAMPLE_COUNT)
    parser.add_argument("--sample-seed", type=int, default=SAMPLE_SEED)
    return parser.parse_args()


def list_csv_files(data_dir: Path, csv_pattern: str) -> list[Path]:
    files = sorted(data_dir.glob(csv_pattern))
    if not files:
        raise FileNotFoundError(f"No CSV files found: {data_dir}/{csv_pattern}")
    return files


def validate_columns(df: pd.DataFrame, csv_path: Path) -> None:
    required = {GROUP_COL, *TARGET_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")


def empty_split_summary(split_name: str) -> dict:
    return {
        "split": split_name,
        "row_count": 0,
        "row_positive_counts": {target: 0 for target in TARGET_COLS},
        "row_both_positive_count": 0,
        "stay_count": 0,
        "stay_positive_counts": {target: 0 for target in TARGET_COLS},
        "stay_both_positive_count": 0,
    }


# First pass builds row/stay counts and identifies stay_ids to export.
def scan_split(split_name: str, csv_files: list[Path], export_mode: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    split_summary = empty_split_summary(split_name)
    stay_flags: dict[int, dict[str, int]] = {}
    both_positive_frames: list[pd.DataFrame] = []

    for csv_path in csv_files:
        df = pd.read_csv(csv_path, usecols=[GROUP_COL, *TARGET_COLS], low_memory=False)
        validate_columns(df, csv_path)
        df[GROUP_COL] = pd.to_numeric(df[GROUP_COL], errors="coerce").astype("Int64")
        for target in TARGET_COLS:
            df[target] = pd.to_numeric(df[target], errors="coerce").fillna(0).astype(int)

        df = df.dropna(subset=[GROUP_COL]).copy()
        df[GROUP_COL] = df[GROUP_COL].astype(int)
        both_mask = (df[TARGET_COLS[0]] == 1) & (df[TARGET_COLS[1]] == 1)

        split_summary["row_count"] += int(len(df))
        split_summary["row_both_positive_count"] += int(both_mask.sum())
        for target in TARGET_COLS:
            split_summary["row_positive_counts"][target] += int((df[target] == 1).sum())

        grouped = df.groupby(GROUP_COL, sort=False)[list(TARGET_COLS)].max()
        grouped["both_positive"] = (
            (grouped[TARGET_COLS[0]] == 1) & (grouped[TARGET_COLS[1]] == 1)
        ).astype(int)

        for stay_id, row in grouped.iterrows():
            flags = stay_flags.setdefault(
                int(stay_id),
                {
                    TARGET_COLS[0]: 0,
                    TARGET_COLS[1]: 0,
                    "both_positive": 0,
                },
            )
            for key in [*TARGET_COLS, "both_positive"]:
                flags[key] = max(flags[key], int(row[key]))

        if both_mask.any():
            matched = df.loc[both_mask, [GROUP_COL, *TARGET_COLS]].copy()
            matched["source_split"] = split_name
            matched["source_file"] = csv_path.name
            both_positive_frames.append(matched)

    split_summary["stay_count"] = len(stay_flags)
    split_summary["stay_positive_counts"] = {
        target: int(sum(flags[target] for flags in stay_flags.values()))
        for target in TARGET_COLS
    }
    split_summary["stay_both_positive_count"] = int(
        sum(flags["both_positive"] for flags in stay_flags.values())
    )

    stay_flag_df = (
        pd.DataFrame.from_dict(stay_flags, orient="index")
        .rename_axis(GROUP_COL)
        .reset_index()
        .sort_values(GROUP_COL, kind="mergesort")
    )
    both_positive_df = (
        pd.concat(both_positive_frames, ignore_index=True)
        if both_positive_frames
        else pd.DataFrame(columns=[GROUP_COL, *TARGET_COLS, "source_split", "source_file"])
    )
    export_candidates = build_export_candidates(stay_flag_df, split_name, export_mode)
    return split_summary, export_candidates, both_positive_df


def build_export_candidates(
    stay_flag_df: pd.DataFrame,
    split_name: str,
    export_mode: str,
) -> pd.DataFrame:
    if stay_flag_df.empty:
        return pd.DataFrame(columns=["split", GROUP_COL, *TARGET_COLS, "both_positive"])
    if export_mode == "both_positive":
        mask = stay_flag_df["both_positive"] == 1
    elif export_mode == "tgt_fut_death":
        mask = stay_flag_df[TARGET_COLS[0]] == 1
    elif export_mode == "tgt_unexp_death":
        mask = stay_flag_df[TARGET_COLS[1]] == 1
    elif export_mode == "either_positive":
        mask = (stay_flag_df[TARGET_COLS[0]] == 1) | (stay_flag_df[TARGET_COLS[1]] == 1)
    else:
        raise ValueError(f"Unsupported export_mode: {export_mode}")
    export_df = stay_flag_df.loc[mask, [GROUP_COL, *TARGET_COLS, "both_positive"]].copy()
    export_df.insert(0, "split", split_name)
    return export_df.sort_values(GROUP_COL, kind="mergesort").reset_index(drop=True)


def select_sample_stays(candidate_df: pd.DataFrame, sample_count: int, sample_seed: int) -> pd.DataFrame:
    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")
    if candidate_df.empty:
        return candidate_df.copy()
    sample_n = min(sample_count, len(candidate_df))
    sampled = candidate_df.sample(n=sample_n, random_state=sample_seed, replace=False)
    return sampled.sort_values(["split", GROUP_COL], kind="mergesort").reset_index(drop=True)


# Second pass writes full rows for selected stay_id values.
def export_sample_csvs(
    *,
    split_name: str,
    csv_files: list[Path],
    selected_stays: set[int],
    output_dir: Path,
) -> list[dict]:
    export_dir = output_dir / "per_stay_samples" / split_name
    export_dir.mkdir(parents=True, exist_ok=True)
    export_records: list[dict] = []

    for csv_path in csv_files:
        df = pd.read_csv(csv_path, low_memory=False)
        validate_columns(df, csv_path)
        df[GROUP_COL] = pd.to_numeric(df[GROUP_COL], errors="coerce").astype("Int64")
        df = df.dropna(subset=[GROUP_COL]).copy()
        df[GROUP_COL] = df[GROUP_COL].astype(int)

        matched = df[df[GROUP_COL].isin(selected_stays)].copy()
        if matched.empty:
            continue

        matched["__both_positive_row__"] = (
            (pd.to_numeric(matched[TARGET_COLS[0]], errors="coerce").fillna(0).astype(int) == 1)
            & (pd.to_numeric(matched[TARGET_COLS[1]], errors="coerce").fillna(0).astype(int) == 1)
        ).astype(int)

        for stay_id, stay_df in matched.groupby(GROUP_COL, sort=False):
            output_path = export_dir / f"stay_{stay_id}.csv"
            stay_df.drop(columns="__both_positive_row__").to_csv(output_path, index=False)
            export_records.append(
                {
                    "split": split_name,
                    GROUP_COL: int(stay_id),
                    "row_count": int(len(stay_df)),
                    "tgt_fut_death_positive_rows": int(
                        (pd.to_numeric(stay_df[TARGET_COLS[0]], errors="coerce").fillna(0).astype(int) == 1).sum()
                    ),
                    "tgt_unexp_death_positive_rows": int(
                        (pd.to_numeric(stay_df[TARGET_COLS[1]], errors="coerce").fillna(0).astype(int) == 1).sum()
                    ),
                    "both_positive_rows": int(stay_df["__both_positive_row__"].sum()),
                    "source_file": csv_path.name,
                    "output_csv": str(output_path),
                }
            )
    return export_records


def print_summary(summary: dict) -> None:
    print(f"[{summary['split']}]")
    print(f"rows: {summary['row_count']}")
    for target in TARGET_COLS:
        print(f"row positives {target}: {summary['row_positive_counts'][target]}")
    print(f"row positives both labels=1: {summary['row_both_positive_count']}")
    print(f"stays: {summary['stay_count']}")
    for target in TARGET_COLS:
        print(f"stay positives {target}: {summary['stay_positive_counts'][target]}")
    print(f"stay positives both labels=1: {summary['stay_both_positive_count']}")
    print()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split_dirs = {
        "train": args.train_dir,
        "validation": args.validation_dir,
    }

    split_summaries: list[dict] = []
    split_export_candidates: list[pd.DataFrame] = []
    all_both_positive_frames: list[pd.DataFrame] = []

    for split_name, split_dir in split_dirs.items():
        csv_files = list_csv_files(split_dir, args.csv_pattern)
        summary, export_candidates, both_positive_df = scan_split(
            split_name=split_name,
            csv_files=csv_files,
            export_mode=args.export_mode,
        )
        split_summaries.append(summary)
        split_export_candidates.append(export_candidates)
        all_both_positive_frames.append(both_positive_df)
        print_summary(summary)

    summary_path = args.output_dir / "death_label_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "group_col": GROUP_COL,
                "target_cols": list(TARGET_COLS),
                "export_mode": args.export_mode,
                "sample_count": args.sample_count,
                "sample_seed": args.sample_seed,
                "splits": split_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    both_positive_rows = pd.concat(all_both_positive_frames, ignore_index=True)
    both_positive_rows.to_csv(
        args.output_dir / "both_positive_rows_train_validation.csv",
        index=False,
    )

    selected_candidates = select_sample_stays(
        pd.concat(split_export_candidates, ignore_index=True),
        sample_count=args.sample_count,
        sample_seed=args.sample_seed,
    )
    selected_candidates.to_csv(args.output_dir / "selected_stay_candidates.csv", index=False)

    export_manifest_rows: list[dict] = []
    for split_name, split_dir in split_dirs.items():
        selected_stays = set(
            selected_candidates.loc[selected_candidates["split"] == split_name, GROUP_COL]
            .astype(int)
            .tolist()
        )
        print(
            f"{split_name} exported stays: {len(selected_stays)} "
            f"(mode={args.export_mode}, requested_total={args.sample_count})"
        )
        csv_files = list_csv_files(split_dir, args.csv_pattern)
        export_manifest_rows.extend(
            export_sample_csvs(
                split_name=split_name,
                csv_files=csv_files,
                selected_stays=set(selected_stays),
                output_dir=args.output_dir,
            )
        )

    export_manifest = pd.DataFrame(export_manifest_rows).sort_values(["split", GROUP_COL], kind="mergesort")
    export_manifest.to_csv(args.output_dir / "per_stay_sample_manifest.csv", index=False)
    print(f"summary saved to: {summary_path}")
    print(f"sample manifest saved to: {args.output_dir / 'per_stay_sample_manifest.csv'}")


if __name__ == "__main__":
    main()
