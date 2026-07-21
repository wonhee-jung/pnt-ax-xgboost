#!/usr/bin/env python3
'''
Common utilities shared by the XGBoost ICU experiment scripts.
'''

from __future__ import annotations

import argparse
import atexit
import faulthandler
import json
import os
import re
import signal
import sys
import threading
import traceback
import warnings
from contextlib import contextmanager
from datetime import datetime
from enum import IntEnum
from pathlib import Path
from time import perf_counter
from typing import Callable

try:
    import resource
except ImportError:
    resource = None

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from xgboost.callback import TrainingCallback
except ImportError:
    class TrainingCallback:
        pass

try:
    from tqdm.auto import tqdm
except ImportError:
    class _TqdmFallback:
        def __init__(self, iterable=None, total=None, **kwargs) -> None:
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def update(self, n: int = 1) -> None:
            return None

        def close(self) -> None:
            return None

    def tqdm(iterable=None, total=None, **kwargs):
        return _TqdmFallback(iterable=iterable, total=total, **kwargs)

    tqdm.write = print


class TeeStream:
    def __init__(self, stream, log_file) -> None:
        self.stream = stream
        self.log_file = log_file

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", "utf-8")

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.log_file.write(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return self.stream.isatty()


def _rss_mb() -> float | None:
    if resource is None:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = float(usage.ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def _rss_suffix() -> str:
    rss = _rss_mb()
    if rss is None:
        return ""
    return f", max_rss={rss:.1f}MB"


def build_gap_window_binary_target(
    df: pd.DataFrame,
    *,
    ref_tte_col: str,
    lead_hours: float,
    horizon_hours: float,
    target_dtype=np.int8,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    tte = pd.to_numeric(df[ref_tte_col], errors="coerce")
    upper_bound = lead_hours + horizon_hours
    positive = (tte > lead_hours) & (tte <= upper_bound)
    excluded = tte.notna() & (tte >= 0.0) & (tte <= lead_hours)
    keep_mask = (~excluded).to_numpy(dtype=bool)
    y = positive.astype(target_dtype).to_numpy()
    stats = {
        "label_mode": "gap_window_binary",
        "ref_tte_col": ref_tte_col,
        "lead_hours": float(lead_hours),
        "horizon_hours": float(horizon_hours),
        "target_window": f"(t+{lead_hours:g}h, t+{upper_bound:g}h]",
        "excluded_imminent_rows": int(excluded.sum()),
        "kept_rows": int(keep_mask.sum()),
        "positive_rows_before_filter": int(positive.sum()),
        "positive_rows_after_filter": int(positive[keep_mask].sum()),
    }
    return y, keep_mask, stats


class TqdmTrainingCallback(TrainingCallback):
    def __init__(self, total_rounds: int, desc: str) -> None:
        self.total_rounds = total_rounds
        self.desc = desc
        self.progress = None

    def before_training(self, model):
        self.progress = tqdm(total=self.total_rounds, desc=self.desc, unit="round")
        return model

    def after_iteration(self, model, epoch: int, evals_log) -> bool:
        if self.progress is not None:
            self.progress.update(1)
        return False

    def after_training(self, model):
        if self.progress is not None:
            self.progress.close()
            self.progress = None
        return model


def _json_safe_args(args: argparse.Namespace) -> dict:
    safe_args = {}
    for key, value in vars(args).items():
        safe_args[key] = str(value) if isinstance(value, Path) else value
    return safe_args


def setup_run_logging(output_dir: Path, args: argparse.Namespace) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training.log"
    log_file = log_path.open("a", encoding="utf-8", buffering=1)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    original_excepthook = sys.excepthook
    original_threading_excepthook = getattr(threading, "excepthook", None)
    original_signal_handlers = {
        sig: signal.getsignal(sig)
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    sys.stdout = TeeStream(original_stdout, log_file)
    sys.stderr = TeeStream(original_stderr, log_file)

    try:
        faulthandler.enable(file=log_file, all_threads=True)
    except Exception as exc:
        print(f"[log-warning] faulthandler enable failed: {exc}")

    def log_exception(exc_type, exc_value, exc_traceback) -> None:
        print(
            f"[unhandled-exception] {exc_type.__name__}: {exc_value}"
            f"{_rss_suffix()}",
            file=sys.stderr,
        )
        traceback.print_exception(
            exc_type,
            exc_value,
            exc_traceback,
            file=sys.stderr,
        )
        sys.stderr.flush()

    def excepthook(exc_type, exc_value, exc_traceback) -> None:
        log_exception(exc_type, exc_value, exc_traceback)
        original_excepthook(exc_type, exc_value, exc_traceback)

    sys.excepthook = excepthook

    if original_threading_excepthook is not None:
        def threading_excepthook(args) -> None:
            print(
                f"[thread-exception] thread={args.thread.name if args.thread else None}",
                file=sys.stderr,
            )
            log_exception(args.exc_type, args.exc_value, args.exc_traceback)
            original_threading_excepthook(args)

        threading.excepthook = threading_excepthook

    def signal_handler(signum, frame) -> None:
        signame = signal.Signals(signum).name
        print(f"[signal] received {signame} ({signum}){_rss_suffix()}", file=sys.stderr)
        if frame is not None:
            traceback.print_stack(frame, file=sys.stderr)
        sys.stderr.flush()
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    for sig in original_signal_handlers:
        signal.signal(sig, signal_handler)

    def close_log_file() -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.excepthook = original_excepthook
        if original_threading_excepthook is not None:
            threading.excepthook = original_threading_excepthook
        for sig, handler in original_signal_handlers.items():
            signal.signal(sig, handler)
        try:
            faulthandler.disable()
        except Exception:
            pass
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()

    atexit.register(close_log_file)

    print("\n" + "=" * 80)
    print(f"[log] start: {datetime.now().isoformat(timespec='seconds')}")
    print(f"[log] file: {log_path}")
    print(f"[log] process_id: {os.getpid()}{_rss_suffix()}")
    print(json.dumps({"args": _json_safe_args(args)}, ensure_ascii=False, indent=2))
    return log_path


def log_current_exception(context: str, extra: dict | None = None) -> None:
    print(f"[run-failed] context={context}{_rss_suffix()}", file=sys.stderr)
    if extra:
        print(
            json.dumps({"exception_context": extra}, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()


def log_run_complete(context: str, extra: dict | None = None) -> None:
    print(f"[run-complete] context={context}{_rss_suffix()}")
    if extra:
        print(json.dumps({"run_summary": extra}, ensure_ascii=False, indent=2))


@contextmanager
def timed_step(name: str, writer: Callable[[str], None] | None = None):
    write = writer or tqdm.write
    start = perf_counter()
    write(f"[start] {name}{_rss_suffix()}")
    try:
        yield
    except BaseException:
        elapsed = perf_counter() - start
        write(f"[error] {name}: {elapsed:.1f}s{_rss_suffix()}")
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
    else:
        elapsed = perf_counter() - start
        write(f"[done] {name}: {elapsed:.1f}s{_rss_suffix()}")


def prepare_matplotlib() -> None:
    matplotlib_config_dir = Path("/tmp/matplotlib-xgboost")
    matplotlib_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config_dir))


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_dataset(csv_path: Path, target_col: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"stay_id", "window_end", target_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["window_end"] = pd.to_datetime(df["window_end"], errors="raise")
    if "window_start" in df.columns:
        df["window_start"] = pd.to_datetime(df["window_start"], errors="raise")
    return df


def split_by_stay_id(
    df: pd.DataFrame,
    validation_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if validation_size <= 0 or validation_size >= 1:
        raise ValueError("validation_size must be greater than 0 and less than 1.")

    stay_ids = np.array(sorted(df["stay_id"].dropna().unique()))
    train_stays, validation_stays = train_test_split(
        stay_ids,
        test_size=validation_size,
        random_state=seed,
        shuffle=True,
    )
    train_df = df[df["stay_id"].isin(train_stays)].copy()
    validation_df = df[df["stay_id"].isin(validation_stays)].copy()
    return train_df, validation_df


def split_paths_exist(train_split_csv: Path, validation_split_csv: Path) -> bool:
    return train_split_csv.exists() and validation_split_csv.exists()


def get_feature_columns(
    df: pd.DataFrame,
    id_and_time_cols: set[str],
    strict_masking_cols: set[str],
) -> list[str]:
    excluded = set(id_and_time_cols)
    excluded |= set(strict_masking_cols)
    excluded |= {col for col in df.columns if col.startswith("tgt_")}
    excluded |= {col for col in df.columns if col.startswith("ref_")}
    return [col for col in df.columns if col not in excluded]


def build_row_feature_frames(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    *,
    target_col: str,
    feature_cols: list[str],
    categorical_cols: set[str],
    case_name: str,
    case_description: str,
    lag_hours: int,
    summary_stats: tuple[str, ...],
    threshold_count_specs: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    selected_categorical_cols = [col for col in feature_cols if col in categorical_cols]
    unexpected_object_cols = [
        col
        for col in feature_cols
        if train_df[col].dtype == "object" and col not in selected_categorical_cols
    ]
    if unexpected_object_cols:
        raise ValueError(
            "Unexpected object columns remain in features: "
            f"{unexpected_object_cols}. Add an explicit encode/drop rule."
        )

    numeric_cols = [col for col in feature_cols if col not in selected_categorical_cols]
    train_numeric = train_df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    validation_numeric = validation_df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    train_parts = [train_numeric]
    validation_parts = [validation_numeric]
    categorical_categories: dict[str, list[str]] = {}

    if selected_categorical_cols:
        train_cat = pd.DataFrame(index=train_df.index)
        validation_cat = pd.DataFrame(index=validation_df.index)
        for col in tqdm(
            selected_categorical_cols,
            desc="Encode categorical features",
            unit="feature",
            leave=False,
        ):
            train_values = train_df[col].astype("string")
            validation_values = validation_df[col].astype("string")
            categories = sorted(train_values.dropna().unique().tolist())
            train_cat[col] = pd.Categorical(train_values, categories=categories)
            validation_cat[col] = pd.Categorical(validation_values, categories=categories)
            categorical_categories[col] = categories

        train_parts.append(train_cat)
        validation_parts.append(validation_cat)

    train_features = pd.concat(train_parts, axis=1)
    validation_features = pd.concat(validation_parts, axis=1)

    train_meta = train_df[["stay_id", "window_end", target_col]].reset_index(drop=True)
    validation_meta = validation_df[["stay_id", "window_end", target_col]].reset_index(
        drop=True
    )
    train_features = train_features.reset_index(drop=True)
    validation_features = validation_features.reset_index(drop=True)

    train_row_frame = pd.concat([train_meta, train_features], axis=1)
    validation_row_frame = pd.concat([validation_meta, validation_features], axis=1)

    metadata = {
        "case_name": case_name,
        "case_description": case_description,
        "raw_feature_columns": feature_cols,
        "numeric_columns": numeric_cols,
        "categorical_columns": selected_categorical_cols,
        "categorical_encoding": "xgboost_native_category",
        "categorical_categories": categorical_categories,
        "excluded_columns": sorted(set(train_df.columns) - set(feature_cols)),
        "lag_hours": lag_hours,
        "summary_stats": list(summary_stats),
        "threshold_count_specs": threshold_count_specs,
    }
    return train_row_frame, validation_row_frame, metadata


def infer_dynamic_feature_columns(
    row_frame: pd.DataFrame,
    target_col: str,
) -> list[str]:
    feature_cols = [
        col for col in row_frame.columns if col not in {"stay_id", "window_end", target_col}
    ]
    grouped = row_frame.groupby("stay_id", sort=False)
    dynamic_cols = []
    for col in feature_cols:
        if isinstance(row_frame[col].dtype, pd.CategoricalDtype):
            continue
        unique_counts = grouped[col].nunique(dropna=False)
        if bool((unique_counts > 1).any()):
            dynamic_cols.append(col)
    return dynamic_cols


def build_summary_frame(
    row_frame: pd.DataFrame,
    *,
    target_col: str,
    desc: str,
    dynamic_feature_cols: list[str],
    summary_builder: Callable[[pd.DataFrame, list[str]], pd.DataFrame],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    feature_cols = [
        col for col in row_frame.columns if col not in {"stay_id", "window_end", target_col}
    ]
    dynamic_feature_cols = [col for col in dynamic_feature_cols if col in feature_cols]
    static_feature_cols = [col for col in feature_cols if col not in dynamic_feature_cols]

    chunks: list[pd.DataFrame] = []
    grouped = row_frame.groupby("stay_id", sort=False)
    for _, group in tqdm(grouped, total=grouped.ngroups, desc=desc, unit="stay"):
        group = group.sort_values("window_end").reset_index(drop=True)
        features = group[feature_cols]
        summary = summary_builder(features, dynamic_feature_cols)
        static_current = features[static_feature_cols].copy()
        static_current.columns = [f"{col}_current" for col in static_feature_cols]
        lagged = pd.concat([summary, static_current], axis=1)
        lagged["stay_id"] = group["stay_id"].to_numpy()
        lagged["window_end"] = group["window_end"].to_numpy()
        lagged[target_col] = group[target_col].to_numpy()
        chunks.append(lagged)

    wide = pd.concat(chunks, ignore_index=True)
    meta = wide[["stay_id", "window_end"]].copy()
    y = wide[target_col].astype(int)
    X = wide.drop(columns=["stay_id", "window_end", target_col])
    X.columns = sanitize_column_names(X.columns)

    for col in tqdm(
        X.columns,
        desc=f"{desc}: cast numeric columns",
        unit="feature",
        leave=False,
    ):
        if not isinstance(X[col].dtype, pd.CategoricalDtype):
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(np.float32)

    return X, y, meta


def sanitize_column_names(columns: pd.Index) -> list[str]:
    seen: dict[str, int] = {}
    sanitized = []
    for col in columns:
        name = re.sub(r"[^0-9A-Za-z_]+", "_", str(col)).strip("_")
        if not name:
            name = "feature"
        count = seen.get(name, 0)
        seen[name] = count + 1
        if count:
            name = f"{name}_{count}"
        sanitized.append(name)
    return sanitized


class MomentOffset(IntEnum):
    MEAN = 0
    VAR = 1
    SKEW = 2
    KURT = 3
    LATEST = 4
    DELTA = 5


MOMENT_FEATURE_COUNT = len(MomentOffset)
DEFAULT_MOMENT_FEATURES = tuple(MomentOffset)


def sanitize_enum_name(name: str) -> str:
    value = re.sub(r"[^0-9A-Za-z_]", "_", name).upper()
    if not value or value[0].isdigit():
        value = f"F_{value}"
    return value


def list_csv_files(data_dir: Path, pattern: str, max_files: int | None = None) -> list[Path]:
    files = sorted(data_dir.glob(pattern))
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No CSV files found: {data_dir}/{pattern}")
    return files


def parse_moment_features(value: str | list[str] | tuple[str, ...] | None) -> tuple[MomentOffset, ...]:
    if value is None:
        return DEFAULT_MOMENT_FEATURES
    names = value.split(",") if isinstance(value, str) else list(value)
    valid_names = {item.name.lower(): item for item in MomentOffset}
    parsed = []
    for raw_name in names:
        name = raw_name.strip().lower()
        if not name:
            continue
        if name not in valid_names:
            valid = ", ".join(valid_names)
            raise ValueError(f"Unknown moment feature '{raw_name}'. Valid values: {valid}")
        parsed.append(valid_names[name])
    if not parsed:
        raise ValueError("At least one moment feature is required.")
    return tuple(parsed)


def make_moment_feature_index(
    static_cols: list[str],
    dynamic_cols: list[str],
    moment_features: tuple[MomentOffset, ...] | None = None,
) -> tuple[type[IntEnum], dict[str, int], list[str]]:
    mapping: dict[str, int] = {}
    feature_names: list[str] = []
    selected_moments = moment_features or DEFAULT_MOMENT_FEATURES

    for col_idx, col in enumerate(dynamic_cols):
        base_idx = col_idx * len(selected_moments)
        for moment_idx, offset in enumerate(selected_moments):
            feature_name = f"{col}_{offset.name.lower()}_24h"
            feature_names.append(feature_name)
            mapping[sanitize_enum_name(feature_name)] = base_idx + moment_idx

    static_start = len(dynamic_cols) * len(selected_moments)
    for idx, col in enumerate(static_cols):
        feature_name = f"{col}_first"
        feature_names.append(feature_name)
        mapping[sanitize_enum_name(feature_name)] = static_start + idx

    return IntEnum("FeatureIndex", mapping), mapping, feature_names


def build_rolling_moment_features(
    values: pd.DataFrame,
    window_size: int,
    *,
    float_dtype=np.float32,
    moment_min_periods: int = 4,
    moment_features: tuple[MomentOffset, ...] | None = None,
) -> np.ndarray:
    selected_moments = moment_features or DEFAULT_MOMENT_FEATURES
    numeric = values.apply(pd.to_numeric, errors="coerce").astype(float_dtype)
    rolling_any = numeric.rolling(window=window_size, min_periods=1)

    arrays: dict[MomentOffset, np.ndarray] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        if MomentOffset.MEAN in selected_moments:
            arrays[MomentOffset.MEAN] = rolling_any.mean().to_numpy(dtype=float_dtype)
        if MomentOffset.VAR in selected_moments:
            arrays[MomentOffset.VAR] = rolling_any.var(ddof=0).to_numpy(dtype=float_dtype)
        if MomentOffset.SKEW in selected_moments or MomentOffset.KURT in selected_moments:
            rolling_moment = numeric.rolling(
                window=window_size,
                min_periods=moment_min_periods,
            )
            if MomentOffset.SKEW in selected_moments:
                arrays[MomentOffset.SKEW] = rolling_moment.skew().to_numpy(dtype=float_dtype)
            if MomentOffset.KURT in selected_moments:
                arrays[MomentOffset.KURT] = rolling_moment.kurt().to_numpy(dtype=float_dtype)

    latest = None
    if MomentOffset.LATEST in selected_moments or MomentOffset.DELTA in selected_moments:
        latest = numeric.to_numpy(dtype=float_dtype)
    if MomentOffset.LATEST in selected_moments:
        arrays[MomentOffset.LATEST] = latest

    if MomentOffset.DELTA in selected_moments:
        earliest_positions = np.maximum(np.arange(len(numeric)) - window_size + 1, 0)
        earliest = latest[earliest_positions]
        arrays[MomentOffset.DELTA] = latest - earliest

    stacked = np.empty(
        (len(numeric), numeric.shape[1] * len(selected_moments)),
        dtype=float_dtype,
    )
    for moment_idx, offset in enumerate(selected_moments):
        stacked[:, moment_idx :: len(selected_moments)] = arrays[offset]
    return stacked


class SequentialNumpyDatasetBuilder:
    def __init__(
        self,
        *,
        output_dir: Path,
        group_col: str,
        time_col: str,
        target_col: str,
        static_cols: list[str],
        dynamic_cols: list[str],
        usecols: list[str],
        window_size: int = 24,
        moment_min_periods: int = 4,
        float_dtype=np.float32,
        group_dtype=np.int64,
        target_dtype=np.int8,
        moment_features: tuple[MomentOffset, ...] | None = None,
        delete_parts_after_merge: bool = False,
        label_transform: Callable[
            [pd.DataFrame],
            tuple[np.ndarray, np.ndarray, dict[str, object]],
        ]
        | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.group_col = group_col
        self.time_col = time_col
        self.target_col = target_col
        self.static_cols = static_cols
        self.dynamic_cols = dynamic_cols
        self.usecols = usecols
        self.window_size = window_size
        self.moment_min_periods = moment_min_periods
        self.float_dtype = float_dtype
        self.group_dtype = group_dtype
        self.target_dtype = target_dtype
        self.moment_features = moment_features or DEFAULT_MOMENT_FEATURES
        self.delete_parts_after_merge = delete_parts_after_merge
        self.label_transform = label_transform
        _, self.feature_index, self.feature_names = make_moment_feature_index(
            static_cols,
            dynamic_cols,
            self.moment_features,
        )
        self.feature_count = len(self.feature_names)
        self.carry_by_group: dict[int, pd.DataFrame] = {}
        self.static_first_by_group: dict[int, np.ndarray] = {}
        self.part_metadata: list[dict[str, object]] = []
        self.label_transform_metadata: dict[str, object] | None = None

    def process_csv_files(self, csv_files: list[Path]) -> None:
        for part_idx, csv_path in enumerate(csv_files, start=1):
            self.part_metadata.append(self.process_one_file(csv_path, part_idx))

    def process_one_file(self, csv_path: Path, part_idx: int) -> dict[str, object]:
        print(f"[{part_idx:03d}] load {csv_path}")
        df = pd.read_csv(csv_path, usecols=self.usecols, low_memory=False)
        df[self.time_col] = pd.to_datetime(df[self.time_col], errors="coerce")
        df = df.sort_values([self.group_col, self.time_col], kind="mergesort").reset_index(
            drop=True
        )
        if self.label_transform is not None:
            y_full, keep_mask, label_stats = self.label_transform(df)
            if len(y_full) != len(df) or len(keep_mask) != len(df):
                raise ValueError(
                    "label_transform must return y and keep_mask aligned to input rows."
                )
            if self.label_transform_metadata is None:
                self.label_transform_metadata = dict(label_stats)
        else:
            y_full = (
                pd.to_numeric(df[self.target_col], errors="coerce")
                .fillna(0)
                .astype(self.target_dtype)
                .to_numpy()
            )
            keep_mask = np.ones(len(df), dtype=bool)
            label_stats = {}

        X = np.empty((len(df), self.feature_count), dtype=self.float_dtype)
        groups_full = (
            pd.to_numeric(df[self.group_col], errors="raise")
            .astype(self.group_dtype)
            .to_numpy()
        )

        row_start = 0
        for group_id, current_group in df.groupby(self.group_col, sort=False):
            current_count = len(current_group)
            group_key = int(group_id)
            carry = self.carry_by_group.get(group_key)
            if carry is not None and len(carry):
                work_group = pd.concat([carry, current_group], axis=0, ignore_index=True)
            else:
                work_group = current_group.reset_index(drop=True)

            if group_key not in self.static_first_by_group:
                self.static_first_by_group[group_key] = (
                    work_group[self.static_cols]
                    .iloc[0]
                    .apply(pd.to_numeric, errors="coerce")
                    .to_numpy(dtype=self.float_dtype)
                )

            dynamic_features = build_rolling_moment_features(
                work_group[self.dynamic_cols],
                self.window_size,
                float_dtype=self.float_dtype,
                moment_min_periods=self.moment_min_periods,
                moment_features=self.moment_features,
            )
            features_current = dynamic_features[-current_count:]

            row_end = row_start + current_count
            X[row_start:row_end, : features_current.shape[1]] = features_current
            if self.static_cols:
                X[row_start:row_end, features_current.shape[1] :] = (
                    self.static_first_by_group[group_key]
                )

            tail_cols = [self.group_col, self.time_col] + self.dynamic_cols + self.static_cols
            self.carry_by_group[group_key] = (
                work_group[tail_cols].tail(self.window_size - 1).copy()
            )
            row_start = row_end

        if row_start != len(df):
            raise RuntimeError(f"Internal row assembly mismatch in {csv_path}")

        X = X[keep_mask]
        y = y_full[keep_mask]
        groups = groups_full[keep_mask]

        part_dir = self.output_dir / "parts"
        part_dir.mkdir(parents=True, exist_ok=True)
        x_path = part_dir / f"X_part_{part_idx:03d}.npy"
        y_path = part_dir / f"y_part_{part_idx:03d}.npy"
        groups_path = part_dir / f"groups_part_{part_idx:03d}.npy"
        np.save(x_path, X)
        np.save(y_path, y)
        np.save(groups_path, groups)

        return {
            "part_idx": part_idx,
            "csv": str(csv_path),
            "source_rows": int(len(df)),
            "rows": int(len(y)),
            "positive_rows": int((y == 1).sum()),
            "excluded_rows": int((~keep_mask).sum()),
            **label_stats,
            "x_path": str(x_path),
            "y_path": str(y_path),
            "groups_path": str(groups_path),
        }

    def merge_parts(self) -> dict[str, object]:
        return merge_npy_parts(
            self.part_metadata,
            self.output_dir,
            self.feature_count,
            float_dtype=self.float_dtype,
            group_dtype=self.group_dtype,
            target_dtype=self.target_dtype,
            delete_parts=self.delete_parts_after_merge,
        )

    def metadata(self, merged: dict[str, object]) -> dict[str, object]:
        positive_rows = int(sum(int(item["positive_rows"]) for item in self.part_metadata))
        excluded_rows = int(sum(int(item.get("excluded_rows", 0)) for item in self.part_metadata))
        return {
            "target_col": self.target_col,
            "group_col": self.group_col,
            "time_col": self.time_col,
            "window_size": self.window_size,
            "moment_min_periods": self.moment_min_periods,
            "moment_offsets": {item.name: int(item) for item in MomentOffset},
            "selected_moment_features": [item.name.lower() for item in self.moment_features],
            "feature_index": self.feature_index,
            "feature_names": self.feature_names,
            "static_numeric_columns": self.static_cols,
            "dynamic_numeric_columns": self.dynamic_cols,
            "label_transform_metadata": self.label_transform_metadata,
            "part_metadata": self.part_metadata,
            "merged": merged,
            "positive_rows": positive_rows,
            "negative_rows": int(merged["rows"] - positive_rows),
            "excluded_rows": excluded_rows,
        }


def merge_npy_parts(
    part_metadata: list[dict[str, object]],
    output_dir: Path,
    feature_count: int,
    *,
    float_dtype=np.float32,
    group_dtype=np.int64,
    target_dtype=np.int8,
    delete_parts: bool = False,
) -> dict[str, object]:
    total_rows = int(sum(int(item["rows"]) for item in part_metadata))
    final_x_path = output_dir / "X.npy"
    final_y_path = output_dir / "y.npy"
    final_groups_path = output_dir / "groups.npy"

    X_final = np.lib.format.open_memmap(
        final_x_path,
        mode="w+",
        dtype=float_dtype,
        shape=(total_rows, feature_count),
    )
    y_final = np.lib.format.open_memmap(
        final_y_path,
        mode="w+",
        dtype=target_dtype,
        shape=(total_rows,),
    )
    groups_final = np.lib.format.open_memmap(
        final_groups_path,
        mode="w+",
        dtype=group_dtype,
        shape=(total_rows,),
    )

    cursor = 0
    for item in part_metadata:
        X_part = np.load(item["x_path"], mmap_mode="r")
        y_part = np.load(item["y_path"], mmap_mode="r")
        groups_part = np.load(item["groups_path"], mmap_mode="r")
        next_cursor = cursor + len(y_part)
        X_final[cursor:next_cursor] = X_part
        y_final[cursor:next_cursor] = y_part
        groups_final[cursor:next_cursor] = groups_part
        cursor = next_cursor

    X_final.flush()
    y_final.flush()
    groups_final.flush()
    if delete_parts:
        for item in part_metadata:
            for key in ("x_path", "y_path", "groups_path"):
                Path(str(item[key])).unlink(missing_ok=True)
    return {
        "X": str(final_x_path),
        "y": str(final_y_path),
        "groups": str(final_groups_path),
        "rows": total_rows,
        "features": feature_count,
    }
