#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


ISO_FMT = "%Y-%m-%d"


def to_iso_date(v: pd.Timestamp | np.datetime64 | str) -> str:
    ts = pd.Timestamp(v).normalize()
    return ts.strftime(ISO_FMT)


def parse_iso_date(s: str) -> pd.Timestamp:
    ts = pd.Timestamp(s)
    if pd.isna(ts):
        raise ValueError(f"Invalid date: {s}")
    return ts.normalize()


def file_sha1(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_trading_index_from_panel(panel_path: Path) -> pd.DatetimeIndex:
    df = pd.read_parquet(panel_path, columns=["date"])
    d = pd.to_datetime(df["date"], errors="coerce").dt.normalize().dropna().drop_duplicates().sort_values()
    idx = pd.DatetimeIndex(d.to_numpy())
    if idx.empty:
        raise ValueError(f"No trading dates in panel: {panel_path}")
    return idx


def next_trading_day(d: pd.Timestamp, trading_index: pd.DatetimeIndex) -> pd.Timestamp:
    d = pd.Timestamp(d).normalize()
    vals = trading_index.values
    pos = vals.searchsorted(np.datetime64(d), side="right")
    if pos >= len(vals):
        raise ValueError(f"No next trading day after {to_iso_date(d)}")
    return pd.Timestamp(vals[pos]).normalize()


def last_trading_day_on_or_before(d: pd.Timestamp, trading_index: pd.DatetimeIndex) -> pd.Timestamp:
    d = pd.Timestamp(d).normalize()
    vals = trading_index.values
    pos = vals.searchsorted(np.datetime64(d), side="right") - 1
    if pos < 0:
        raise ValueError(f"No trading day on/before {to_iso_date(d)}")
    return pd.Timestamp(vals[pos]).normalize()


def add_calendar_months(d: pd.Timestamp, n_months: int) -> pd.Timestamp:
    d = pd.Timestamp(d).normalize()
    return (d + pd.DateOffset(months=int(n_months))).normalize()


@dataclass(frozen=True)
class SplitWindows:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def as_iso_dict(self) -> Dict[str, str]:
        return {
            "train_start": to_iso_date(self.train_start),
            "train_end": to_iso_date(self.train_end),
            "val_start": to_iso_date(self.val_start),
            "val_end": to_iso_date(self.val_end),
            "test_start": to_iso_date(self.test_start),
            "test_end": to_iso_date(self.test_end),
        }


def validate_windows(w: SplitWindows) -> None:
    if not (w.train_end < w.val_start <= w.val_end < w.test_start <= w.test_end):
        raise ValueError(
            "Invalid split ordering: require train_end < val_start <= val_end < test_start <= test_end."
        )


def parse_windows(d: Dict[str, str]) -> SplitWindows:
    req = ["train_start", "train_end", "val_start", "val_end", "test_start", "test_end"]
    miss = [k for k in req if k not in d]
    if miss:
        raise ValueError(f"Missing split window keys: {miss}")
    w = SplitWindows(
        train_start=parse_iso_date(d["train_start"]),
        train_end=parse_iso_date(d["train_end"]),
        val_start=parse_iso_date(d["val_start"]),
        val_end=parse_iso_date(d["val_end"]),
        test_start=parse_iso_date(d["test_start"]),
        test_end=parse_iso_date(d["test_end"]),
    )
    validate_windows(w)
    return w


def load_split_spec(path: Path) -> Dict:
    spec = json.loads(path.read_text(encoding="utf-8"))
    req = ["spec_version", "calendar", "protocol_tag", "split_label", "windows"]
    miss = [k for k in req if k not in spec]
    if miss:
        raise ValueError(f"Missing split spec keys: {miss}")
    if str(spec["spec_version"]) != "1.0":
        raise ValueError(f"Unsupported spec_version: {spec['spec_version']}")
    if str(spec["calendar"]) != "panel_index":
        raise ValueError(f"Unsupported calendar: {spec['calendar']}")
    w = parse_windows(spec["windows"])
    spec["windows"] = w.as_iso_dict()
    return spec


def split_membership(signal_date: pd.Timestamp, maturity_date: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    # Inclusive boundaries.
    return start <= signal_date <= end and start <= maturity_date <= end


def default_run_tag_from_spec(spec: Dict, seed: int | None = None) -> str:
    w = spec["windows"]
    parts = [
        str(spec["protocol_tag"]),
        str(spec["split_label"]),
        f"tr_{w['train_start']}_{w['train_end']}",
        f"va_{w['val_start']}_{w['val_end']}",
        f"te_{w['test_start']}_{w['test_end']}",
    ]
    if seed is not None:
        parts.append(f"seed{seed}")
    return "__".join(parts)


def generate_walkforward_windows(
    *,
    trading_index: pd.DatetimeIndex,
    train_start: pd.Timestamp,
    initial_train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    val_months: int = 24,
    step_months: int = 12,
) -> List[SplitWindows]:
    out: List[SplitWindows] = []
    train_end = pd.Timestamp(initial_train_end).normalize()
    train_start = pd.Timestamp(train_start).normalize()
    test_start = pd.Timestamp(test_start).normalize()
    test_end = pd.Timestamp(test_end).normalize()

    while True:
        val_start = next_trading_day(train_end, trading_index)
        val_end_target = add_calendar_months(val_start, val_months) - pd.Timedelta(days=1)
        val_end = last_trading_day_on_or_before(val_end_target, trading_index)

        # Keep folds strictly before anchored test.
        if not (val_end < test_start):
            break

        w = SplitWindows(
            train_start=train_start,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            test_start=test_start,
            test_end=test_end,
        )
        validate_windows(w)
        out.append(w)

        next_train_end_target = add_calendar_months(train_end, step_months)
        next_train_end = last_trading_day_on_or_before(next_train_end_target, trading_index)
        if next_train_end <= train_end:
            break
        train_end = next_train_end

    return out

