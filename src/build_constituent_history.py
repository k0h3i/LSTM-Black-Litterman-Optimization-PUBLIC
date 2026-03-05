#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from manifest_gate import gate_canonical
from universe_utils import (
    load_data_version,
    load_symbols_manifest,
    path_to_project_rel_or_fail,
    resolve_maybe_relative,
    symbols_set_from_manifest,
)


TERMINATION_FORM_PATTERN = re.compile(r"^(25|15-12B|15-15D|RW|DELIST)", re.IGNORECASE)


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def to_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def to_iso_date(ts: Optional[pd.Timestamp]) -> Optional[str]:
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def parse_date_arg(value: Optional[str], arg_name: str) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Invalid {arg_name} '{value}'. Expected YYYY-MM-DD.")
    return pd.Timestamp(ts).normalize()


def find_col(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    key_map = {to_key(c): c for c in df.columns}
    for cand in candidates:
        got = key_map.get(to_key(cand))
        if got is not None:
            return got
    return None


def read_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".parquet":
        return pd.read_parquet(path).copy()
    if ext in {".csv", ".txt"}:
        return pd.read_csv(path).copy()
    if ext == ".json":
        return pd.read_json(path).copy()
    raise ValueError(f"Unsupported file extension: {path.suffix} for {path}")


def normalize_symbol_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.upper().str.strip()


def normalize_binary_flag(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype("int8")
    numeric = pd.to_numeric(s, errors="coerce")
    out = np.where(numeric.fillna(0.0).to_numpy(dtype=np.float64) > 0.0, 1, 0)
    return pd.Series(out, index=s.index, dtype="int8")


def load_prices_for_calendar(
    prices_path: Path,
    allowed_symbols: set[str],
    start_date: Optional[pd.Timestamp],
    end_date: Optional[pd.Timestamp],
) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
    if not prices_path.exists():
        raise FileNotFoundError(f"Prices path not found: {prices_path}")
    try:
        p = pd.read_parquet(prices_path, columns=["symbol", "report_date", "close"]).copy()
        date_col = "report_date"
    except Exception:
        try:
            p = pd.read_parquet(prices_path, columns=["symbol", "date", "close"]).copy()
            date_col = "date"
        except Exception as exc:
            raise ValueError(
                "Prices table missing required date column for calendar load "
                "(expected one of: report_date, date)."
            ) from exc
    p["symbol"] = normalize_symbol_series(p["symbol"])
    p = p[p["symbol"].isin(allowed_symbols)].copy()
    p["date"] = pd.to_datetime(p[date_col], errors="coerce").dt.normalize()
    p["close"] = pd.to_numeric(p["close"], errors="coerce")
    p = p.dropna(subset=["symbol", "date", "close"]).copy()
    p = p[p["close"] > 0.0].copy()
    p = p.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    if start_date is not None:
        p = p[p["date"] >= start_date].copy()
    if end_date is not None:
        p = p[p["date"] <= end_date].copy()
    if p.empty:
        raise RuntimeError("No price rows remain after symbols/date filtering.")
    trading_dates = pd.DatetimeIndex(sorted(pd.to_datetime(p["date"]).unique()))
    return p, trading_dates


def _snap_interval_to_calendar(
    start_ts: Optional[pd.Timestamp],
    end_ts: Optional[pd.Timestamp],
    trading_dates: pd.DatetimeIndex,
) -> Optional[Tuple[int, int]]:
    if len(trading_dates) == 0:
        return None
    s = trading_dates[0] if start_ts is None or pd.isna(start_ts) else pd.Timestamp(start_ts).normalize()
    e = trading_dates[-1] if end_ts is None or pd.isna(end_ts) else pd.Timestamp(end_ts).normalize()
    s_idx = int(trading_dates.searchsorted(s, side="left"))
    e_idx = int(trading_dates.searchsorted(e, side="right") - 1)
    if s_idx < 0:
        s_idx = 0
    if e_idx >= len(trading_dates):
        e_idx = len(trading_dates) - 1
    if s_idx >= len(trading_dates) or e_idx < 0 or s_idx > e_idx:
        return None
    return s_idx, e_idx


def normalize_external_constituents(
    path: Path,
    trading_dates: pd.DatetimeIndex,
    allowed_symbols: set[str],
) -> pd.DataFrame:
    src = read_table(path)
    if src.empty:
        return pd.DataFrame(columns=["symbol", "date", "in_universe", "source", "reason", "confidence"])

    sym_col = find_col(src, ["symbol", "ticker", "perm_ticker"])
    if sym_col is None:
        raise ValueError(f"External constituents missing symbol column: {path}")

    date_col = find_col(src, ["date", "report_date", "asof_date", "effective_date"])
    start_col = find_col(src, ["start_date", "effective_start", "effective_from", "entry_date", "added_date"])
    end_col = find_col(src, ["end_date", "effective_end", "effective_to", "exit_date", "removed_date", "delist_date"])
    in_col = find_col(src, ["in_universe", "is_member", "member", "active"])
    reason_col = find_col(src, ["reason", "reason_code", "status_reason"])
    conf_col = find_col(src, ["confidence", "conf", "quality"])

    if date_col is None and start_col is None:
        raise ValueError(
            f"External constituents must have date or start_date-like column: {path}"
        )

    rows: List[pd.DataFrame] = []
    src = src.copy()
    src["__symbol"] = normalize_symbol_series(src[sym_col])
    src = src[src["__symbol"].isin(allowed_symbols)].copy()
    if src.empty:
        return pd.DataFrame(columns=["symbol", "date", "in_universe", "source", "reason", "confidence"])

    if date_col is not None:
        d = pd.DataFrame()
        d["symbol"] = src["__symbol"]
        d["date"] = pd.to_datetime(src[date_col], errors="coerce").dt.normalize()
        if in_col is None:
            d["in_universe"] = np.int8(1)
        else:
            d["in_universe"] = normalize_binary_flag(src[in_col]).astype("int8")
        if reason_col is None:
            d["reason"] = np.where(d["in_universe"] > 0, "external_member", "external_excluded")
        else:
            d["reason"] = src[reason_col].astype(str).str.strip().replace({"": np.nan}).fillna(
                np.where(d["in_universe"] > 0, "external_member", "external_excluded")
            )
        if conf_col is None:
            d["confidence"] = "high"
        else:
            d["confidence"] = src[conf_col].astype(str).str.strip().replace({"": np.nan}).fillna("high")
        d = d.dropna(subset=["symbol", "date"]).copy()
        d = d[d["date"].isin(trading_dates)].copy()
        d["source"] = "external"
        d = d[["symbol", "date", "in_universe", "source", "reason", "confidence"]].copy()
        rows.append(d)
    else:
        start_vals = pd.to_datetime(src[start_col], errors="coerce").dt.normalize() if start_col else pd.Series([pd.NaT] * len(src))
        end_vals = pd.to_datetime(src[end_col], errors="coerce").dt.normalize() if end_col else pd.Series([pd.NaT] * len(src))
        in_vals = normalize_binary_flag(src[in_col]) if in_col else pd.Series(np.ones(len(src), dtype=np.int8))
        reason_vals = (
            src[reason_col].astype(str).str.strip().replace({"": np.nan})
            if reason_col
            else pd.Series(np.where(in_vals > 0, "external_member", "external_excluded"), index=src.index)
        )
        conf_vals = (
            src[conf_col].astype(str).str.strip().replace({"": np.nan})
            if conf_col
            else pd.Series(["high"] * len(src), index=src.index)
        )
        expanded: List[pd.DataFrame] = []
        for i, sym in enumerate(src["__symbol"].tolist()):
            window = _snap_interval_to_calendar(
                start_ts=start_vals.iloc[i] if i < len(start_vals) else None,
                end_ts=end_vals.iloc[i] if i < len(end_vals) else None,
                trading_dates=trading_dates,
            )
            if window is None:
                continue
            s_idx, e_idx = window
            dates = trading_dates[s_idx : e_idx + 1]
            if len(dates) == 0:
                continue
            rr = pd.DataFrame(
                {
                    "symbol": sym,
                    "date": dates,
                    "in_universe": np.int8(int(in_vals.iloc[i])),
                    "source": "external",
                    "reason": str(reason_vals.iloc[i]) if pd.notna(reason_vals.iloc[i]) else ("external_member" if int(in_vals.iloc[i]) > 0 else "external_excluded"),
                    "confidence": str(conf_vals.iloc[i]) if pd.notna(conf_vals.iloc[i]) else "high",
                }
            )
            expanded.append(rr)
        if expanded:
            rows.append(pd.concat(expanded, ignore_index=True))

    if not rows:
        return pd.DataFrame(columns=["symbol", "date", "in_universe", "source", "reason", "confidence"])
    out = pd.concat(rows, ignore_index=True)
    out = out.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    out["in_universe"] = out["in_universe"].astype("int8")
    out["source"] = out["source"].astype(str)
    out["reason"] = out["reason"].astype(str)
    out["confidence"] = out["confidence"].astype(str)
    return out


def detect_sec_termination_dates(
    sec_filings_path: Path,
    allowed_symbols: set[str],
    start_date: Optional[pd.Timestamp],
    end_date: Optional[pd.Timestamp],
) -> Dict[str, pd.Timestamp]:
    if not sec_filings_path.exists():
        return {}
    try:
        s = pd.read_parquet(sec_filings_path).copy()
    except Exception:
        return {}
    if s.empty:
        return {}
    sym_col = find_col(s, ["symbol", "ticker"])
    # Prefer filing/acceptance timeline over report_date to avoid noisy or forward-dated report periods.
    date_col = find_col(
        s,
        [
            "filing_date",
            "accepted_date_time",
            "accepted_date",
            "filed_at",
            "report_date",
            "date",
        ],
    )
    form_col = find_col(s, ["form", "form_type", "filing_type", "type"])
    if sym_col is None or date_col is None or form_col is None:
        return {}

    s["symbol"] = normalize_symbol_series(s[sym_col])
    s = s[s["symbol"].isin(allowed_symbols)].copy()
    if s.empty:
        return {}
    s["date"] = pd.to_datetime(s[date_col], errors="coerce").dt.normalize()
    s["form"] = s[form_col].astype(str).str.strip()
    s = s.dropna(subset=["date"]).copy()
    if start_date is not None:
        s = s[s["date"] >= start_date].copy()
    if end_date is not None:
        s = s[s["date"] <= end_date].copy()
    if s.empty:
        return {}

    s["is_termination"] = s["form"].str.upper().str.match(TERMINATION_FORM_PATTERN)
    term = s[s["is_termination"]].copy()
    if term.empty:
        return {}
    term = term.sort_values(["symbol", "date"]).drop_duplicates(["symbol"], keep="first")
    return {str(r["symbol"]): pd.Timestamp(r["date"]).normalize() for _, r in term.iterrows()}


def build_heuristic_membership(
    prices: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    symbols: List[str],
    stale_trading_days: int,
    exit_grace_trading_days: int,
    sec_term_dates: Dict[str, pd.Timestamp],
) -> pd.DataFrame:
    if len(trading_dates) == 0:
        return pd.DataFrame(columns=["symbol", "date", "in_universe", "source", "reason", "confidence"])

    idx_map = {pd.Timestamp(d).normalize(): i for i, d in enumerate(trading_dates)}
    max_idx = len(trading_dates) - 1
    stale_cut_idx = max(0, max_idx - int(stale_trading_days))
    out_rows: List[pd.DataFrame] = []

    p = prices.sort_values(["symbol", "date"]).copy()
    grouped = {sym: g for sym, g in p.groupby("symbol", sort=False)}
    all_idx = np.arange(len(trading_dates), dtype=np.int32)

    for sym in symbols:
        g = grouped.get(sym)
        base = pd.DataFrame({"symbol": sym, "date": trading_dates})
        if g is None or g.empty:
            base["in_universe"] = np.int8(0)
            base["source"] = "heuristic"
            base["reason"] = "no_observation"
            base["confidence"] = "low"
            out_rows.append(base)
            continue

        first_d = pd.Timestamp(g["date"].iloc[0]).normalize()
        last_d = pd.Timestamp(g["date"].iloc[-1]).normalize()
        if first_d not in idx_map or last_d not in idx_map:
            base["in_universe"] = np.int8(0)
            base["source"] = "heuristic"
            base["reason"] = "date_map_miss"
            base["confidence"] = "low"
            out_rows.append(base)
            continue

        first_idx = int(idx_map[first_d])
        last_idx = int(idx_map[last_d])
        stale = last_idx < stale_cut_idx
        term_date = sec_term_dates.get(sym)
        term_idx = None
        if term_date is not None:
            term_idx = idx_map.get(pd.Timestamp(term_date).normalize())
        exit_idx = min(max_idx, last_idx + int(exit_grace_trading_days))
        if term_idx is not None:
            exit_idx = min(exit_idx, int(term_idx))

        in_u = ((all_idx >= first_idx) & (all_idx <= exit_idx)).astype(np.int8)
        reason = np.full(len(trading_dates), "pre_listing", dtype=object)
        confidence = np.full(len(trading_dates), "low", dtype=object)

        active_mask = in_u > 0
        reason[active_mask] = "observed_active"
        confidence[active_mask] = "high"

        post_mask = all_idx > exit_idx
        if term_idx is not None:
            term_mask = all_idx > int(term_idx)
            reason[term_mask] = "sec_termination_signal"
            confidence[term_mask] = "high"
            post_mask = post_mask & (~term_mask)
        if stale:
            reason[post_mask] = "inactive_stale"
            confidence[post_mask] = "medium"
        else:
            reason[post_mask] = "post_observation_gap"
            confidence[post_mask] = "low"

        base["in_universe"] = in_u.astype("int8")
        base["source"] = "heuristic"
        base["reason"] = reason
        base["confidence"] = confidence
        out_rows.append(base)

    out = pd.concat(out_rows, ignore_index=True)
    out = out.sort_values(["symbol", "date"]).reset_index(drop=True)
    return out


def coerce_membership_schema(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["symbol", "date", "in_universe", "source", "reason", "confidence"]
    if df is None or df.empty:
        out = pd.DataFrame(columns=cols)
        out["symbol"] = out["symbol"].astype(str)
        out["date"] = pd.to_datetime(out["date"], errors="coerce").astype("datetime64[ns]")
        out["in_universe"] = pd.Series(dtype="int8")
        out["source"] = out["source"].astype(str)
        out["reason"] = out["reason"].astype(str)
        out["confidence"] = out["confidence"].astype(str)
        return out

    out = df.copy()
    for c in cols:
        if c not in out.columns:
            if c == "in_universe":
                out[c] = 0
            elif c == "date":
                out[c] = pd.NaT
            elif c == "source":
                out[c] = "heuristic"
            elif c == "reason":
                out[c] = "unknown"
            elif c == "confidence":
                out[c] = "low"
            else:
                out[c] = ""

    out["symbol"] = normalize_symbol_series(out["symbol"])
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out["in_universe"] = normalize_binary_flag(out["in_universe"]).astype("int8")
    out["source"] = out["source"].astype(str)
    out["reason"] = out["reason"].astype(str)
    out["confidence"] = out["confidence"].astype(str)
    out = out.dropna(subset=["symbol", "date"]).copy()
    out = out[out["symbol"].astype(str).str.strip() != ""].copy()
    return out[cols].copy()


def combine_membership(
    mode: str,
    heuristic_df: pd.DataFrame,
    external_df: pd.DataFrame,
) -> pd.DataFrame:
    heuristic_df = coerce_membership_schema(heuristic_df)
    external_df = coerce_membership_schema(external_df)
    if mode == "heuristic_only":
        return heuristic_df.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    if mode == "external_only":
        return external_df.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)

    ext = external_df.copy()
    if ext.empty:
        return heuristic_df.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    if not ext.empty:
        ext["source"] = "hybrid_external_override"
    if heuristic_df.empty:
        merged = ext.copy()
    else:
        merged = pd.concat([heuristic_df, ext], ignore_index=True)
    merged = merged.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    return merged


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build survivorship-aware daily constituents history for constituent_history policy.\n"
            "Example: python src\\build_constituent_history.py --universe equity --symbols-file configs\\us_equity_symbols.txt --mode hybrid"
        )
    )
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--universe", type=str, required=True)
    p.add_argument("--symbols-file", type=str, required=True)
    p.add_argument("--mode", type=str, default="hybrid", choices=["hybrid", "external_only", "heuristic_only"])
    p.add_argument("--external-constituents-file", type=str, default=None)
    p.add_argument("--prices-path", type=str, default="data/stock_prices.parquet")
    p.add_argument("--sec-filings-path", type=str, default="data/stock_sec_filing.parquet")
    p.add_argument("--output", type=str, default="data/constituents_history.parquet")
    p.add_argument("--report-out", type=str, default="data/constituents_history_report.json")
    p.add_argument("--stale-trading-days", type=int, default=252)
    p.add_argument("--exit-grace-trading-days", type=int, default=5)
    p.add_argument("--start-date", type=str, default=None)
    p.add_argument("--end-date", type=str, default=None)
    p.add_argument(
        "--allow-missing-manifest",
        action="store_true",
        help="Dev escape hatch: allow missing data/download_manifest.json.",
    )
    p.add_argument(
        "--require-fresh",
        action="store_true",
        help="Treat stale canonical manifest as blocking.",
    )
    p.add_argument(
        "--require-download-manifest",
        action="store_true",
        help="Backward-compatible alias for --require-fresh.",
    )
    p.add_argument(
        "--download-manifest-max-age-days",
        type=int,
        default=30,
        help="Staleness threshold (days). Set 0 to disable staleness checks.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()

    if args.mode == "external_only" and not args.external_constituents_file:
        raise ValueError(
            "--external-constituents-file is required when --mode external_only.\n"
            "Example: python src\\build_constituent_history.py --universe equity --symbols-file configs\\us_equity_symbols.txt --mode external_only --external-constituents-file data\\external_constituents.parquet"
        )

    symbols_manifest = load_symbols_manifest(project_root, args.symbols_file)
    allowed_symbols = symbols_set_from_manifest(symbols_manifest)
    symbols = list(symbols_manifest["symbols"])
    data_meta = load_data_version(project_root)
    max_age_days = int(args.download_manifest_max_age_days)
    max_age_opt = None if max_age_days <= 0 else max_age_days
    require_fresh = bool(args.require_fresh or args.require_download_manifest)
    download_meta, dm_warnings = gate_canonical(
        manifest_path=project_root / "data" / "download_manifest.json",
        allow_missing_manifest=bool(args.allow_missing_manifest),
        require_fresh=require_fresh,
        max_age_days=max_age_opt,
    )
    for w in dm_warnings:
        print(f"[warn] data ingress checks: {w}")

    start_date = parse_date_arg(args.start_date, "--start-date")
    end_date = parse_date_arg(args.end_date, "--end-date")
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError(f"Invalid date range: --start-date {start_date.date()} is after --end-date {end_date.date()}.")

    prices_path = resolve_maybe_relative(project_root, args.prices_path)
    sec_path = resolve_maybe_relative(project_root, args.sec_filings_path)
    output_path = resolve_maybe_relative(project_root, args.output)
    report_out_path = resolve_maybe_relative(project_root, args.report_out)
    external_path = None
    if args.external_constituents_file:
        external_path = resolve_maybe_relative(project_root, args.external_constituents_file)
        if not external_path.exists():
            raise FileNotFoundError(f"--external-constituents-file not found: {external_path}")

    prices, trading_dates = load_prices_for_calendar(
        prices_path=prices_path,
        allowed_symbols=allowed_symbols,
        start_date=start_date,
        end_date=end_date,
    )
    sec_term_dates = detect_sec_termination_dates(
        sec_filings_path=sec_path,
        allowed_symbols=allowed_symbols,
        start_date=start_date,
        end_date=end_date,
    )
    heuristic_df = build_heuristic_membership(
        prices=prices,
        trading_dates=trading_dates,
        symbols=symbols,
        stale_trading_days=int(args.stale_trading_days),
        exit_grace_trading_days=int(args.exit_grace_trading_days),
        sec_term_dates=sec_term_dates,
    )

    external_df = pd.DataFrame(columns=["symbol", "date", "in_universe", "source", "reason", "confidence"])
    if external_path is not None:
        external_df = normalize_external_constituents(
            path=external_path,
            trading_dates=trading_dates,
            allowed_symbols=allowed_symbols,
        )

    if args.mode == "external_only" and external_df.empty:
        raise RuntimeError("external_only mode selected but normalized external constituents are empty.")
    if args.mode == "hybrid" and external_path is None:
        print("[warn] hybrid mode without --external-constituents-file: using heuristic-only data with disclosure.")

    out = combine_membership(mode=args.mode, heuristic_df=heuristic_df, external_df=external_df)
    if out.empty:
        raise RuntimeError("Constituents history output is empty.")

    out["symbol"] = normalize_symbol_series(out["symbol"])
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out["in_universe"] = normalize_binary_flag(out["in_universe"]).astype("int8")
    out["source"] = out["source"].astype(str)
    out["reason"] = out["reason"].astype(str)
    out["confidence"] = out["confidence"].astype(str)
    out = out.dropna(subset=["symbol", "date"]).copy()
    out = out[out["symbol"].isin(allowed_symbols)].copy()
    out = out.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)

    values_ok = set(pd.Series(out["in_universe"]).dropna().astype(int).unique().tolist()).issubset({0, 1})
    if not values_ok:
        raise ValueError("Output in_universe contains values outside {0,1}.")

    symbols_with_rows = set(out["symbol"].unique().tolist())
    missing_symbols = sorted(set(symbols) - symbols_with_rows)
    unresolved_symbols = sorted(
        set(
            out.groupby("symbol")["in_universe"].sum().loc[lambda s: s <= 0].index.tolist()
        )
    )

    inferred_exit_symbols = sorted(
        set(out.loc[out["reason"].isin(["inactive_stale", "sec_termination_signal"]), "symbol"].tolist())
    )

    source_counts = out["source"].value_counts(dropna=False).to_dict()
    source_counts = {str(k): int(v) for k, v in source_counts.items()}

    safe_mkdir(output_path.parent)
    out.to_parquet(output_path, index=False)
    safe_mkdir(report_out_path.parent)

    report = {
        "path_style": "project_relative_v1",
        "phase_label": data_meta.get("phase_label"),
        "phase_epoch": data_meta.get("phase_epoch"),
        "source_id": data_meta.get("source_id"),
        "data_version": data_meta.get("data_version"),
        "dataset_revision": data_meta.get("dataset_revision"),
        "hf_commit_hash": data_meta.get("hf_commit_hash"),
        "download_manifest_path": download_meta.get("download_manifest_path"),
        "download_manifest_exists": bool(download_meta.get("download_manifest_exists")),
        "download_manifest_stale": bool(download_meta.get("download_manifest_stale")),
        "download_manifest_age_days": download_meta.get("download_manifest_age_days"),
        "download_manifest_download_time_utc": download_meta.get("download_time_utc"),
        "download_manifest_resolved_revision": download_meta.get("resolved_revision"),
        "download_manifest_source_id": download_meta.get("source_id"),
        "download_manifest_file_count": int(download_meta.get("file_count", 0)),
        "run_config": {
            "universe": args.universe,
            "symbols_file_path": symbols_manifest["symbols_file_path"],
            "symbols_file_canonical_path": symbols_manifest.get("symbols_file_canonical_path"),
            "symbols_file_sha1": symbols_manifest["symbols_file_sha1"],
            "symbols_count": int(symbols_manifest["symbols_count"]),
            "mode": args.mode,
            "external_constituents_file": path_to_project_rel_or_fail(project_root, external_path, "external_constituents_file") if external_path else None,
            "prices_path": path_to_project_rel_or_fail(project_root, prices_path, "prices_path"),
            "sec_filings_path": path_to_project_rel_or_fail(project_root, sec_path, "sec_filings_path") if sec_path.exists() else None,
            "output_path": path_to_project_rel_or_fail(project_root, output_path, "output_path"),
            "report_out_path": path_to_project_rel_or_fail(project_root, report_out_path, "report_out_path"),
            "stale_trading_days": int(args.stale_trading_days),
            "exit_grace_trading_days": int(args.exit_grace_trading_days),
            "start_date": to_iso_date(start_date),
            "end_date": to_iso_date(end_date),
        },
        "coverage_stats": {
            "trading_dates": int(len(trading_dates)),
            "date_min": to_iso_date(pd.Timestamp(trading_dates.min()) if len(trading_dates) else None),
            "date_max": to_iso_date(pd.Timestamp(trading_dates.max()) if len(trading_dates) else None),
            "rows_out": int(out.shape[0]),
            "symbols_out": int(out["symbol"].nunique()),
            "missing_symbols_count": int(len(missing_symbols)),
            "missing_symbols": missing_symbols[:50],
        },
        "external_vs_heuristic_usage": {
            "source_counts": source_counts,
            "external_rows": int(source_counts.get("external", 0) + source_counts.get("hybrid_external_override", 0)),
            "heuristic_rows": int(source_counts.get("heuristic", 0)),
        },
        "inferred_exit_counts": {
            "symbols_with_inferred_exit": int(len(inferred_exit_symbols)),
            "symbols_with_inferred_exit_sample": inferred_exit_symbols[:50],
            "sec_termination_symbol_count": int(len(sec_term_dates)),
        },
        "unresolved_suspicious": {
            "symbols_all_zero_membership_count": int(len(unresolved_symbols)),
            "symbols_all_zero_membership_sample": unresolved_symbols[:50],
        },
        "survivorship_disclosure": {
            "mode": args.mode,
            "heuristic_used": bool(args.mode in {"hybrid", "heuristic_only"}),
            "external_used": bool(args.mode in {"hybrid", "external_only"} and external_path is not None),
            "warning": (
                "Heuristic membership inference used for at least part of output; true constituent history is preferred."
                if args.mode in {"hybrid", "heuristic_only"}
                else ""
            ),
        },
    }
    report_out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved constituents history: {output_path}")
    print(f"Saved constituents report: {report_out_path}")
    print(f"Rows={out.shape[0]} symbols={out['symbol'].nunique()} dates={len(trading_dates)} mode={args.mode}")


if __name__ == "__main__":
    main()
