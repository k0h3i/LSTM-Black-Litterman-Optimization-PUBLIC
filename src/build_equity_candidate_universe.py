#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from manifest_gate import gate_canonical
from universe_utils import load_data_version, path_to_project_rel_or_fail, resolve_maybe_relative


US_COUNTRY_KEYS = {"US", "USA", "UNITEDSTATES", "UNITEDSTATESOFAMERICA"}


@dataclass(frozen=True)
class ChosenColumns:
    symbol: str
    date: str
    close: Optional[str] = None
    volume: Optional[str] = None
    shares_outstanding: Optional[str] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    country: Optional[str] = None
    profile_report_date: Optional[str] = None


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def to_key(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def normalize_symbol_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.upper().str.strip()


def normalize_country_key(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        text = ""
    else:
        text = str(value)
    return "".join(ch for ch in text.upper() if ch.isalnum())


def infer_column(df: pd.DataFrame, candidates: Sequence[str], field_name: str) -> str:
    key_map = {to_key(c): c for c in df.columns}
    for cand in candidates:
        got = key_map.get(to_key(cand))
        if got is not None:
            return got
    raise ValueError(
        f"Missing required columns. Expected one of: {list(candidates)}. "
        f"Found: {list(df.columns)}"
    )


def infer_optional_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    key_map = {to_key(c): c for c in df.columns}
    for cand in candidates:
        got = key_map.get(to_key(cand))
        if got is not None:
            return got
    return None


def parse_date_arg(value: Optional[str], arg_name: str) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Invalid {arg_name} '{value}'. Expected YYYY-MM-DD.")
    return pd.Timestamp(ts).normalize()


def to_iso(ts: Optional[pd.Timestamp]) -> Optional[str]:
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def file_meta(project_root: Path, path: Path) -> Dict[str, object]:
    p = path.expanduser().resolve()
    if not p.exists():
        return {
            "path": path_to_project_rel_or_fail(project_root, p, f"input_file:{p.name}"),
            "exists": False,
            "size_bytes": None,
            "mtime_iso": None,
        }
    mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
    return {
        "path": path_to_project_rel_or_fail(project_root, p, f"input_file:{p.name}"),
        "exists": True,
        "size_bytes": int(p.stat().st_size),
        "mtime_iso": mtime.isoformat().replace("+00:00", "Z"),
    }


def load_prices(path: Path) -> Tuple[pd.DataFrame, ChosenColumns]:
    if not path.exists():
        raise FileNotFoundError(f"Prices file not found: {path}")
    df = pd.read_parquet(path).copy()
    c_symbol = infer_column(df, ["symbol", "ticker", "Symbol", "Ticker"], "symbol")
    c_date = infer_column(df, ["date", "Date", "timestamp", "Datetime", "dt", "report_date"], "date")
    c_close = infer_column(
        df,
        ["close", "Close", "px_close", "price", "last", "adj_close", "Adj Close"],
        "close",
    )
    c_volume = infer_column(df, ["volume", "Volume", "vol", "share_volume"], "volume")

    out = pd.DataFrame(
        {
            "symbol": normalize_symbol_series(df[c_symbol]),
            "date": pd.to_datetime(df[c_date], errors="coerce").dt.normalize(),
            "close": pd.to_numeric(df[c_close], errors="coerce"),
            "volume": pd.to_numeric(df[c_volume], errors="coerce"),
        }
    )
    out = out.dropna(subset=["symbol", "date", "close", "volume"]).copy()
    out = out[(out["symbol"] != "") & (out["close"] > 0.0) & (out["volume"] >= 0.0)].copy()
    out = out.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    if out.empty:
        raise ValueError("No usable rows in prices after cleaning.")

    cols = ChosenColumns(symbol=c_symbol, date=c_date, close=c_close, volume=c_volume)
    return out, cols


def load_shares(path: Path) -> Tuple[pd.DataFrame, ChosenColumns]:
    if not path.exists():
        raise FileNotFoundError(f"Shares file not found: {path}")
    df = pd.read_parquet(path).copy()
    c_symbol = infer_column(df, ["symbol", "ticker", "Symbol", "Ticker"], "symbol")
    c_date = infer_column(df, ["date", "Date", "report_date", "timestamp", "Datetime", "dt"], "date")
    c_shares = infer_column(
        df,
        ["shares_outstanding", "SharesOutstanding", "shares", "share_count", "sharesOutstanding"],
        "shares_outstanding",
    )
    out = pd.DataFrame(
        {
            "symbol": normalize_symbol_series(df[c_symbol]),
            "date": pd.to_datetime(df[c_date], errors="coerce").dt.normalize(),
            "shares_outstanding": pd.to_numeric(df[c_shares], errors="coerce"),
        }
    )
    out = out.dropna(subset=["symbol", "date", "shares_outstanding"]).copy()
    out = out[(out["symbol"] != "") & (out["shares_outstanding"] > 0.0)].copy()
    out = out.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    cols = ChosenColumns(symbol=c_symbol, date=c_date, shares_outstanding=c_shares)
    return out, cols


def load_profile(path: Path) -> Tuple[pd.DataFrame, ChosenColumns]:
    if not path.exists():
        raise FileNotFoundError(f"Profile file not found: {path}")
    df = pd.read_parquet(path).copy()
    c_symbol = infer_column(df, ["symbol", "ticker", "Symbol", "Ticker"], "symbol")
    c_sector = infer_optional_column(df, ["sector", "Sector"])
    c_industry = infer_optional_column(df, ["industry", "Industry"])
    c_country = infer_optional_column(df, ["country", "Country"])
    c_pdate = infer_optional_column(
        df,
        ["profile_report_date", "report_date", "asOfDate", "date", "Date", "updated", "last_updated"],
    )

    out = pd.DataFrame({"symbol": normalize_symbol_series(df[c_symbol])})
    out["sector"] = df[c_sector] if c_sector is not None else ""
    out["industry"] = df[c_industry] if c_industry is not None else ""
    out["country"] = df[c_country] if c_country is not None else ""
    out["profile_report_date"] = (
        pd.to_datetime(df[c_pdate], errors="coerce").dt.normalize() if c_pdate is not None else pd.NaT
    )
    out["_row_id"] = np.arange(len(out), dtype=np.int64)
    out = out[out["symbol"].astype(str).str.strip() != ""].copy()
    out = out.reset_index(drop=True)
    cols = ChosenColumns(
        symbol=c_symbol,
        date=c_pdate or "",
        sector=c_sector,
        industry=c_industry,
        country=c_country,
        profile_report_date=c_pdate,
    )
    return out, cols


def latest_asof_rows(
    df: pd.DataFrame,
    as_of_date: pd.Timestamp,
    date_col: str,
    symbol_col: str = "symbol",
) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.copy()
    if date_col not in work.columns:
        return work.sort_values(["symbol", "_row_id"]).drop_duplicates([symbol_col], keep="last")
    if pd.api.types.is_datetime64_any_dtype(work[date_col]) and work[date_col].notna().any():
        with_dates = work[work[date_col].notna() & (work[date_col] <= as_of_date)].copy()
        return (
            with_dates.sort_values([symbol_col, date_col, "_row_id"])
            .drop_duplicates([symbol_col], keep="last")
            .reset_index(drop=True)
        )
    return (
        work.sort_values([symbol_col, "_row_id"])
        .drop_duplicates([symbol_col], keep="last")
        .reset_index(drop=True)
    )


def rank_pct(s: pd.Series) -> pd.Series:
    return s.rank(method="average", pct=True).astype(np.float64)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build Top-N US equity candidate universe using liquidity+market-cap composite scoring."
    )
    ap.add_argument("--project-root", type=str, default=None)
    ap.add_argument("--universe", type=str, required=True)
    ap.add_argument("--candidate-size", type=int, default=300)
    ap.add_argument("--as-of-date", type=str, default=None)
    ap.add_argument("--prices-path", type=str, default="data/stock_prices.parquet")
    ap.add_argument("--shares-path", type=str, default="data/stock_shares_outstanding.parquet")
    ap.add_argument("--profile-path", type=str, default="data/stock_profile.parquet")
    ap.add_argument("--symbols-out", type=str, default="configs/us_equity_symbols_top300.txt")
    ap.add_argument("--candidate-table-out", type=str, default=None)
    ap.add_argument("--candidate-report-out", type=str, default=None)
    ap.add_argument("--sector-map-out", type=str, default=None)
    ap.add_argument("--sector-map-csv-out", type=str, default=None)
    ap.add_argument("--min-history-days", type=int, default=252)
    ap.add_argument("--min-price", type=float, default=5.0)
    ap.add_argument("--min-adv-usd", type=float, default=10_000_000.0)
    ap.add_argument("--stale-trading-days", type=int, default=63)
    ap.add_argument("--weight-liquidity", type=float, default=0.70)
    ap.add_argument("--weight-mcap", type=float, default=0.30)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument(
        "--allow-missing-manifest",
        action="store_true",
        help="Dev escape hatch: allow missing data/download_manifest.json.",
    )
    ap.add_argument(
        "--require-fresh",
        action="store_true",
        help="Treat stale canonical manifest as blocking.",
    )
    ap.add_argument(
        "--download-manifest-max-age-days",
        type=int,
        default=30,
        help="Staleness threshold (days). Set 0 to disable staleness checks.",
    )
    return ap.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    if args.candidate_size <= 0:
        raise ValueError("--candidate-size must be > 0.")
    if args.weight_liquidity < 0 or args.weight_mcap < 0:
        raise ValueError("Weights must be non-negative.")
    if args.weight_liquidity + args.weight_mcap <= 0:
        raise ValueError("At least one scoring weight must be > 0.")

    project_root = (
        infer_project_root_from_this_file()
        if args.project_root is None
        else Path(args.project_root).expanduser().resolve()
    )
    data_meta = load_data_version(project_root)
    max_age_days = int(args.download_manifest_max_age_days)
    max_age_opt = None if max_age_days <= 0 else max_age_days
    _, dm_warnings = gate_canonical(
        manifest_path=project_root / "data" / "download_manifest.json",
        allow_missing_manifest=bool(args.allow_missing_manifest),
        require_fresh=bool(args.require_fresh),
        max_age_days=max_age_opt,
    )
    for w in dm_warnings:
        logging.warning("data ingress checks: %s", w)

    prices_path = resolve_maybe_relative(project_root, args.prices_path)
    shares_path = resolve_maybe_relative(project_root, args.shares_path)
    profile_path = resolve_maybe_relative(project_root, args.profile_path)
    symbols_out = resolve_maybe_relative(project_root, args.symbols_out)
    if not shares_path.exists():
        raise FileNotFoundError(
            "Missing required table stock_shares_outstanding.parquet for "
            "build_equity_candidate_universe.py. Re-materialize canonical with shares "
            "or update script requirements."
        )

    curated_dir = project_root / "curated" / str(args.universe).strip()
    candidate_table_out = (
        resolve_maybe_relative(project_root, args.candidate_table_out)
        if args.candidate_table_out
        else (curated_dir / "candidate_universe_ranked.parquet").resolve()
    )
    candidate_report_out = (
        resolve_maybe_relative(project_root, args.candidate_report_out)
        if args.candidate_report_out
        else (curated_dir / "candidate_universe_report.json").resolve()
    )
    sector_map_out = (
        resolve_maybe_relative(project_root, args.sector_map_out)
        if args.sector_map_out
        else (curated_dir / "sector_map.parquet").resolve()
    )
    sector_map_csv_out = (
        resolve_maybe_relative(project_root, args.sector_map_csv_out)
        if args.sector_map_csv_out
        else (curated_dir / "sector_map.csv").resolve()
    )

    safe_mkdir(symbols_out.parent)
    safe_mkdir(candidate_table_out.parent)
    safe_mkdir(candidate_report_out.parent)
    safe_mkdir(sector_map_out.parent)
    safe_mkdir(sector_map_csv_out.parent)

    prices, prices_cols = load_prices(prices_path)
    shares, shares_cols = load_shares(shares_path)
    profile, profile_cols = load_profile(profile_path)

    trading_dates = pd.DatetimeIndex(sorted(prices["date"].dropna().unique()))
    if len(trading_dates) == 0:
        raise ValueError("No trading dates available from prices.")

    as_of_requested = parse_date_arg(args.as_of_date, "--as-of-date")
    if as_of_requested is None:
        as_of_date = pd.Timestamp(trading_dates.max()).normalize()
    else:
        idx = int(trading_dates.searchsorted(as_of_requested, side="right") - 1)
        if idx < 0:
            raise ValueError(
                f"--as-of-date {as_of_requested.strftime('%Y-%m-%d')} is earlier than first trading date "
                f"{pd.Timestamp(trading_dates.min()).strftime('%Y-%m-%d')}."
            )
        as_of_date = pd.Timestamp(trading_dates[idx]).normalize()

    asof_idx = int(trading_dates.searchsorted(as_of_date, side="right") - 1)
    date_to_idx = {pd.Timestamp(d).normalize(): i for i, d in enumerate(trading_dates)}

    prices_sorted = prices.sort_values(["symbol", "date"]).copy()
    prices_sorted["dollar_volume"] = prices_sorted["close"] * prices_sorted["volume"]
    prices_sorted["adtv_63"] = (
        prices_sorted.groupby("symbol")["dollar_volume"]
        .rolling(window=63, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    all_symbols = sorted(prices_sorted["symbol"].unique().tolist())
    prices_pre = prices_sorted[prices_sorted["date"] <= as_of_date].copy()
    history = prices_pre.groupby("symbol", as_index=False).size().rename(columns={"size": "history_days"})
    last_price = (
        prices_pre.sort_values(["symbol", "date"])
        .drop_duplicates(["symbol"], keep="last")
        .rename(columns={"date": "last_price_date", "close": "close_asof", "adtv_63": "adtv_63_asof"})
    )
    last_price = last_price[["symbol", "last_price_date", "close_asof", "adtv_63_asof"]].copy()

    shares_pre = shares[shares["date"] <= as_of_date].copy()
    shares_last = (
        shares_pre.sort_values(["symbol", "date"])
        .drop_duplicates(["symbol"], keep="last")
        .rename(columns={"shares_outstanding": "shares_asof"})
    )
    shares_last = shares_last[["symbol", "shares_asof"]].copy()

    profile_asof = latest_asof_rows(profile, as_of_date=as_of_date, date_col="profile_report_date")
    profile_asof = profile_asof[["symbol", "sector", "industry", "country", "profile_report_date"]].copy()

    audit = pd.DataFrame({"symbol": all_symbols})
    audit = audit.merge(last_price, on="symbol", how="left")
    audit = audit.merge(history, on="symbol", how="left")
    audit = audit.merge(shares_last, on="symbol", how="left")
    audit = audit.merge(profile_asof, on="symbol", how="left")

    audit["history_days"] = pd.to_numeric(audit["history_days"], errors="coerce").fillna(0).astype(np.int64)
    audit["close_asof"] = pd.to_numeric(audit["close_asof"], errors="coerce")
    audit["adtv_63_asof"] = pd.to_numeric(audit["adtv_63_asof"], errors="coerce")
    audit["shares_asof"] = pd.to_numeric(audit["shares_asof"], errors="coerce")
    audit["mcap_asof"] = audit["close_asof"] * audit["shares_asof"]
    audit["last_price_date"] = pd.to_datetime(audit["last_price_date"], errors="coerce").dt.normalize()
    audit["profile_report_date"] = pd.to_datetime(audit["profile_report_date"], errors="coerce").dt.normalize()

    audit["stale_trading_days"] = np.nan
    has_price = audit["last_price_date"].notna()
    if has_price.any():
        stale_vals = audit.loc[has_price, "last_price_date"].map(lambda d: asof_idx - int(date_to_idx[pd.Timestamp(d).normalize()]))
        audit.loc[has_price, "stale_trading_days"] = stale_vals.to_numpy(dtype=np.float64)

    country_key = audit["country"].map(normalize_country_key)
    audit["is_us"] = country_key.isin(US_COUNTRY_KEYS).astype(np.int8)
    country_missing = country_key.eq("")

    audit["eligible_history"] = (audit["history_days"] >= int(args.min_history_days)).astype(np.int8)
    audit["eligible_price"] = (audit["close_asof"] >= float(args.min_price)).astype(np.int8)
    audit["eligible_adv"] = (audit["adtv_63_asof"] >= float(args.min_adv_usd)).astype(np.int8)
    audit["eligible_stale"] = (
        audit["stale_trading_days"].notna() & (audit["stale_trading_days"] <= float(args.stale_trading_days))
    ).astype(np.int8)
    audit["eligible_shares"] = (audit["shares_asof"] > 0.0).astype(np.int8)
    audit["eligible_us"] = (audit["is_us"] == 1).astype(np.int8)

    cond_no_price = ~has_price
    cond_hist = ~cond_no_price & (audit["eligible_history"] == 0)
    cond_price = ~cond_no_price & ~cond_hist & (audit["eligible_price"] == 0)
    cond_adv = ~cond_no_price & ~cond_hist & ~cond_price & (audit["eligible_adv"] == 0)
    cond_stale = ~cond_no_price & ~cond_hist & ~cond_price & ~cond_adv & (audit["eligible_stale"] == 0)
    cond_shares = ~cond_no_price & ~cond_hist & ~cond_price & ~cond_adv & ~cond_stale & (audit["eligible_shares"] == 0)
    cond_non_us = (
        ~cond_no_price
        & ~cond_hist
        & ~cond_price
        & ~cond_adv
        & ~cond_stale
        & ~cond_shares
        & (audit["eligible_us"] == 0)
    )

    audit["exclude_reason"] = np.select(
        [cond_no_price, cond_hist, cond_price, cond_adv, cond_stale, cond_shares, cond_non_us],
        [
            "NO_PRICES_ASOF",
            "INSUFFICIENT_HISTORY",
            "LOW_PRICE",
            "LOW_ADV",
            "STALE",
            "MISSING_SHARES",
            "NON_US_OR_UNKNOWN_COUNTRY",
        ],
        default="",
    )
    audit["eligible"] = (
        (audit["eligible_history"] == 1)
        & (audit["eligible_price"] == 1)
        & (audit["eligible_adv"] == 1)
        & (audit["eligible_stale"] == 1)
        & (audit["eligible_shares"] == 1)
        & (audit["eligible_us"] == 1)
    ).astype(np.int8)

    audit["liq_score"] = np.nan
    audit["cap_score"] = np.nan
    audit["composite"] = np.nan
    audit["rank"] = np.nan

    eligible_mask = audit["eligible"] == 1
    if eligible_mask.any():
        liq_base = np.log1p(np.maximum(audit.loc[eligible_mask, "adtv_63_asof"].astype(np.float64), 0.0))
        cap_base = np.log1p(np.maximum(audit.loc[eligible_mask, "mcap_asof"].astype(np.float64), 0.0))
        audit.loc[eligible_mask, "liq_score"] = rank_pct(liq_base).to_numpy(dtype=np.float64)
        audit.loc[eligible_mask, "cap_score"] = rank_pct(cap_base).to_numpy(dtype=np.float64)

        w_liq = float(args.weight_liquidity)
        w_cap = float(args.weight_mcap)
        audit.loc[eligible_mask, "composite"] = (
            w_liq * audit.loc[eligible_mask, "liq_score"] + w_cap * audit.loc[eligible_mask, "cap_score"]
        )

    eligible_ranked = audit[eligible_mask].copy()
    if not eligible_ranked.empty:
        eligible_ranked = eligible_ranked.sort_values(
            ["composite", "liq_score", "cap_score", "symbol"],
            ascending=[False, False, False, True],
            kind="mergesort",
        ).reset_index(drop=True)
    selected = eligible_ranked.head(int(args.candidate_size)).copy()
    if not selected.empty:
        selected["rank"] = np.arange(1, len(selected) + 1, dtype=np.int64)
        rank_map = dict(zip(selected["symbol"], selected["rank"]))
        audit["rank"] = audit["symbol"].map(rank_map).astype(float)

    selected_symbols = selected["symbol"].tolist()
    selected_count = int(len(selected_symbols))

    if args.strict and selected_count < int(args.candidate_size):
        logging.error(
            "Strict underfill: selected %d < target %d. eligible=%d total_symbols_seen=%d",
            selected_count,
            int(args.candidate_size),
            int(eligible_mask.sum()),
            int(len(all_symbols)),
        )
        raise SystemExit(1)
    if (not args.strict) and selected_count < int(args.candidate_size):
        logging.warning(
            "Underfilled candidate set: selected %d < target %d. Writing artifacts anyway.",
            selected_count,
            int(args.candidate_size),
        )

    manifest_text = "\n".join(selected_symbols) + ("\n" if selected_symbols else "")
    symbols_out.write_text(manifest_text, encoding="utf-8")
    symbols_sha1 = file_sha1(symbols_out)

    profile_for_sector = latest_asof_rows(profile, as_of_date=as_of_date, date_col="profile_report_date")
    profile_for_sector = profile_for_sector[["symbol", "sector", "industry", "country", "profile_report_date"]].copy()
    sector_map = pd.DataFrame({"symbol": selected_symbols}).merge(profile_for_sector, on="symbol", how="left")
    sector_map["sector"] = sector_map["sector"].replace({None: "", np.nan: ""}).astype(str).str.strip()
    sector_map["industry"] = sector_map["industry"].replace({None: "", np.nan: ""}).astype(str).str.strip()
    sector_map["country"] = sector_map["country"].replace({None: "", np.nan: ""}).astype(str).str.strip()
    sector_map["sector"] = np.where(sector_map["sector"] == "", "UNKNOWN", sector_map["sector"])
    sector_map["industry"] = np.where(sector_map["industry"] == "", "UNKNOWN", sector_map["industry"])
    sector_map["country"] = np.where(sector_map["country"] == "", "UNKNOWN", sector_map["country"])
    sector_map["sector_missing"] = (sector_map["sector"] == "UNKNOWN").astype(np.int8)
    sector_map["industry_missing"] = (sector_map["industry"] == "UNKNOWN").astype(np.int8)
    sector_map["profile_report_date"] = pd.to_datetime(sector_map["profile_report_date"], errors="coerce").dt.normalize()
    sector_map = sector_map[
        ["symbol", "sector", "industry", "country", "profile_report_date", "sector_missing", "industry_missing"]
    ].copy()

    audit = audit[
        [
            "symbol",
            "last_price_date",
            "history_days",
            "stale_trading_days",
            "close_asof",
            "adtv_63_asof",
            "shares_asof",
            "mcap_asof",
            "is_us",
            "eligible_history",
            "eligible_price",
            "eligible_adv",
            "eligible_stale",
            "eligible_shares",
            "eligible_us",
            "eligible",
            "exclude_reason",
            "liq_score",
            "cap_score",
            "composite",
            "rank",
        ]
    ].copy()
    audit = audit.sort_values(["rank", "symbol"], ascending=[True, True], na_position="last", kind="mergesort")
    audit.to_parquet(candidate_table_out, index=False, engine="pyarrow")
    sector_map.to_parquet(sector_map_out, index=False, engine="pyarrow")
    sector_map.to_csv(sector_map_csv_out, index=False, encoding="utf-8")

    top_sectors_df = (
        sector_map.groupby("sector", as_index=False)["symbol"]
        .count()
        .rename(columns={"symbol": "count"})
        .sort_values(["count", "sector"], ascending=[False, True], kind="mergesort")
    )
    top_sectors = top_sectors_df.to_dict(orient="records")

    excluded_reasons = audit.loc[audit["eligible"] == 0, "exclude_reason"].fillna("")
    count_reason = excluded_reasons.value_counts().to_dict()
    n_eligible = int((audit["eligible"] == 1).sum())
    pct_us_eligible = float(audit.loc[audit["eligible"] == 1, "is_us"].mean()) if n_eligible > 0 else 0.0
    pct_us_selected = float(sector_map["country"].map(normalize_country_key).isin(US_COUNTRY_KEYS).mean()) if selected_count > 0 else 0.0
    missing_country_count = int(
        ((audit["eligible"] == 0) & (audit["exclude_reason"] == "NON_US_OR_UNKNOWN_COUNTRY") & country_missing).sum()
    )
    non_us_count = int(
        ((audit["eligible"] == 0) & (audit["exclude_reason"] == "NON_US_OR_UNKNOWN_COUNTRY") & (~country_missing)).sum()
    )

    report = {
        "path_style": "project_relative_v1",
        "phase_label": data_meta.get("phase_label"),
        "phase_epoch": data_meta.get("phase_epoch"),
        "source_id": data_meta.get("source_id"),
        "data_version": data_meta.get("data_version"),
        "dataset_revision": data_meta.get("dataset_revision"),
        "hf_commit_hash": data_meta.get("hf_commit_hash"),
        "universe": str(args.universe),
        "candidate_size_target": int(args.candidate_size),
        "candidate_size_selected": selected_count,
        "as_of_date": to_iso(as_of_date),
        "as_of_date_requested": to_iso(as_of_requested),
        "prices_date_max": to_iso(pd.Timestamp(prices["date"].max()).normalize()),
        "thresholds": {
            "min_history_days": int(args.min_history_days),
            "min_price": float(args.min_price),
            "min_adv_usd": float(args.min_adv_usd),
            "stale_trading_days": int(args.stale_trading_days),
            "weight_liquidity": float(args.weight_liquidity),
            "weight_mcap": float(args.weight_mcap),
        },
        "counts": {
            "total_symbols_seen": int(len(all_symbols)),
            "eligible_after_all_screens": n_eligible,
            "selected": selected_count,
            "excluded_missing_shares": int(count_reason.get("MISSING_SHARES", 0)),
            "excluded_low_adv": int(count_reason.get("LOW_ADV", 0)),
            "excluded_stale": int(count_reason.get("STALE", 0)),
            "excluded_low_price": int(count_reason.get("LOW_PRICE", 0)),
            "excluded_insufficient_history": int(count_reason.get("INSUFFICIENT_HISTORY", 0)),
            "excluded_no_prices_asof": int(count_reason.get("NO_PRICES_ASOF", 0)),
            "excluded_non_us_or_unknown_country": int(count_reason.get("NON_US_OR_UNKNOWN_COUNTRY", 0)),
            "excluded_non_us": non_us_count,
            "excluded_missing_country": missing_country_count,
        },
        "pct_us_eligible": pct_us_eligible,
        "pct_us_selected": pct_us_selected,
        "symbols_file_path": path_to_project_rel_or_fail(project_root, symbols_out, "symbols_out"),
        "symbols_file_sha1": symbols_sha1,
        "input_files": {
            "prices": file_meta(project_root, prices_path),
            "shares": file_meta(project_root, shares_path),
            "profile": file_meta(project_root, profile_path),
        },
        "chosen_columns": {
            "prices": {
                "symbol": prices_cols.symbol,
                "date": prices_cols.date,
                "close": prices_cols.close,
                "volume": prices_cols.volume,
            },
            "shares": {
                "symbol": shares_cols.symbol,
                "date": shares_cols.date,
                "shares_outstanding": shares_cols.shares_outstanding,
            },
            "profile": {
                "symbol": profile_cols.symbol,
                "sector": profile_cols.sector,
                "industry": profile_cols.industry,
                "country": profile_cols.country,
                "profile_report_date": profile_cols.profile_report_date,
            },
        },
        "candidate_table_path": path_to_project_rel_or_fail(project_root, candidate_table_out, "candidate_table_out"),
        "sector_map_path": path_to_project_rel_or_fail(project_root, sector_map_out, "sector_map_out"),
        "sector_map_csv_path": path_to_project_rel_or_fail(project_root, sector_map_csv_out, "sector_map_csv_out"),
        "sector_coverage": {
            "pct_with_sector": float((sector_map["sector"] != "UNKNOWN").mean()) if selected_count > 0 else 0.0,
            "unknown_sector_count": int((sector_map["sector"] == "UNKNOWN").sum()),
            "top_sectors": top_sectors,
        },
    }
    candidate_report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logging.info("As-of date: %s", to_iso(as_of_date))
    logging.info("Total symbols seen: %d", len(all_symbols))
    logging.info("Eligible symbols: %d", n_eligible)
    logging.info("Selected symbols: %d", selected_count)
    logging.info("Wrote symbols: %s", symbols_out)
    logging.info("Wrote candidate table: %s", candidate_table_out)
    logging.info("Wrote candidate report: %s", candidate_report_out)
    logging.info("Wrote sector map parquet: %s", sector_map_out)
    logging.info("Wrote sector map csv: %s", sector_map_csv_out)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        logging.error("Candidate universe build failed: %s", exc)
        raise
