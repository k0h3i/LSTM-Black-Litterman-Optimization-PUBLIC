#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from manifest_gate import gate_canonical
from universe_utils import (
    load_data_version,
    load_symbols_manifest,
    panel_coverage_fingerprint,
    path_to_project_rel_or_fail,
    resolve_maybe_relative,
    symbols_set_from_manifest,
)


FACTOR_COLS = ["MKT", "MOM_252_21", "REV_21", "LOWVOL_63", "LIQ_63"]
FACTOR_META_VERSION = "v1_px5"


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def first_trading_day_each_month(dates: pd.Series) -> List[pd.Timestamp]:
    u = pd.Series(pd.to_datetime(dates, errors="coerce").dropna().dt.normalize().unique()).sort_values()
    out: List[pd.Timestamp] = []
    seen = set()
    for d in u.tolist():
        ym = f"{d.year:04d}-{d.month:02d}"
        if ym in seen:
            continue
        seen.add(ym)
        out.append(pd.Timestamp(d).normalize())
    return out


def zscore_series(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu = float(s.mean())
    sd = float(s.std(ddof=0))
    if not np.isfinite(sd) or sd < 1e-12:
        return pd.Series(np.zeros(len(s), dtype=np.float64), index=s.index)
    z = (s - mu) / sd
    z = z.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return z.astype(np.float64)


def select_active_symbols_for_date(
    day_df: pd.DataFrame,
    prev_active: Set[str],
    universe_size: int,
    enter_rank: int,
    exit_rank: int,
) -> Tuple[Set[str], Dict[str, str]]:
    if day_df.empty:
        return set(), {}
    day_df = day_df.sort_values("dv_roll", ascending=False).reset_index(drop=True).copy()
    day_df["rank"] = np.arange(1, len(day_df) + 1)
    rank_map = dict(zip(day_df["symbol"], day_df["rank"]))

    selected_reason: Dict[str, str] = {}
    keep = [s for s in prev_active if s in rank_map and rank_map[s] <= exit_rank]
    selected = list(keep)
    for s in keep:
        selected_reason[s] = "kept_exit_rule"

    entrants = [s for s in day_df.loc[day_df["rank"] <= enter_rank, "symbol"].tolist() if s not in selected]
    for s in entrants:
        if len(selected) >= universe_size:
            break
        selected.append(s)
        selected_reason[s] = "entered_enter_rule"

    if len(selected) < universe_size:
        for s in day_df["symbol"].tolist():
            if s in selected:
                continue
            selected.append(s)
            selected_reason[s] = "filled_capacity"
            if len(selected) >= universe_size:
                break

    if len(selected) > universe_size:
        selected = sorted(selected, key=lambda x: rank_map.get(x, 10**9))[:universe_size]
        selected_reason = {k: v for k, v in selected_reason.items() if k in set(selected)}
    return set(selected), selected_reason


def factor_long_short_return(g: pd.DataFrame, metric_col: str, ret_col: str = "log_return_1d") -> float:
    x = g[[metric_col, ret_col]].dropna()
    if x.shape[0] < 10:
        return 0.0
    q_lo = float(x[metric_col].quantile(0.2))
    q_hi = float(x[metric_col].quantile(0.8))
    long_vals = x.loc[x[metric_col] >= q_hi, ret_col]
    short_vals = x.loc[x[metric_col] <= q_lo, ret_col]
    if long_vals.empty or short_vals.empty:
        return 0.0
    return float(long_vals.mean() - short_vals.mean())


def to_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    kmap = {to_key(c): c for c in df.columns}
    for cand in candidates:
        c = kmap.get(to_key(cand))
        if c is not None:
            return c
    return None


def normalize_binary_flag(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype("int8")
    numeric = pd.to_numeric(s, errors="coerce")
    out = np.where(numeric.fillna(0.0).to_numpy(dtype=np.float64) > 0.0, 1, 0)
    return pd.Series(out, index=s.index, dtype="int8")


def normalize_split_events(path: Path) -> pd.DataFrame:
    src = pd.read_parquet(path).copy()
    if src.empty:
        return pd.DataFrame(columns=["symbol", "date", "split_multiplier"])

    sym_col = find_col(src, ["symbol", "ticker"])
    dt_col = find_col(src, ["report_date", "date", "ex_date", "split_date", "execution_date"])
    if sym_col is None or dt_col is None:
        raise ValueError(f"Could not infer symbol/date columns in split events: {path}")

    ratio_col = find_col(src, ["split_multiplier", "multiplier", "factor", "split_ratio", "ratio", "split_factor"])
    num_col = find_col(src, ["numerator", "num", "new_shares", "to_factor", "split_to"])
    den_col = find_col(src, ["denominator", "den", "old_shares", "from_factor", "split_from"])

    out = pd.DataFrame()
    out["symbol"] = src[sym_col].astype(str).str.upper()
    out["date"] = pd.to_datetime(src[dt_col], errors="coerce").dt.normalize()

    if ratio_col is not None:
        out["split_multiplier"] = pd.to_numeric(src[ratio_col], errors="coerce")
    elif num_col is not None and den_col is not None:
        num = pd.to_numeric(src[num_col], errors="coerce")
        den = pd.to_numeric(src[den_col], errors="coerce")
        out["split_multiplier"] = np.where(den > 0, num / den, np.nan)
    else:
        raise ValueError(
            f"Could not infer split ratio columns in split events: {path}. "
            "Need one ratio column or numerator/denominator pair."
        )

    out["split_multiplier"] = pd.to_numeric(out["split_multiplier"], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["symbol", "date", "split_multiplier"]).copy()
    out = out[out["split_multiplier"] > 0.0].copy()
    if out.empty:
        return pd.DataFrame(columns=["symbol", "date", "split_multiplier"])
    # Multiple split events on same day multiply.
    out = out.groupby(["symbol", "date"], as_index=False)["split_multiplier"].prod()
    return out.sort_values(["symbol", "date"]).reset_index(drop=True)


def normalize_dividend_events(path: Path) -> pd.DataFrame:
    src = pd.read_parquet(path).copy()
    if src.empty:
        return pd.DataFrame(columns=["symbol", "date", "dividend_cash"])

    sym_col = find_col(src, ["symbol", "ticker"])
    dt_col = find_col(src, ["report_date", "date", "ex_date", "dividend_date", "payment_date"])
    amt_col = find_col(src, ["dividend", "dividend_amount", "amount", "cash_amount", "value"])
    if sym_col is None or dt_col is None or amt_col is None:
        raise ValueError(f"Could not infer symbol/date/amount columns in dividend events: {path}")

    out = pd.DataFrame()
    out["symbol"] = src[sym_col].astype(str).str.upper()
    out["date"] = pd.to_datetime(src[dt_col], errors="coerce").dt.normalize()
    out["dividend_cash"] = pd.to_numeric(src[amt_col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["symbol", "date", "dividend_cash"]).copy()
    if out.empty:
        return pd.DataFrame(columns=["symbol", "date", "dividend_cash"])
    # Multiple dividend records on same day sum.
    out = out.groupby(["symbol", "date"], as_index=False)["dividend_cash"].sum()
    return out.sort_values(["symbol", "date"]).reset_index(drop=True)


def normalize_constituents(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".parquet":
        src = pd.read_parquet(path).copy()
    elif ext in {".csv", ".txt"}:
        src = pd.read_csv(path).copy()
    elif ext == ".json":
        src = pd.read_json(path).copy()
    else:
        raise ValueError(f"Unsupported constituents file extension: {path.suffix}")

    sym_col = find_col(src, ["symbol", "ticker"])
    dt_col = find_col(src, ["date", "report_date", "asof_date", "effective_date"])
    in_col = find_col(src, ["in_universe", "is_member", "member", "active"])
    if sym_col is None or dt_col is None:
        raise ValueError(f"Constituents file requires symbol/date columns: {path}")

    out = pd.DataFrame()
    out["symbol"] = src[sym_col].astype(str).str.upper()
    out["date"] = pd.to_datetime(src[dt_col], errors="coerce").dt.normalize()
    if in_col is None:
        out["in_universe"] = 1
    else:
        out["in_universe"] = normalize_binary_flag(src[in_col]).astype("int8")
    out = out.dropna(subset=["symbol", "date"]).copy()
    out["symbol"] = out["symbol"].astype(str).str.upper().str.strip()
    out["in_universe"] = normalize_binary_flag(out["in_universe"]).astype("int8")
    out = out[(out["symbol"] != "")].copy()
    out = out.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"Constituents file produced no valid symbol/date rows: {path}")
    vals = set(out["in_universe"].astype(int).unique().tolist())
    if not vals.issubset({0, 1}):
        raise ValueError(f"Constituents file has invalid in_universe values: {sorted(vals)}")
    return out


def build_constituent_members_map(constituents: pd.DataFrame, rebalance_dates: List[pd.Timestamp]) -> Dict[pd.Timestamp, Set[str]]:
    if constituents.empty or not rebalance_dates:
        return {}
    syms = pd.DataFrame({"symbol": sorted(constituents["symbol"].astype(str).str.upper().unique().tolist())})
    ds = pd.DataFrame({"date": pd.to_datetime(rebalance_dates, errors="coerce").normalize()})
    ds = ds.dropna(subset=["date"]).drop_duplicates(["date"]).copy()
    grid = syms.assign(_k=1).merge(ds.assign(_k=1), on="_k", how="inner").drop(columns=["_k"])
    grid["symbol"] = grid["symbol"].astype(str).str.upper()
    grid["date"] = pd.to_datetime(grid["date"], errors="coerce").dt.normalize()
    grid = grid.dropna(subset=["date"]).sort_values(["date", "symbol"]).reset_index(drop=True)

    c = constituents.copy()
    c["symbol"] = c["symbol"].astype(str).str.upper()
    c["date"] = pd.to_datetime(c["date"], errors="coerce").dt.normalize()
    c["in_universe"] = pd.to_numeric(c["in_universe"], errors="coerce").fillna(0).astype("int8")
    c = c.dropna(subset=["date"]).sort_values(["date", "symbol"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)

    asof = pd.merge_asof(grid, c, on="date", by="symbol", direction="backward")
    asof["in_universe"] = pd.to_numeric(asof["in_universe"], errors="coerce").fillna(0).astype("int8")
    out: Dict[pd.Timestamp, Set[str]] = {}
    for d, g in asof.groupby("date", sort=True):
        out[pd.Timestamp(d).normalize()] = set(g.loc[g["in_universe"] > 0, "symbol"].tolist())
    return out


def longest_gap_by_symbol(clean_df: pd.DataFrame) -> Dict[str, int]:
    if clean_df.empty:
        return {}
    trading_dates = pd.Series(clean_df["date"].dropna().sort_values().unique())
    idx_map = {pd.Timestamp(d).normalize(): i for i, d in enumerate(trading_dates)}
    out: Dict[str, int] = {}
    for sym, g in clean_df.groupby("symbol", sort=False):
        dts = pd.Series(g["date"].dropna().sort_values().unique()).tolist()
        if len(dts) < 2:
            out[str(sym)] = 0
            continue
        pos = sorted([idx_map[pd.Timestamp(d).normalize()] for d in dts if pd.Timestamp(d).normalize() in idx_map])
        if len(pos) < 2:
            out[str(sym)] = 0
            continue
        gaps = [max(0, pos[i] - pos[i - 1] - 1) for i in range(1, len(pos))]
        out[str(sym)] = int(max(gaps)) if gaps else 0
    return out


def resolve_constituents_report_path(project_root: Path, constituents_path: Optional[Path]) -> Optional[Path]:
    if constituents_path is None:
        return None
    stem = constituents_path.stem
    candidates = [
        constituents_path.with_name(f"{stem}_report.json"),
        constituents_path.parent / "constituents_history_report.json",
        project_root / "data" / "constituents_history_report.json",
    ]
    seen: set[str] = set()
    for c in candidates:
        k = str(c.resolve()) if c.exists() else str(c)
        if k in seen:
            continue
        seen.add(k)
        if c.exists():
            return c.resolve()
    return None


def trailing_log_return(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window=window, min_periods=window).sum()


def forward_log_return(s: pd.Series, horizon: int) -> pd.Series:
    return s.shift(-1).rolling(window=horizon, min_periods=horizon).sum().shift(-(horizon - 1))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build equity panel + dynamic universe schedule + factor returns/exposures."
    )
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--universe", type=str, required=True, help="Curated/staging subfolder label (e.g., equity).")
    p.add_argument("--symbols-file", type=str, required=True, help="Required symbols file (candidate universe).")
    p.add_argument("--return-mode", type=str, default="total", choices=["price", "total"])
    p.add_argument("--start-date", type=str, default=None, help="Inclusive YYYY-MM-DD lower bound for panel dates.")
    p.add_argument("--end-date", type=str, default=None, help="Inclusive YYYY-MM-DD upper bound for panel dates.")
    p.add_argument("--split-events-path", type=str, default=None, help="Optional path override for split events parquet.")
    p.add_argument("--dividend-events-path", type=str, default=None, help="Optional path override for dividend events parquet.")
    p.add_argument("--universe-policy", type=str, default="liquidity_hysteresis", choices=["liquidity_hysteresis", "constituent_history"])
    p.add_argument("--constituents-file", type=str, default=None, help="Required when --universe-policy constituent_history.")
    p.add_argument("--require-constituent-history", action="store_true", help="Fail unless constituent_history policy + file are provided.")
    p.add_argument("--universe-size", type=int, default=50)
    p.add_argument("--enter-rank", type=int, default=40)
    p.add_argument("--exit-rank", type=int, default=60)
    p.add_argument("--liquidity-window", type=int, default=63)
    p.add_argument("--time-steps", type=int, default=63)
    p.add_argument("--lookback", type=int, default=252)
    p.add_argument("--horizon", type=int, default=21)
    p.add_argument("--min-history-days", type=int, default=-1, help="-1 means auto=time_steps+lookback+horizon")
    p.add_argument("--dq-max-missing-rate", type=float, default=0.05)
    p.add_argument("--dq-max-zero-volume-rate", type=float, default=0.20)
    p.add_argument("--dq-max-longest-gap", type=int, default=20)
    p.add_argument("--dq-no-nonpositive-close", action="store_true", help="Exclude symbols with any non-positive close.")
    p.add_argument("--dq-min-active-symbols", type=int, default=20)
    p.add_argument("--dq-strict", action="store_true", help="Fail fast when any quality threshold is breached.")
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
    symbols_manifest = load_symbols_manifest(project_root, args.symbols_file)
    allowed = symbols_set_from_manifest(symbols_manifest)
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
    if args.return_mode == "price":
        print("[warn] return_mode=price overrides default total-return policy.")

    if args.require_constituent_history and args.universe_policy != "constituent_history":
        raise ValueError("--require-constituent-history requires --universe-policy constituent_history.")
    if args.universe_policy == "constituent_history" and not args.constituents_file:
        raise ValueError(
            "--constituents-file is required when --universe-policy constituent_history.\n"
            "Example: python src\\build_equity_factor_panel.py --universe equity --symbols-file configs\\us_equity_symbols.txt "
            "--universe-policy constituent_history --constituents-file data\\constituents_history.parquet"
        )

    constituents_path = None
    constituents_report_path = None
    constituents_df = pd.DataFrame(columns=["symbol", "date", "in_universe"])
    if args.constituents_file:
        constituents_path = resolve_maybe_relative(project_root, args.constituents_file)
        if not constituents_path.exists():
            raise FileNotFoundError(f"--constituents-file not found: {constituents_path}")
        constituents_df = normalize_constituents(constituents_path)
        constituents_report_path = resolve_constituents_report_path(project_root, constituents_path)

    min_history_days = (
        int(args.time_steps) + int(args.lookback) + int(args.horizon)
        if int(args.min_history_days) < 0
        else int(args.min_history_days)
    )

    raw_path = project_root / "data" / "stock_prices.parquet"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw stock prices: {raw_path}")
    try:
        raw_all = pd.read_parquet(raw_path, columns=["symbol", "report_date", "close", "volume"]).copy()
        date_col = "report_date"
    except Exception:
        try:
            raw_all = pd.read_parquet(raw_path, columns=["symbol", "date", "close", "volume"]).copy()
            date_col = "date"
        except Exception as exc:
            raise ValueError(
                "stock_prices.parquet missing required date column for factor panel build "
                "(expected one of: report_date, date)."
            ) from exc
    raw_all["symbol"] = raw_all["symbol"].astype(str).str.upper()
    raw_all = raw_all[raw_all["symbol"].isin(allowed)].copy()
    if raw_all.empty:
        raise ValueError("No rows remained after symbols-file filtering.")

    if date_col != "date":
        raw_all = raw_all.rename(columns={date_col: "date"})
    raw_all["date"] = pd.to_datetime(raw_all["date"], errors="coerce").dt.normalize()
    raw_all["close"] = pd.to_numeric(raw_all["close"], errors="coerce")
    raw_all["volume"] = pd.to_numeric(raw_all["volume"], errors="coerce")
    start_date = None
    end_date = None
    if args.start_date:
        start_date = pd.to_datetime(args.start_date, errors="coerce")
        if pd.isna(start_date):
            raise ValueError(f"Invalid --start-date '{args.start_date}'. Expected YYYY-MM-DD.")
        start_date = pd.Timestamp(start_date).normalize()
    if args.end_date:
        end_date = pd.to_datetime(args.end_date, errors="coerce")
        if pd.isna(end_date):
            raise ValueError(f"Invalid --end-date '{args.end_date}'. Expected YYYY-MM-DD.")
        end_date = pd.Timestamp(end_date).normalize()
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError(f"Invalid date range: --start-date {start_date.date()} is after --end-date {end_date.date()}.")
    raw_window_for_quality = raw_all.copy()
    if start_date is not None:
        raw_window_for_quality = raw_window_for_quality[raw_window_for_quality["date"] >= start_date].copy()
    if end_date is not None:
        raw_window_for_quality = raw_window_for_quality[raw_window_for_quality["date"] <= end_date].copy()
    if raw_window_for_quality.empty:
        raise ValueError(
            "No rows remained after date filtering. "
            f"start_date={start_date.strftime('%Y-%m-%d') if start_date is not None else None}, "
            f"end_date={end_date.strftime('%Y-%m-%d') if end_date is not None else None}"
        )

    raw_quality_clean = raw_window_for_quality.dropna(subset=["date", "close", "volume"]).copy()
    raw_quality_clean = raw_quality_clean[raw_quality_clean["close"] > 0.0].copy()
    raw_quality_clean = (
        raw_quality_clean.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    )
    if raw_quality_clean.empty:
        raise ValueError("No usable rows after basic cleaning (date/close/volume).")

    longest_gap_map = longest_gap_by_symbol(raw_quality_clean)
    quality_rows: List[Dict[str, object]] = []
    for sym, g in raw_window_for_quality.groupby("symbol", sort=False):
        missing_any_rate = float(g[["date", "close", "volume"]].isna().any(axis=1).mean())
        zero_or_missing_vol_rate = float(((g["volume"].isna()) | (g["volume"] <= 0.0)).mean())
        nonpositive_close_count = int(((g["close"] <= 0.0) & g["close"].notna()).sum())
        gd = g["date"].dropna()
        duplicate_dates_count = int(gd.duplicated(keep=False).sum())
        duplicate_dates_rate = float(duplicate_dates_count / max(1, int(gd.shape[0])))
        quality_rows.append(
            {
                "symbol": str(sym),
                "n_rows_raw": int(g.shape[0]),
                "missing_any_rate": missing_any_rate,
                "zero_or_missing_volume_rate": zero_or_missing_vol_rate,
                "nonpositive_close_count": nonpositive_close_count,
                "duplicate_dates_count": duplicate_dates_count,
                "duplicate_dates_rate": duplicate_dates_rate,
                "longest_gap_trading_days": int(longest_gap_map.get(str(sym), 0)),
            }
        )
    quality_df = pd.DataFrame(quality_rows).sort_values("symbol").reset_index(drop=True)

    exclusions_rows: List[Dict[str, object]] = []
    excluded_symbols: Set[str] = set()
    for row in quality_df.to_dict(orient="records"):
        sym = str(row["symbol"])
        if float(row["missing_any_rate"]) > float(args.dq_max_missing_rate):
            excluded_symbols.add(sym)
            exclusions_rows.append(
                {
                    "symbol": sym,
                    "rule_id": "max_missing_rate",
                    "threshold": float(args.dq_max_missing_rate),
                    "observed_value": float(row["missing_any_rate"]),
                    "excluded_at_stage": "quality_gate",
                }
            )
        if float(row["zero_or_missing_volume_rate"]) > float(args.dq_max_zero_volume_rate):
            excluded_symbols.add(sym)
            exclusions_rows.append(
                {
                    "symbol": sym,
                    "rule_id": "max_zero_volume_rate",
                    "threshold": float(args.dq_max_zero_volume_rate),
                    "observed_value": float(row["zero_or_missing_volume_rate"]),
                    "excluded_at_stage": "quality_gate",
                }
            )
        if int(row["longest_gap_trading_days"]) > int(args.dq_max_longest_gap):
            excluded_symbols.add(sym)
            exclusions_rows.append(
                {
                    "symbol": sym,
                    "rule_id": "max_longest_gap",
                    "threshold": int(args.dq_max_longest_gap),
                    "observed_value": int(row["longest_gap_trading_days"]),
                    "excluded_at_stage": "quality_gate",
                }
            )
        if bool(args.dq_no_nonpositive_close) and int(row["nonpositive_close_count"]) > 0:
            excluded_symbols.add(sym)
            exclusions_rows.append(
                {
                    "symbol": sym,
                    "rule_id": "no_nonpositive_close",
                    "threshold": 0,
                    "observed_value": int(row["nonpositive_close_count"]),
                    "excluded_at_stage": "quality_gate",
                }
            )

    curated_dir = project_root / "curated" / args.universe
    safe_mkdir(curated_dir)
    exclusions_path = curated_dir / "exclusions.csv"
    quality_csv_path = curated_dir / "quality_by_symbol.csv"
    exclusions_df = pd.DataFrame(
        exclusions_rows,
        columns=["symbol", "rule_id", "threshold", "observed_value", "excluded_at_stage"],
    )
    exclusions_df.to_csv(exclusions_path, index=False)
    quality_df.to_csv(quality_csv_path, index=False)

    raw = raw_all.dropna(subset=["date", "close", "volume"]).copy()
    raw = raw[raw["close"] > 0.0].copy()
    raw = raw.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)
    if excluded_symbols:
        raw = raw[~raw["symbol"].isin(excluded_symbols)].copy()
        print(f"[warn] excluded {len(excluded_symbols)} symbols by quality gates (see {exclusions_path}).")
    if args.dq_strict and not exclusions_df.empty:
        raise ValueError(
            f"Quality gates failed in strict mode; {exclusions_df.shape[0]} rule violations. "
            f"See {exclusions_path}."
        )
    if raw.empty:
        raise RuntimeError("All symbols excluded by quality gates; no data remains.")

    split_events_path = (
        resolve_maybe_relative(project_root, args.split_events_path)
        if args.split_events_path
        else (project_root / "data" / "stock_split_events.parquet").resolve()
    )
    dividend_events_path = (
        resolve_maybe_relative(project_root, args.dividend_events_path)
        if args.dividend_events_path
        else (project_root / "data" / "stock_dividend_events.parquet").resolve()
    )
    if args.return_mode == "total" and not split_events_path.exists():
        raise FileNotFoundError(f"Missing split events file for return-mode=total: {split_events_path}")
    if args.return_mode == "total" and not dividend_events_path.exists():
        raise FileNotFoundError(f"Missing dividend events file for return-mode=total: {dividend_events_path}")

    split_events = (
        normalize_split_events(split_events_path)
        if split_events_path.exists()
        else pd.DataFrame(columns=["symbol", "date", "split_multiplier"])
    )
    dividend_events = (
        normalize_dividend_events(dividend_events_path)
        if dividend_events_path.exists()
        else pd.DataFrame(columns=["symbol", "date", "dividend_cash"])
    )

    raw = raw.merge(split_events, on=["symbol", "date"], how="left")
    raw = raw.merge(dividend_events, on=["symbol", "date"], how="left")
    raw["split_multiplier"] = pd.to_numeric(raw["split_multiplier"], errors="coerce").fillna(1.0)
    raw["split_multiplier"] = np.where(raw["split_multiplier"] > 0.0, raw["split_multiplier"], 1.0)
    raw["dividend_cash"] = pd.to_numeric(raw["dividend_cash"], errors="coerce").fillna(0.0)

    prev_close = raw.groupby("symbol")["close"].shift(1)
    raw["log_return_price_1d"] = np.log(raw["close"] / prev_close)

    prev_adj_close = prev_close / raw["split_multiplier"]
    gross_total = (raw["close"] + raw["dividend_cash"]) / prev_adj_close
    gross_total = np.where(np.isfinite(gross_total) & (gross_total > 0.0), gross_total, np.nan)
    raw["log_return_total_1d"] = np.log(gross_total)
    raw["log_return_1d"] = raw["log_return_total_1d"] if args.return_mode == "total" else raw["log_return_price_1d"]

    raw["dollar_volume"] = raw["close"] * raw["volume"]
    raw["dv_roll"] = (
        raw.groupby("symbol")["dollar_volume"]
        .rolling(window=int(args.liquidity_window), min_periods=max(20, int(args.liquidity_window) // 2))
        .mean()
        .reset_index(level=0, drop=True)
    )
    raw["hist_count"] = raw.groupby("symbol").cumcount() + 1

    raw["ret_21"] = raw.groupby("symbol")["log_return_1d"].transform(lambda s: trailing_log_return(s, 21))
    raw["ret_252"] = raw.groupby("symbol")["log_return_1d"].transform(lambda s: trailing_log_return(s, 252))
    raw["mom_252_21"] = raw["ret_252"] - raw["ret_21"]
    raw["rev_21"] = -raw["ret_21"]
    raw["vol_63"] = (
        raw.groupby("symbol")["log_return_1d"]
        .rolling(window=63, min_periods=40)
        .std(ddof=0)
        .reset_index(level=0, drop=True)
    )
    raw["liq_63"] = np.log1p(np.maximum(raw["dv_roll"], 0.0))

    raw["fwd_logret_price"] = raw.groupby("symbol")["log_return_price_1d"].transform(
        lambda s: forward_log_return(s, int(args.horizon))
    )
    raw["fwd_logret_total"] = raw.groupby("symbol")["log_return_total_1d"].transform(
        lambda s: forward_log_return(s, int(args.horizon))
    )
    raw["fwd_logret"] = raw["fwd_logret_total"] if args.return_mode == "total" else raw["fwd_logret_price"]

    raw_window = raw.copy()
    if start_date is not None:
        raw_window = raw_window[raw_window["date"] >= start_date].copy()
    if end_date is not None:
        raw_window = raw_window[raw_window["date"] <= end_date].copy()
    if raw_window.empty:
        raise RuntimeError(
            "No rows remained for output window after feature construction. "
            f"start_date={start_date.strftime('%Y-%m-%d') if start_date is not None else None}, "
            f"end_date={end_date.strftime('%Y-%m-%d') if end_date is not None else None}"
        )

    upstream_panel_path = curated_dir / "panel_with_macro.parquet"
    upstream_panel_report_path = project_root / "reports" / args.universe / "panel_with_macro_quality.json"
    macro_included_in_panel = False
    macro_lag_trading_days = None
    macro_cols_available: List[str] = []
    macro_source_paths: Dict[str, str] = {}
    if upstream_panel_path.exists() and upstream_panel_report_path.exists():
        try:
            up_report = json.loads(upstream_panel_report_path.read_text(encoding="utf-8"))
            macro_cols_available = list(up_report.get("macro_cols_available") or up_report.get("macro_columns") or [])
            macro_lag_raw = up_report.get("macro_lag_trading_days", up_report.get("macro_lag"))
            if macro_lag_raw is not None:
                try:
                    macro_lag_trading_days = int(macro_lag_raw)
                except Exception:
                    macro_lag_trading_days = None
            macro_source_paths = {
                str(k): str(v) for k, v in (up_report.get("macro_source_paths") or {}).items()
            }
            if macro_cols_available:
                panel_macro = pd.read_parquet(upstream_panel_path, columns=["date"] + macro_cols_available).copy()
                panel_macro["date"] = pd.to_datetime(panel_macro["date"], errors="coerce").dt.normalize()
                panel_macro = panel_macro.dropna(subset=["date"]).sort_values("date")
                panel_macro = panel_macro.groupby("date", as_index=False)[macro_cols_available].first()
                raw_window = raw_window.merge(panel_macro, on="date", how="left")
                macro_included_in_panel = True
        except Exception:
            macro_included_in_panel = False
            macro_lag_trading_days = None
            macro_cols_available = []
            macro_source_paths = {}

    rebalance_dates = first_trading_day_each_month(raw_window["date"])
    members_map: Dict[pd.Timestamp, Set[str]] = {}
    if args.universe_policy == "constituent_history":
        members_map = build_constituent_members_map(constituents_df, rebalance_dates)
    prev_active: Set[str] = set()
    selected_by_rebalance: Dict[pd.Timestamp, Set[str]] = {}
    schedule_rows: List[Dict[str, object]] = []
    membership_rows: List[Dict[str, object]] = []
    active_counts: List[Tuple[pd.Timestamp, int]] = []
    for d in rebalance_dates:
        day_base = raw_window[raw_window["date"] == d].copy()
        if day_base.empty:
            continue

        members = set(day_base["symbol"].tolist())
        if args.universe_policy == "constituent_history":
            members = members_map.get(pd.Timestamp(d).normalize(), set())

        day_base["rank"] = np.nan
        rankable = day_base[np.isfinite(day_base["dv_roll"])].sort_values("dv_roll", ascending=False).copy()
        if not rankable.empty:
            day_base.loc[rankable.index, "rank"] = np.arange(1, rankable.shape[0] + 1, dtype=np.int64)

        block_reason = pd.Series("", index=day_base.index, dtype="object")
        eligible = pd.Series(True, index=day_base.index, dtype="bool")
        if args.universe_policy == "constituent_history":
            not_member = ~day_base["symbol"].isin(members)
            eligible = eligible & (~not_member)
            block_reason = np.where(not_member & (block_reason == ""), "not_in_constituent_history", block_reason)
        insufficient_history = day_base["hist_count"] < min_history_days
        eligible = eligible & (~insufficient_history)
        block_reason = np.where(insufficient_history & (block_reason == ""), "insufficient_history", block_reason)
        bad_dv = ~(np.isfinite(day_base["dv_roll"]) & (day_base["dv_roll"] > 0.0))
        eligible = eligible & (~bad_dv)
        block_reason = np.where(bad_dv & (block_reason == ""), "bad_dv_roll", block_reason)
        day_base["eligible"] = eligible.astype("int8")
        day_base["block_reason"] = block_reason

        day_eligible = day_base[day_base["eligible"] == 1].copy()
        active, selected_reason = select_active_symbols_for_date(
            day_df=day_eligible,
            prev_active=prev_active,
            universe_size=int(args.universe_size),
            enter_rank=int(args.enter_rank),
            exit_rank=int(args.exit_rank),
        )
        active_counts.append((pd.Timestamp(d).normalize(), len(active)))
        selected_by_rebalance[pd.Timestamp(d).normalize()] = set(active)

        for _, row in day_base.sort_values(["rank", "symbol"], na_position="last").iterrows():
            sym = str(row["symbol"])
            is_eligible = bool(int(row["eligible"]))
            is_active = sym in active
            if is_active:
                action = "stay" if sym in prev_active else "enter"
                reason = selected_reason.get(sym, "selected")
            else:
                if not is_eligible:
                    action = "blocked"
                    reason = str(row["block_reason"] or "ineligible")
                elif sym in prev_active:
                    action = "exit"
                    reason = "dropped_exit_rule_or_capacity"
                else:
                    action = "blocked"
                    reason = "eligible_not_selected"
            membership_rows.append(
                {
                    "date": pd.Timestamp(d).normalize(),
                    "symbol": sym,
                    "rank": int(row["rank"]) if np.isfinite(row["rank"]) else None,
                    "dv_roll": float(row["dv_roll"]) if np.isfinite(row["dv_roll"]) else np.nan,
                    "eligible": int(is_eligible),
                    "active_universe": int(is_active),
                    "action": action,
                    "reason": reason,
                }
            )

        prev_active = set(active)
        for s in sorted(active):
            schedule_rows.append({"date": d, "symbol": s, "active_universe": 1})

    schedule = pd.DataFrame(schedule_rows)
    if schedule.empty:
        raise RuntimeError("Dynamic universe schedule is empty; check symbols and history thresholds.")
    low_active = [(d, n) for (d, n) in active_counts if n < int(args.dq_min_active_symbols)]
    if low_active:
        sample = ", ".join([f"{pd.Timestamp(d).strftime('%Y-%m-%d')}:{n}" for d, n in low_active[:5]])
        raise RuntimeError(
            f"Active-universe floor violated (<{args.dq_min_active_symbols}) on {len(low_active)} rebalance dates. "
            f"Examples: {sample}"
        )
    schedule["date"] = pd.to_datetime(schedule["date"]).dt.normalize()
    schedule["symbol"] = schedule["symbol"].astype(str).str.upper()
    schedule = schedule.sort_values(["date", "symbol"]).reset_index(drop=True)

    # Expand monthly rebalance selections to daily active-universe membership so
    # factor_daily uses trading-day cadence (horizon=21 => 21 trading days).
    trading_calendar = pd.DatetimeIndex(
        sorted(pd.to_datetime(raw_window["date"], errors="coerce").dropna().dt.normalize().unique())
    )
    rebalance_sorted = sorted(selected_by_rebalance.keys())
    schedule_daily_rows: List[Dict[str, object]] = []
    if not rebalance_sorted:
        raise RuntimeError("No rebalance selections found; cannot build daily active-universe schedule.")
    for j, rb_date in enumerate(rebalance_sorted):
        next_rb = rebalance_sorted[j + 1] if j + 1 < len(rebalance_sorted) else (trading_calendar[-1] + pd.Timedelta(days=1))
        day_mask = (trading_calendar >= rb_date) & (trading_calendar < next_rb)
        days = trading_calendar[day_mask]
        active_syms = sorted(selected_by_rebalance.get(rb_date, set()))
        for day in days:
            for sym in active_syms:
                schedule_daily_rows.append(
                    {
                        "date": pd.Timestamp(day).normalize(),
                        "symbol": str(sym).upper(),
                        "active_universe": 1,
                        "rebalance_date": pd.Timestamp(rb_date).normalize(),
                    }
                )

    schedule_daily = pd.DataFrame(schedule_daily_rows)
    if schedule_daily.empty:
        raise RuntimeError("Daily active-universe schedule is empty after monthly expansion.")
    schedule_daily["date"] = pd.to_datetime(schedule_daily["date"]).dt.normalize()
    schedule_daily["rebalance_date"] = pd.to_datetime(schedule_daily["rebalance_date"]).dt.normalize()
    schedule_daily["symbol"] = schedule_daily["symbol"].astype(str).str.upper()
    schedule_daily = schedule_daily.sort_values(["date", "symbol"]).reset_index(drop=True)

    membership_log = pd.DataFrame(membership_rows)
    membership_log["date"] = pd.to_datetime(membership_log["date"]).dt.normalize()
    membership_log = membership_log.sort_values(["date", "rank", "symbol"], na_position="last").reset_index(drop=True)

    panel = raw_window.merge(schedule_daily, on=["date", "symbol"], how="left")
    panel["active_universe"] = panel["active_universe"].fillna(0).astype("int8")
    panel["rebalance_date"] = pd.to_datetime(panel["rebalance_date"], errors="coerce").dt.normalize()

    active_daily = panel[panel["active_universe"] == 1].copy()
    factor_rows: List[Dict[str, object]] = []
    for d, g in active_daily.groupby("date", sort=True):
        g = g.copy()
        g = g[np.isfinite(g["log_return_1d"])].copy()
        if g.empty:
            continue
        dv = np.where(np.isfinite(g["dollar_volume"]) & (g["dollar_volume"] > 0), g["dollar_volume"], np.nan)
        if np.isfinite(dv).sum() > 0:
            w = np.nan_to_num(dv, nan=float(np.nanmean(dv)))
            w = w / np.sum(w)
            mkt = float(np.dot(w, g["log_return_1d"].to_numpy(dtype=np.float64)))
        else:
            mkt = float(g["log_return_1d"].mean())
        factor_rows.append(
            {
                "date": pd.Timestamp(d).normalize(),
                "MKT": mkt,
                "MOM_252_21": factor_long_short_return(g, "mom_252_21", ret_col="log_return_1d"),
                "REV_21": factor_long_short_return(g, "rev_21", ret_col="log_return_1d"),
                "LOWVOL_63": factor_long_short_return(g.assign(lowvol_metric=-g["vol_63"]), "lowvol_metric", ret_col="log_return_1d"),
                "LIQ_63": factor_long_short_return(g, "liq_63", ret_col="log_return_1d"),
            }
        )
    factor_daily = pd.DataFrame(factor_rows).sort_values("date").reset_index(drop=True)

    expo = active_daily[["date", "symbol", "mom_252_21", "rev_21", "vol_63", "liq_63"]].copy()
    expo["beta_mkt"] = 1.0
    expo["beta_mom"] = expo.groupby("date")["mom_252_21"].transform(zscore_series)
    expo["beta_rev"] = expo.groupby("date")["rev_21"].transform(zscore_series)
    expo["beta_lowvol"] = -expo.groupby("date")["vol_63"].transform(zscore_series)
    expo["beta_liq"] = expo.groupby("date")["liq_63"].transform(zscore_series)
    expo = expo[["date", "symbol", "beta_mkt", "beta_mom", "beta_rev", "beta_lowvol", "beta_liq"]].copy()
    expo = expo.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    expo = expo.sort_values(["date", "symbol"]).reset_index(drop=True)

    panel_path = curated_dir / "panel_with_macro.parquet"
    schedule_path = curated_dir / "universe_schedule.parquet"
    schedule_daily_path = curated_dir / "universe_schedule_daily.parquet"
    factor_daily_path = curated_dir / "factor_daily.parquet"
    factor_expo_path = curated_dir / "factor_exposures.parquet"
    membership_log_path = curated_dir / "universe_membership_log.parquet"
    factor_meta_path = curated_dir / "factor_meta.json"
    snapshot_path = curated_dir / "universe_snapshot.json"
    report_path = curated_dir / "universe_quality_report.json"

    panel.to_parquet(panel_path, index=False)
    schedule.to_parquet(schedule_path, index=False)
    schedule_daily.to_parquet(schedule_daily_path, index=False)
    factor_daily.to_parquet(factor_daily_path, index=False)
    expo.to_parquet(factor_expo_path, index=False)
    membership_log.to_parquet(membership_log_path, index=False)

    factor_meta = {
        "factor_meta_version": FACTOR_META_VERSION,
        "factor_set": "px5",
        "factor_columns": FACTOR_COLS,
        "return_mode": args.return_mode,
        "factor_return_definitions": {
            "MKT": "Dollar-volume weighted mean of active-universe daily log returns.",
            "MOM_252_21": "Long-short (top20%-bottom20%) on mom_252_21, where mom_252_21=ret_252-ret_21.",
            "REV_21": "Long-short on rev_21, where rev_21=-ret_21.",
            "LOWVOL_63": "Long-short on lowvol_metric=-vol_63.",
            "LIQ_63": "Long-short on liq_63=log1p(dv_roll).",
        },
        "exposure_recipe": {
            "method": "cross_sectional_zscore_by_date",
            "inputs": {
                "beta_mkt": "constant 1.0",
                "beta_mom": "zscore(mom_252_21)",
                "beta_rev": "zscore(rev_21)",
                "beta_lowvol": "-zscore(vol_63)",
                "beta_liq": "zscore(liq_63)",
            },
            "intercept": False,
        },
        "windows": {
            "ret_21": 21,
            "ret_252": 252,
            "vol_63": 63,
            "liquidity_window": int(args.liquidity_window),
            "horizon": int(args.horizon),
        },
        "factor_index_cadence": "daily_trading_days",
    }
    factor_meta_path.write_text(json.dumps(factor_meta, indent=2), encoding="utf-8")

    panel_keys = panel[["symbol", "date"]].drop_duplicates()
    split_unmatched = 0
    div_unmatched = 0
    if not split_events.empty:
        split_unmatched = int(
            split_events.merge(panel_keys, on=["symbol", "date"], how="left", indicator=True)["_merge"].eq("left_only").sum()
        )
    if not dividend_events.empty:
        div_unmatched = int(
            dividend_events.merge(panel_keys, on=["symbol", "date"], how="left", indicator=True)["_merge"].eq("left_only").sum()
        )

    panel_fp = panel_coverage_fingerprint(panel, symbol_col="symbol", date_col="date")
    active_symbols = sorted(set(schedule["symbol"].tolist()))
    dq_violations_by_rule = (
        exclusions_df.groupby("rule_id").size().astype(int).to_dict() if not exclusions_df.empty else {}
    )
    candidate_report_path = curated_dir / "candidate_universe_report.json"
    candidate_table_path = curated_dir / "candidate_universe_ranked.parquet"
    sector_map_path = curated_dir / "sector_map.parquet"
    candidate_report_ref = (
        path_to_project_rel_or_fail(project_root, candidate_report_path, "candidate_report_path")
        if candidate_report_path.exists()
        else None
    )
    candidate_table_ref = (
        path_to_project_rel_or_fail(project_root, candidate_table_path, "candidate_table_path")
        if candidate_table_path.exists()
        else None
    )
    sector_map_ref = (
        path_to_project_rel_or_fail(project_root, sector_map_path, "sector_map_path")
        if sector_map_path.exists()
        else None
    )
    candidate_size_target = None
    candidate_size_selected = None
    if candidate_report_path.exists():
        try:
            candidate_payload = json.loads(candidate_report_path.read_text(encoding="utf-8"))
            candidate_size_target = (
                int(candidate_payload["candidate_size_target"])
                if candidate_payload.get("candidate_size_target") is not None
                else None
            )
            candidate_size_selected = (
                int(candidate_payload["candidate_size_selected"])
                if candidate_payload.get("candidate_size_selected") is not None
                else None
            )
        except Exception:
            candidate_size_target = None
            candidate_size_selected = None
    surv_limitation = (
        "Constituent-history source not provided; survivorship/delisting bias may remain."
        if args.universe_policy != "constituent_history"
        else ""
    )
    snapshot = {
        "path_style": "project_relative_v1",
        "phase_label": data_meta.get("phase_label"),
        "phase_epoch": data_meta.get("phase_epoch"),
        "universe": args.universe,
        "symbols_file_path": symbols_manifest["symbols_file_path"],
        "symbols_file_canonical_path": symbols_manifest.get("symbols_file_canonical_path"),
        "symbols_file_sha1": symbols_manifest["symbols_file_sha1"],
        "symbols_count": symbols_manifest["symbols_count"],
        "source_id": data_meta.get("source_id"),
        "dataset_revision": data_meta.get("dataset_revision"),
        "return_mode": args.return_mode,
        "start_date": start_date.strftime("%Y-%m-%d") if start_date is not None else None,
        "end_date": end_date.strftime("%Y-%m-%d") if end_date is not None else None,
        "uses_split_adjusted_returns": bool(args.return_mode == "total"),
        "uses_dividend_adjusted_returns": bool(args.return_mode == "total"),
        "return_mode_warning": "return_mode=price selected; total-return policy overridden"
        if args.return_mode == "price"
        else "",
        "download_manifest_path": download_meta.get("download_manifest_path"),
        "download_manifest_exists": bool(download_meta.get("download_manifest_exists")),
        "download_manifest_stale": bool(download_meta.get("download_manifest_stale")),
        "download_manifest_age_days": download_meta.get("download_manifest_age_days"),
        "download_manifest_download_time_utc": download_meta.get("download_time_utc"),
        "download_manifest_resolved_revision": download_meta.get("resolved_revision"),
        "download_manifest_source_id": download_meta.get("source_id"),
        "download_manifest_file_count": int(download_meta.get("file_count", 0)),
        "universe_policy": args.universe_policy,
        "constituents_file": path_to_project_rel_or_fail(project_root, constituents_path, "constituents_file") if constituents_path else None,
        "constituents_report_path": path_to_project_rel_or_fail(project_root, constituents_report_path, "constituents_report_path") if constituents_report_path else None,
        "survivorship_limitation": surv_limitation,
        "active_symbol_count": len(active_symbols),
        "active_symbols": active_symbols,
        "schedule_path": path_to_project_rel_or_fail(project_root, schedule_path, "schedule_path"),
        "schedule_daily_path": path_to_project_rel_or_fail(project_root, schedule_daily_path, "schedule_daily_path"),
        "membership_log_path": path_to_project_rel_or_fail(project_root, membership_log_path, "membership_log_path"),
        "factor_meta_path": path_to_project_rel_or_fail(project_root, factor_meta_path, "factor_meta_path"),
        "exclusions_path": path_to_project_rel_or_fail(project_root, exclusions_path, "exclusions_path"),
        "candidate_universe_report_path": candidate_report_ref,
        "candidate_universe_table_path": candidate_table_ref,
        "sector_map_path": sector_map_ref,
        "candidate_size_target": candidate_size_target,
        "candidate_size_selected": candidate_size_selected,
        "macro_included_in_panel": bool(macro_included_in_panel),
        "macro_lag_trading_days": int(macro_lag_trading_days) if macro_lag_trading_days is not None else None,
        "macro_cols_available": macro_cols_available,
        "macro_source_paths": macro_source_paths,
        "dq_violations_by_rule": dq_violations_by_rule,
        "panel_fingerprint": panel_fp,
    }
    snapshot_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    report = {
        "path_style": "project_relative_v1",
        "phase_label": data_meta.get("phase_label"),
        "phase_epoch": data_meta.get("phase_epoch"),
        "universe": args.universe,
        "symbols_file_path": symbols_manifest["symbols_file_path"],
        "symbols_file_canonical_path": symbols_manifest.get("symbols_file_canonical_path"),
        "symbols_file_sha1": symbols_manifest["symbols_file_sha1"],
        "symbols_count": symbols_manifest["symbols_count"],
        "source_id": data_meta.get("source_id"),
        "data_version": data_meta.get("data_version"),
        "dataset_revision": data_meta.get("dataset_revision"),
        "hf_commit_hash": data_meta.get("hf_commit_hash"),
        "download_manifest_path": download_meta.get("download_manifest_path"),
        "download_manifest_exists": bool(download_meta.get("download_manifest_exists")),
        "download_manifest_stale": bool(download_meta.get("download_manifest_stale")),
        "download_manifest_age_days": download_meta.get("download_manifest_age_days"),
        "download_manifest_warning": download_meta.get("download_manifest_warning"),
        "download_manifest_download_time_utc": download_meta.get("download_time_utc"),
        "download_manifest_resolved_revision": download_meta.get("resolved_revision"),
        "download_manifest_source_id": download_meta.get("source_id"),
        "download_manifest_file_count": int(download_meta.get("file_count", 0)),
        "raw_path": path_to_project_rel_or_fail(project_root, raw_path, "raw_path"),
        "split_events_path": path_to_project_rel_or_fail(project_root, split_events_path, "split_events_path"),
        "dividend_events_path": path_to_project_rel_or_fail(project_root, dividend_events_path, "dividend_events_path"),
        "constituents_file": path_to_project_rel_or_fail(project_root, constituents_path, "constituents_file") if constituents_path else None,
        "constituents_report_path": path_to_project_rel_or_fail(project_root, constituents_report_path, "constituents_report_path") if constituents_report_path else None,
        "panel_path": path_to_project_rel_or_fail(project_root, panel_path, "panel_path"),
        "schedule_path": path_to_project_rel_or_fail(project_root, schedule_path, "schedule_path"),
        "schedule_daily_path": path_to_project_rel_or_fail(project_root, schedule_daily_path, "schedule_daily_path"),
        "membership_log_path": path_to_project_rel_or_fail(project_root, membership_log_path, "membership_log_path"),
        "factor_daily_path": path_to_project_rel_or_fail(project_root, factor_daily_path, "factor_daily_path"),
        "factor_exposures_path": path_to_project_rel_or_fail(project_root, factor_expo_path, "factor_exposures_path"),
        "factor_meta_path": path_to_project_rel_or_fail(project_root, factor_meta_path, "factor_meta_path"),
        "quality_by_symbol_path": path_to_project_rel_or_fail(project_root, quality_csv_path, "quality_by_symbol_path"),
        "exclusions_path": path_to_project_rel_or_fail(project_root, exclusions_path, "exclusions_path"),
        "candidate_universe_report_path": candidate_report_ref,
        "candidate_universe_table_path": candidate_table_ref,
        "sector_map_path": sector_map_ref,
        "candidate_size_target": candidate_size_target,
        "candidate_size_selected": candidate_size_selected,
        "macro_included_in_panel": bool(macro_included_in_panel),
        "macro_lag_trading_days": int(macro_lag_trading_days) if macro_lag_trading_days is not None else None,
        "macro_cols_available": macro_cols_available,
        "macro_source_paths": macro_source_paths,
        "return_mode": args.return_mode,
        "start_date": start_date.strftime("%Y-%m-%d") if start_date is not None else None,
        "end_date": end_date.strftime("%Y-%m-%d") if end_date is not None else None,
        "uses_split_adjusted_returns": bool(args.return_mode == "total"),
        "uses_dividend_adjusted_returns": bool(args.return_mode == "total"),
        "return_mode_warning": "return_mode=price selected; total-return policy overridden"
        if args.return_mode == "price"
        else "",
        "split_event_rows": int(split_events.shape[0]),
        "dividend_event_rows": int(dividend_events.shape[0]),
        "split_event_unmatched_rows": split_unmatched,
        "dividend_event_unmatched_rows": div_unmatched,
        "pct_rows_with_split_adjustment": float((panel["split_multiplier"] != 1.0).mean()),
        "pct_rows_with_dividend_cash": float((panel["dividend_cash"] != 0.0).mean()),
        "n_rows_panel": int(panel.shape[0]),
        "n_rows_schedule": int(schedule.shape[0]),
        "n_rows_schedule_daily": int(schedule_daily.shape[0]),
        "n_rows_membership_log": int(membership_log.shape[0]),
        "n_rows_factor_daily": int(factor_daily.shape[0]),
        "n_rows_factor_exposures": int(expo.shape[0]),
        "n_rebalance_dates": int(len(rebalance_dates)),
        "min_history_days": int(min_history_days),
        "universe_size": int(args.universe_size),
        "enter_rank": int(args.enter_rank),
        "exit_rank": int(args.exit_rank),
        "factors": FACTOR_COLS,
        "universe_policy": args.universe_policy,
        "quality_gate_config": {
            "dq_max_missing_rate": float(args.dq_max_missing_rate),
            "dq_max_zero_volume_rate": float(args.dq_max_zero_volume_rate),
            "dq_max_longest_gap": int(args.dq_max_longest_gap),
            "dq_no_nonpositive_close": bool(args.dq_no_nonpositive_close),
            "dq_min_active_symbols": int(args.dq_min_active_symbols),
            "dq_strict": bool(args.dq_strict),
        },
        "excluded_symbols_count": int(len(excluded_symbols)),
        "excluded_symbols": sorted(excluded_symbols),
        "dq_violations_by_rule": dq_violations_by_rule,
        "panel_fingerprint": panel_fp,
        "survivorship_limitation": {
            "universe_policy": args.universe_policy,
            "require_constituent_history": bool(args.require_constituent_history),
            "constituent_history_provided": bool(constituents_path),
            "constituents_report_path": path_to_project_rel_or_fail(project_root, constituents_report_path, "constituents_report_path") if constituents_report_path else None,
            "limitation_note": surv_limitation,
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved panel: {panel_path}")
    print(f"Saved schedule: {schedule_path}")
    print(f"Saved membership log: {membership_log_path}")
    print(f"Saved factor daily: {factor_daily_path}")
    print(f"Saved factor exposures: {factor_expo_path}")
    print(f"Saved factor meta: {factor_meta_path}")
    print(f"Saved exclusions: {exclusions_path}")
    print(f"Saved universe snapshot: {snapshot_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
