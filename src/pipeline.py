#!/usr/bin/env python3
r"""
src/pipeline.py - Phase 1 data pipeline (explicit universe + symbols manifest)

Layout:

project-root/
  data/           # raw parquet (never modified)
  staging/
    <universe>/   # staged prices for the explicitly selected universe
    macro/        # staged macro tables (treasury, FX, VIX from FRED)
  curated/
    <universe>/
  reports/
    <universe>/
    macro/
  configs/
  src/
    pipeline.py

Commands:
- stage        : stages ONLY stock_prices.parquet for the chosen universe.
- stage_macro  : stages macro tables into staging/macro/:
                 - daily_treasury_yield (typed, numeric, %->decimal)
                 - treasury_features (spreads + deltas)
                 - exchange_rate (typed, numeric)
                 - optional VIX from FRED (VIXCLS) if --pull-vix-fred is set
- curate       : builds curated/<universe>/panel_with_macro.parquet (returns/targets).
                 Macro join is mandatory in current protocol and enforced for curate/all.
                 Macro coverage quality gate fails if coverage < --macro-min-coverage.

Examples:
  python src/pipeline.py stage --universe equity --symbols-file configs/us_equity_symbols.txt
  python src/pipeline.py stage_macro --universe equity --symbols-file configs/us_equity_symbols.txt --pull-vix-fred
  python src/pipeline.py curate --universe equity --symbols-file configs/us_equity_symbols.txt --with-macro --macro-lag 1
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
import sys
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from universe_utils import (
    load_data_version,
    load_symbols_manifest,
    path_to_project_rel,
    symbols_set_from_manifest,
)

try:
    import pyarrow.parquet as pq  # type: ignore
except Exception:  # pragma: no cover
    pq = None


# -----------------------------
# Logging
# -----------------------------
def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# -----------------------------
# Helpers
# -----------------------------
_SNAKE_RE_1 = re.compile(r"(.)([A-Z][a-z]+)")
_SNAKE_RE_2 = re.compile(r"([a-z0-9])([A-Z])")


def to_snake_case(s: str) -> str:
    s = s.strip().replace(" ", "_").replace("-", "_")
    s = _SNAKE_RE_1.sub(r"\1_\2", s)
    s = _SNAKE_RE_2.sub(r"\1_\2", s)
    s = re.sub(r"__+", "_", s)
    return s.lower()


def json_default(o):
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def list_parquet_files(data_dir: Path) -> List[Path]:
    return sorted([p for p in data_dir.glob("*.parquet") if p.is_file()])


def read_parquet(path: Path, columns: Optional[List[str]] = None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    safe_mkdir(path.parent)
    df.to_parquet(path, index=False, compression="snappy")


def _max_true_streak(mask: pd.Series) -> int:
    vals = mask.fillna(False).astype(bool).to_numpy()
    best = 0
    cur = 0
    for v in vals:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def _ffill_column_stats(pre: pd.Series, post: pd.Series) -> Dict[str, Any]:
    pre_na = pre.isna()
    post_na = post.isna()
    filled = pre_na & (~post_na)
    return {
        "pre_missing_rate": float(pre_na.mean()),
        "post_missing_rate": float(post_na.mean()),
        "ffill_fill_rate": float(filled.mean()),
        "pre_nan_streak_max": _max_true_streak(pre_na),
        "post_nan_streak_max": _max_true_streak(post_na),
        "ffill_streak_max": _max_true_streak(filled),
    }


def _summarize_ffill(pre_df: pd.DataFrame, post_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for c in pre_df.columns:
        out[c] = _ffill_column_stats(pre_df[c], post_df[c])
    return out


# -----------------------------
# Config
# -----------------------------
@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path

    @property
    def raw_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def staging_dir(self) -> Path:
        return self.project_root / "staging"

    @property
    def curated_dir(self) -> Path:
        return self.project_root / "curated"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"


def universe_paths(cfg: PipelineConfig, universe: str) -> Tuple[Path, Path]:
    return cfg.staging_dir / universe, cfg.curated_dir / universe


def macro_paths(cfg: PipelineConfig) -> Tuple[Path, Path]:
    return cfg.staging_dir / "macro", cfg.reports_dir / "macro"


def resolve_universe_symbols(symbols_manifest: Dict[str, object]) -> Set[str]:
    return symbols_set_from_manifest(symbols_manifest)


# -----------------------------
# Manifest (optional)
# -----------------------------
def build_manifest(cfg: PipelineConfig) -> pd.DataFrame:
    files = list_parquet_files(cfg.raw_dir)
    rows: List[Dict[str, Any]] = []
    for f in files:
        meta: Dict[str, Any] = {
            "file_name": f.name,
            "file_path": path_to_project_rel(cfg.project_root, f),
            "last_modified": datetime.fromtimestamp(f.stat().st_mtime),
        }
        if pq is not None:
            try:
                pf = pq.ParquetFile(str(f))
                meta["n_rows"] = pf.metadata.num_rows
                schema = pf.schema_arrow
                cols = [field.name for field in schema]
                dtypes = {field.name: str(field.type) for field in schema}
                meta["columns"] = cols
                meta["dtypes"] = dtypes
            except Exception as e:
                meta["manifest_error"] = str(e)
        else:
            try:
                df0 = read_parquet(f)
                meta["n_rows"] = int(df0.shape[0])
                meta["columns"] = list(df0.columns)
                meta["dtypes"] = {c: str(df0.dtypes[c]) for c in df0.columns}
            except Exception as e:
                meta["manifest_error"] = str(e)

        rows.append(meta)

    manifest = pd.DataFrame(rows)
    safe_mkdir(cfg.reports_dir)
    out = cfg.reports_dir / "manifest.parquet"
    write_parquet(manifest, out)
    logging.info("Wrote manifest: %s", out)
    return manifest


# -----------------------------
# Stage: stock_prices (explicit rules + universe filter)
# -----------------------------
def stage_stock_prices(
    cfg: PipelineConfig,
    staging_root: Path,
    reports_root: Path,
    symbols: Set[str],
    symbols_manifest: Dict[str, object],
) -> Path:
    src = cfg.raw_dir / "stock_prices.parquet"
    if not src.exists():
        raise FileNotFoundError(f"Missing: {src}")

    df = read_parquet(src).copy()
    df.columns = [to_snake_case(c) for c in df.columns]

    date_col = "report_date" if "report_date" in df.columns else ("date" if "date" in df.columns else None)
    required = {"symbol", "open", "close", "high", "low", "volume"}
    missing = required - set(df.columns)
    if date_col is None:
        missing.add("report_date|date")
    if missing:
        raise ValueError(f"stock_prices.parquet missing columns: {sorted(missing)}")

    df["symbol"] = df["symbol"].astype(str).str.upper()

    before_filter = int(df.shape[0])
    df = df[df["symbol"].isin(symbols)].copy()
    after_filter = int(df.shape[0])
    logging.info("Universe filter applied: kept %d/%d rows", after_filter, before_filter)

    if date_col != "date":
        df = df.rename(columns={str(date_col): "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df = df[df["date"].notna()].copy()

    for c in ["open", "close", "high", "low"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").round().astype("Int64")

    df = df.sort_values(["symbol", "date"])
    dup_mask = df.duplicated(subset=["symbol", "date"], keep="last")
    n_dups = int(dup_mask.sum())
    if n_dups:
        df = df[~dup_mask].copy()

    out = staging_root / "stock_prices.parquet"
    write_parquet(df, out)

    report = {
        "path_style": "project_relative_v1",
        "table": "stock_prices",
        "universe": staging_root.name,
        "symbols_file_path": symbols_manifest.get("symbols_file_path"),
        "symbols_file_canonical_path": symbols_manifest.get("symbols_file_canonical_path"),
        "symbols_file_sha1": symbols_manifest.get("symbols_file_sha1"),
        "symbols_count": symbols_manifest.get("symbols_count"),
        "data_version": load_data_version(cfg.project_root).get("data_version"),
        "source": path_to_project_rel(cfg.project_root, src),
        "output": path_to_project_rel(cfg.project_root, out),
        "duplicates_removed": n_dups,
        "n_rows": int(df.shape[0]),
        "n_symbols": int(df["symbol"].nunique()),
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "null_rates": {c: float(df[c].isna().mean()) for c in ["open", "close", "high", "low", "volume"]},
    }
    safe_mkdir(reports_root)
    (reports_root / "stock_prices_quality.json").write_text(json.dumps(report, indent=2, default=json_default))
    logging.info("Staged stock_prices -> %s (symbols=%d)", out, report["n_symbols"])
    return out


def stage_prices_only(cfg: PipelineConfig, universe: str, symbols_manifest: Dict[str, object]) -> Path:
    staging_root, _ = universe_paths(cfg, universe)
    reports_root = cfg.reports_dir / universe
    safe_mkdir(staging_root)
    safe_mkdir(reports_root)

    symbols = resolve_universe_symbols(symbols_manifest)
    return stage_stock_prices(cfg, staging_root, reports_root, symbols, symbols_manifest)


# -----------------------------
# Stage macro: treasury + FX + VIX (FRED)
# -----------------------------
FRED_VIX_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"


def stage_daily_treasury_yield(cfg: PipelineConfig, macro_stage: Path, macro_reports: Path) -> Tuple[Path, Path]:
    src = cfg.raw_dir / "daily_treasury_yield.parquet"
    if not src.exists():
        raise FileNotFoundError(f"Missing: {src}")

    df = read_parquet(src).copy()
    df.columns = [to_snake_case(c) for c in df.columns]
    date_col = "report_date" if "report_date" in df.columns else ("date" if "date" in df.columns else None)
    if date_col is None:
        raise ValueError("daily_treasury_yield.parquet missing date column (expected report_date or date)")
    if date_col != "date":
        df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df = df[df["date"].notna()].copy()

    yield_cols = [c for c in df.columns if c != "date"]
    for c in yield_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    probe_col = "bc10_year" if "bc10_year" in df.columns else (yield_cols[0] if yield_cols else None)
    if probe_col:
        med = df[probe_col].dropna().median()
        if pd.notna(med) and med > 1:
            df[yield_cols] = df[yield_cols] / 100.0  # percent -> decimal

    df = df.sort_values("date").drop_duplicates(["date"], keep="last").reset_index(drop=True)

    out = macro_stage / "daily_treasury_yield.parquet"
    write_parquet(df, out)

    keep = [c for c in ["date", "bc3_month", "bc6_month", "bc1_year", "bc2_year", "bc5_year", "bc10_year", "bc30_year"] if c in df.columns]
    feat = df[keep].copy().sort_values("date")

    def col(name: str) -> pd.Series:
        return feat[name] if name in feat.columns else pd.Series(np.nan, index=feat.index)

    feat["spread_10y_2y"] = col("bc10_year") - col("bc2_year")
    feat["spread_10y_3m"] = col("bc10_year") - col("bc3_month")
    feat["spread_30y_10y"] = col("bc30_year") - col("bc10_year")
    feat["spread_5y_2y"] = col("bc5_year") - col("bc2_year")

    diff_base = [c for c in ["bc3_month", "bc2_year", "bc10_year", "bc30_year", "spread_10y_2y", "spread_10y_3m"] if c in feat.columns]
    for c in diff_base:
        feat[f"d_{c}"] = feat[c].diff()

    feat = feat.ffill()

    feat_out = macro_stage / "treasury_features.parquet"
    write_parquet(feat, feat_out)

    safe_mkdir(macro_reports)
    (macro_reports / "daily_treasury_yield_quality.json").write_text(
        json.dumps(
            {
                "path_style": "project_relative_v1",
                "table": "daily_treasury_yield",
                "source": path_to_project_rel(cfg.project_root, src),
                "output": path_to_project_rel(cfg.project_root, out),
                "n_rows": int(df.shape[0]),
                "date_min": df["date"].min(),
                "date_max": df["date"].max(),
                "columns": list(df.columns),
            },
            indent=2,
            default=json_default,
        )
    )
    (macro_reports / "treasury_features_quality.json").write_text(
        json.dumps(
            {
                "path_style": "project_relative_v1",
                "table": "treasury_features",
                "output": path_to_project_rel(cfg.project_root, feat_out),
                "n_rows": int(feat.shape[0]),
                "columns": list(feat.columns),
            },
            indent=2,
            default=json_default,
        )
    )

    logging.info("Staged treasury -> %s and features -> %s", out, feat_out)
    return out, feat_out


def stage_exchange_rate(cfg: PipelineConfig, macro_stage: Path, macro_reports: Path) -> Path:
    src = cfg.raw_dir / "exchange_rate.parquet"
    if not src.exists():
        raise FileNotFoundError(f"Missing: {src}")

    df = read_parquet(src).copy()
    df.columns = [to_snake_case(c) for c in df.columns]
    symbol_col = "symbol" if "symbol" in df.columns else ("ticker" if "ticker" in df.columns else None)
    date_col = "report_date" if "report_date" in df.columns else ("date" if "date" in df.columns else None)
    required = {"open", "close", "high", "low"}
    missing = required - set(df.columns)
    if symbol_col is None:
        missing.add("symbol|ticker")
    if date_col is None:
        missing.add("report_date|date")
    if missing:
        raise ValueError(
            "exchange_rate.parquet missing columns: "
            f"{sorted(missing)}"
        )

    rename_map = {}
    if symbol_col != "symbol":
        rename_map[str(symbol_col)] = "symbol"
    if date_col != "date":
        rename_map[str(date_col)] = "date"
    if rename_map:
        df = df.rename(columns=rename_map)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df = df[df["date"].notna()].copy()
    df["symbol"] = df["symbol"].astype(str).str.upper()

    for c in ["open", "close", "high", "low"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")

    df = df.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)

    out = macro_stage / "exchange_rate.parquet"
    write_parquet(df, out)

    safe_mkdir(macro_reports)
    (macro_reports / "exchange_rate_quality.json").write_text(
        json.dumps(
            {
                "path_style": "project_relative_v1",
                "table": "exchange_rate",
                "source": path_to_project_rel(cfg.project_root, src),
                "output": path_to_project_rel(cfg.project_root, out),
                "n_rows": int(df.shape[0]),
                "n_symbols": int(df["symbol"].nunique()),
                "date_min": df["date"].min(),
                "date_max": df["date"].max(),
                "columns": list(df.columns),
            },
            indent=2,
            default=json_default,
        )
    )

    logging.info("Staged exchange_rate -> %s", out)
    return out


def stage_vix_fred(cfg: PipelineConfig, macro_stage: Path, macro_reports: Path, start_date: Optional[str]) -> Path:
    """
    Downloads FRED VIXCLS (VIX close) as CSV and stages it as a date-keyed macro table.

    Output columns:
      date, vix_close, vix_log_return_1d, vix_d_close
    """
    logging.info("Pulling VIX from FRED (VIXCLS) ...")
    req = urllib.request.Request(
        FRED_VIX_CSV_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; yahoo-finance-data/1.0)"},
    )
    with urllib.request.urlopen(req) as resp:
        text = resp.read().decode("utf-8", errors="ignore")

    # If FRED ever returns HTML (e.g., blocked request), fail with a helpful message.
    head = text[:200].lower()
    if "<html" in head or "<!doctype" in head:
        raise ValueError(
            "Unexpected FRED response: received HTML instead of CSV. "
            "Try again later or check network/firewall settings. "
            f"First bytes: {text[:120]!r}"
        )

    vix = pd.read_csv(io.StringIO(text))

    # Robust column cleanup (handles BOM like '\\ufeffDATE')
    vix.columns = [str(c).replace("\ufeff", "").strip().lower() for c in vix.columns]

    # Find date column
    if "date" not in vix.columns:
        # Sometimes FRED returns 'observation_date' or similar; try fuzzy match.
        date_like = [c for c in vix.columns if "date" in c]
        if date_like:
            vix = vix.rename(columns={date_like[0]: "date"})
        else:
            # As a final fallback, assume first column is date-like.
            vix = vix.rename(columns={vix.columns[0]: "date"})

    # Series column: the other column (usually 'vixcls')
    series_cols = [c for c in vix.columns if c != "date"]
    if not series_cols:
        raise ValueError(f"Unexpected FRED response: could not find series column. Columns={list(vix.columns)}")
    series_col = series_cols[0]

    vix = vix.rename(columns={series_col: "vix_close"})
    vix["date"] = pd.to_datetime(vix["date"], errors="coerce").dt.normalize()
    vix = vix[vix["date"].notna()].copy()

    vix["vix_close"] = pd.to_numeric(vix["vix_close"], errors="coerce").astype("float64")
    if start_date:
        sd = pd.to_datetime(start_date).normalize()
        vix = vix[vix["date"] >= sd].copy()

    vix = vix.sort_values("date").drop_duplicates(["date"], keep="last").reset_index(drop=True)
    vix["vix_log_return_1d"] = np.log(vix["vix_close"] / vix["vix_close"].shift(1))
    vix["vix_d_close"] = vix["vix_close"].diff()

    out = macro_stage / "vix_fred.parquet"
    write_parquet(vix, out)

    safe_mkdir(macro_reports)
    (macro_reports / "vix_fred_quality.json").write_text(
        json.dumps(
            {
                "path_style": "project_relative_v1",
                "table": "vix_fred",
                "source": FRED_VIX_CSV_URL,
                "output": path_to_project_rel(cfg.project_root, out),
                "n_rows": int(vix.shape[0]),
                "date_min": vix["date"].min(),
                "date_max": vix["date"].max(),
                "null_rates": {c: float(vix[c].isna().mean()) for c in ["vix_close", "vix_log_return_1d", "vix_d_close"]},
                "raw_columns": list(vix.columns),
            },
            indent=2,
            default=json_default,
        )
    )

    logging.info("Staged VIX (FRED) -> %s", out)
    return out
def stage_macro(cfg: PipelineConfig, pull_vix_fred: bool, vix_start: Optional[str]) -> None:
    macro_stage, macro_reports = macro_paths(cfg)
    safe_mkdir(macro_stage)
    safe_mkdir(macro_reports)

    stage_daily_treasury_yield(cfg, macro_stage, macro_reports)
    stage_exchange_rate(cfg, macro_stage, macro_reports)

    if pull_vix_fred:
        stage_vix_fred(cfg, macro_stage, macro_reports, start_date=vix_start)


# -----------------------------
# Curate: base panel + optional macro joins
# -----------------------------
def build_curated_panel(
    cfg: PipelineConfig,
    universe: str,
    symbols_manifest: Dict[str, object],
    with_macro: bool,
    macro_lag: int,
    macro_min_coverage: float,
    fx_symbols: Optional[List[str]],
    join_vix_fred: bool,
) -> Path:
    staging_root, curated_root = universe_paths(cfg, universe)
    reports_root = cfg.reports_dir / universe
    safe_mkdir(curated_root)
    safe_mkdir(reports_root)

    prices_path = staging_root / "stock_prices.parquet"
    if not prices_path.exists():
        raise FileNotFoundError(f"Staged stock_prices.parquet not found at: {prices_path} (run 'stage' first)")

    df = read_parquet(prices_path).copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    close = df["close"].astype("float64")
    close_prev = close.groupby(df["symbol"]).shift(1)
    df["log_return_1d"] = np.log(close / close_prev)
    df["target_log_return_1d"] = df["log_return_1d"].groupby(df["symbol"]).shift(-1)

    panel_dates = pd.DatetimeIndex(
        sorted(pd.to_datetime(df["date"], errors="coerce").dropna().dt.normalize().unique())
    )
    if len(panel_dates) == 0:
        raise ValueError("No valid panel dates found in staged prices.")

    macro_ffill_stats: Dict[str, Dict[str, Dict[str, Any]]] = {}
    macro_lag_nan_stats: Dict[str, Dict[str, int]] = {}
    macro_source_paths: Dict[str, str] = {}
    macro_cols_added: List[str] = []

    def align_macro_to_panel_dates(macro_df: pd.DataFrame, cols: List[str], source_key: str) -> pd.DataFrame:
        m = macro_df.copy()
        m["date"] = pd.to_datetime(m["date"], errors="coerce").dt.normalize()
        m = m.dropna(subset=["date"]).sort_values("date").drop_duplicates(["date"], keep="last")
        m = m.set_index("date")
        pre_aligned = m.reindex(panel_dates)[cols]
        aligned = pre_aligned.ffill()
        shifted = aligned.shift(int(macro_lag)) if int(macro_lag) > 0 else aligned.copy()
        macro_ffill_stats[source_key] = _summarize_ffill(pre_aligned, aligned)
        lag_added = ((shifted.isna()) & (~aligned.isna())).sum()
        macro_lag_nan_stats[source_key] = {c: int(lag_added.get(c, 0)) for c in cols}
        out = shifted.reset_index().rename(columns={"index": "date"})
        return out

    if with_macro:
        macro_stage, _ = macro_paths(cfg)

        # Treasury features (date-keyed)
        treas_feat_path = macro_stage / "treasury_features.parquet"
        if treas_feat_path.exists():
            t = read_parquet(treas_feat_path).sort_values("date").copy()
            cols = [c for c in t.columns if c != "date"]
            t = align_macro_to_panel_dates(t, cols, source_key="treasury_features")
            macro_source_paths["treasury_features"] = path_to_project_rel(cfg.project_root, treas_feat_path)
            macro_cols_added.extend(cols)
            df = df.merge(t, on="date", how="left")
        else:
            raise FileNotFoundError(
                f"Macro policy requires treasury features; file not found at {treas_feat_path}. "
                "Run stage_macro first."
            )

        # FX: only join selected symbols to avoid huge feature explosion
        if fx_symbols:
            fx_path = macro_stage / "exchange_rate.parquet"
            if fx_path.exists():
                fx = read_parquet(fx_path).copy()
                fx["symbol"] = fx["symbol"].astype(str).str.upper()
                fx = fx[fx["symbol"].isin([s.upper() for s in fx_symbols])].copy()
                fx = fx.sort_values(["symbol", "date"])

                fx["fx_log_return_1d"] = np.log(fx["close"] / fx.groupby("symbol")["close"].shift(1))
                wide = fx.pivot_table(index="date", columns="symbol", values=["close", "fx_log_return_1d"])
                wide.columns = [f"fx_{sym}_{metric}" for metric, sym in wide.columns]  # values order: (metric, symbol)
                wide = wide.reset_index().sort_values("date")

                wcols = [c for c in wide.columns if c != "date"]
                wide = align_macro_to_panel_dates(wide, wcols, source_key="exchange_rate")
                macro_source_paths["exchange_rate"] = path_to_project_rel(cfg.project_root, fx_path)
                macro_cols_added.extend(wcols)

                df = df.merge(wide, on="date", how="left")
            else:
                raise FileNotFoundError(
                    f"FX symbols requested under macro policy but exchange_rate.parquet not found at {fx_path}. "
                    "Run stage_macro first."
                )

        # VIX from FRED (date-keyed)
        if join_vix_fred:
            vix_path = macro_stage / "vix_fred.parquet"
            if vix_path.exists():
                v = read_parquet(vix_path).sort_values("date").copy()
                vcols = [c for c in v.columns if c != "date"]
                # prefix to avoid collisions
                v = v.rename(columns={c: f"vix__{c}" for c in vcols})
                vix_cols = [f"vix__{c}" for c in vcols]
                v = align_macro_to_panel_dates(v, vix_cols, source_key="vix_fred")
                macro_source_paths["vix_fred"] = path_to_project_rel(cfg.project_root, vix_path)
                macro_cols_added.extend(vix_cols)
                df = df.merge(v, on="date", how="left")
            else:
                raise FileNotFoundError(
                    "Macro policy requires VIX join when --join-vix-fred is set. "
                    f"Missing file: {vix_path}. Run stage_macro --pull-vix-fred first."
                )

        macro_cols = [c for c in sorted(set(macro_cols_added)) if c in df.columns]
        if not macro_cols:
            raise ValueError(
                "Macro policy requires at least one joined macro feature, but none were added. "
                "Check stage_macro artifacts and macro join flags."
            )
        macro_coverage = df[macro_cols].notna().mean().sort_values(ascending=False)
        low_cov = macro_coverage[macro_coverage < float(macro_min_coverage)]
        if not low_cov.empty:
            examples = ", ".join([f"{k}:{float(v):.3f}" for k, v in low_cov.head(8).items()])
            raise ValueError(
                f"Macro quality gate failed. coverage<{macro_min_coverage:.3f} for {int(low_cov.shape[0])} columns. "
                f"Examples: {examples}"
            )
    else:
        macro_cols = []
        macro_coverage = pd.Series(dtype="float64")

    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    name = "panel_with_macro" if with_macro else "panel_base"
    out = curated_root / f"{name}.parquet"
    write_parquet(df, out)

    report = {
        "path_style": "project_relative_v1",
        "dataset": name,
        "universe": universe,
        "symbols_file_path": symbols_manifest.get("symbols_file_path"),
        "symbols_file_canonical_path": symbols_manifest.get("symbols_file_canonical_path"),
        "symbols_file_sha1": symbols_manifest.get("symbols_file_sha1"),
        "symbols_count": symbols_manifest.get("symbols_count"),
        "data_version": load_data_version(cfg.project_root).get("data_version"),
        "output": path_to_project_rel(cfg.project_root, out),
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_symbols": int(df["symbol"].nunique()),
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "macro_included_in_panel": bool(with_macro),
        "macro_lag_trading_days": int(macro_lag),
        "macro_cols_available": list(macro_coverage.index) if with_macro else [],
        "macro_source_paths": macro_source_paths if with_macro else {},
        "macro_lag_nan_introduced_by_column": macro_lag_nan_stats if with_macro else {},
        "with_macro": bool(with_macro),
        "macro_lag": int(macro_lag),
        "macro_min_coverage": float(macro_min_coverage),
        "macro_columns": list(macro_coverage.index) if with_macro else [],
        "macro_min_column_coverage": float(macro_coverage.min()) if with_macro and not macro_coverage.empty else None,
        "macro_column_coverage": (
            {k: float(v) for k, v in macro_coverage.items()} if with_macro else {}
        ),
        "macro_ffill_stats": macro_ffill_stats if with_macro else {},
        "fx_symbols": fx_symbols,
        "join_vix_fred": bool(join_vix_fred),
    }
    (reports_root / f"{name}_quality.json").write_text(json.dumps(report, indent=2, default=json_default))
    logging.info("Built curated dataset -> %s", out)
    return out


# -----------------------------
# CLI
# -----------------------------
def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    class _Parser(argparse.ArgumentParser):
        def error(self, message: str) -> None:
            self.print_usage(sys.stderr)
            self.exit(
                2,
                f"{self.prog}: error: {message}\n"
                "Example: python src/pipeline.py stage --universe equity "
                "--symbols-file configs/us_equity_symbols.txt\n",
            )

    p = _Parser(
        description="Phase 1 data pipeline (explicit universe + symbols-file required).",
        epilog=(
            "Example: python src/pipeline.py stage --universe equity "
            "--symbols-file configs/us_equity_symbols.txt"
        ),
    )
    p.add_argument("--project-root", type=str, default=None,
                   help="Project root containing data/. If omitted, inferred as parent of src/.")
    p.add_argument("--verbose", action="store_true", help="Verbose logging")

    p.add_argument("--universe", type=str, required=True,
                   help="Universe label (e.g., equity, etf). Required.")
    p.add_argument("--symbols-file", type=str, required=True,
                   help="Path to symbols list file. Required.")

    # macro options
    p.add_argument(
        "--with-macro",
        action="store_true",
        help="In curate, join staged macro features into the panel. Required by current phase policy for curate/all.",
    )
    p.add_argument("--macro-lag", type=int, default=1, help="Lag macro features by this many days (default 1). Use 0 for no lag.")
    p.add_argument(
        "--macro-min-coverage",
        type=float,
        default=0.95,
        help="Hard data-quality gate for macro joins: each macro feature must have non-null coverage >= this threshold.",
    )
    p.add_argument("--fx-symbols", type=str, default=None,
                   help="Comma-separated FX symbols to join, e.g. 'USDJPY=X,EURUSD=X'.")
    p.add_argument("--join-vix-fred", action="store_true", help="In curate, join staging/macro/vix_fred.parquet if present.")

    # stage_macro options
    p.add_argument("--pull-vix-fred", action="store_true",
                   help="In stage_macro, download VIXCLS from FRED and stage to staging/macro/vix_fred.parquet.")
    p.add_argument("--vix-start", type=str, default=None,
                   help="Optional start date for FRED VIX pull, e.g. 2004-01-01. Default: full history returned by FRED endpoint.")

    p.add_argument("command", choices=["manifest", "stage", "stage_macro", "curate", "all"],
                   help="stage=prices; stage_macro=treasury+fx(+VIX FRED); curate=panel; all=manifest+stage+stage_macro+curate.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()
    cfg = PipelineConfig(project_root=project_root)

    if not cfg.raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {cfg.raw_dir}")

    try:
        symbols_manifest = load_symbols_manifest(cfg.project_root, args.symbols_file)
    except Exception as exc:
        raise ValueError(
            "Missing/invalid universe inputs. Provide both --universe and --symbols-file.\n"
            "Example: python src/pipeline.py stage --universe equity "
            "--symbols-file configs/us_equity_symbols.txt"
        ) from exc

    fx_symbols = None
    if args.fx_symbols:
        fx_symbols = [s.strip().upper() for s in args.fx_symbols.split(",") if s.strip()]

    logging.info("Project root: %s", cfg.project_root)
    logging.info("Raw dir: %s", cfg.raw_dir)
    logging.info("Universe: %s", args.universe)
    logging.info("Symbols file: %s", symbols_manifest["symbols_file_path"])
    logging.info("Canonical symbols file: %s", symbols_manifest.get("symbols_file_canonical_path"))
    logging.info("Symbols count: %s", symbols_manifest["symbols_count"])
    data_meta = load_data_version(cfg.project_root)
    logging.info("Data version: %s", data_meta.get("data_version"))

    if args.command in ("manifest", "all"):
        build_manifest(cfg)

    if args.command in ("stage", "all"):
        stage_prices_only(cfg, args.universe, symbols_manifest)

    if args.command in ("stage_macro", "all"):
        stage_macro(cfg, pull_vix_fred=args.pull_vix_fred, vix_start=args.vix_start)

    if args.command in ("curate", "all"):
        if not args.with_macro:
            raise ValueError(
                "Macro features are mandatory for curate/all under the active protocol. "
                "Re-run with --with-macro (and stage_macro completed)."
            )
        build_curated_panel(
            cfg=cfg,
            universe=args.universe,
            symbols_manifest=symbols_manifest,
            with_macro=args.with_macro,
            macro_lag=args.macro_lag,
            macro_min_coverage=args.macro_min_coverage,
            fx_symbols=fx_symbols,
            join_vix_fred=args.join_vix_fred,
        )

    logging.info("Done.")


if __name__ == "__main__":
    main()


