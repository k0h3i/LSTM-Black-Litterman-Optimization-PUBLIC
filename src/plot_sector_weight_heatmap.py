#!/usr/bin/env python3
"""
Plot sector-weight heatmaps from existing backtest artifacts.

This script uses `sector_weights_by_rebalance.csv` produced by:
  src/backtest_bl_factor_monthly.py

No model retraining/backtesting is required.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_RESULTS_DATE = "latest"
DEFAULT_SPLIT = "confirm"
DEFAULT_FOLD = "01"
DEFAULT_SEED = 123
DEFAULT_CONFIG = "c10_t0.1_d1.5"
DEFAULT_CONFIG_DIR_TEMPLATE = "final_lock_k{fold}_c10_t010_d15"
DEFAULT_OUT_DIR = Path("reports") / "figures"
DEFAULT_PORTFOLIO = "bl"
DEFAULT_CMAP = "YlGnBu"


def resolve_latest_dated_results_dir(results_root: Path) -> Path:
    if not results_root.exists():
        raise FileNotFoundError(f"Results root not found: {results_root}")
    dated_dirs = [p for p in results_root.iterdir() if p.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}$", p.name)]
    if not dated_dirs:
        raise FileNotFoundError(f"No dated results directories found under {results_root}")
    return sorted(dated_dirs, key=lambda p: p.name)[-1]


def resolve_results_dir(results_root: Path, results_date: str) -> Path:
    if str(results_date).lower() == "latest":
        return resolve_latest_dated_results_dir(results_root)
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", str(results_date)):
        raise ValueError("--results-date must be 'latest' or YYYY-MM-DD.")
    p = results_root / str(results_date)
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"Requested results date directory not found: {p}")
    return p


def normalize_fold_id(raw_fold: str) -> tuple[str, int]:
    token = str(raw_fold).strip().lower()
    if token.startswith("k"):
        token = token[1:]
    if not token.isdigit():
        raise ValueError(f"Invalid fold id '{raw_fold}'. Expected values like 01, 1, or k01.")
    rank = int(token)
    if rank <= 0:
        raise ValueError(f"Invalid fold id '{raw_fold}'. Fold rank must be positive.")
    return f"{rank:02d}", rank


def split_display_label(split: str) -> str:
    token = str(split).strip().lower()
    if token == "confirm":
        return "TEST"
    if token == "val":
        return "VAL"
    if token == "train":
        return "TRAIN"
    return str(split).upper()


def config_display_label(config: str) -> str:
    m = re.fullmatch(r"c(?P<c>\d+)_t(?P<t>\d+(?:\.\d+)?)_d(?P<d>\d+(?:\.\d+)?)", str(config).strip())
    if not m:
        return str(config)
    c = int(m.group("c"))
    t = float(m.group("t"))
    d = m.group("d")
    return rf"cost={c} bps, $\tau={t:.2f}$, $\delta={d}$"


def sanitize_token(token: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(token)).strip("_")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot sector-weight heatmap from sector_weights_by_rebalance.csv.")
    ap.add_argument("--results-date", default=DEFAULT_RESULTS_DATE, help="Results date folder under results/ (latest or YYYY-MM-DD).")
    ap.add_argument("--split", default=DEFAULT_SPLIT, help="Split to plot (default: confirm).")
    ap.add_argument("--fold", default=DEFAULT_FOLD, help="Fold id (default: 01).")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed number (default: 123).")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="Config name inside custom/ (default: c10_t0.1_d1.5).")
    ap.add_argument(
        "--config-dir-template",
        default=DEFAULT_CONFIG_DIR_TEMPLATE,
        help="Template for fold run directory name (default: final_lock_k{fold}_c10_t010_d15).",
    )
    ap.add_argument(
        "--portfolio",
        choices=["bl", "ew", "mkt"],
        default=DEFAULT_PORTFOLIO,
        help="Portfolio weights to visualize (default: bl).",
    )
    ap.add_argument(
        "--top-sectors",
        type=int,
        default=0,
        help="If >0, keep only top-N sectors by average weight.",
    )
    ap.add_argument(
        "--aggregate-other",
        action="store_true",
        help="When --top-sectors > 0, aggregate remaining sectors into an 'Other' row.",
    )
    ap.add_argument(
        "--include-unknown",
        action="store_true",
        help="Include UNKNOWN sector rows (default: dropped).",
    )
    ap.add_argument("--cmap", default=DEFAULT_CMAP, help="Matplotlib colormap (default: YlGnBu).")
    ap.add_argument("--vmax", type=float, default=None, help="Optional upper color bound (default: auto).")
    ap.add_argument("--dpi", type=int, default=170, help="Figure DPI (default: 170).")
    ap.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Output directory relative to project root (default: reports/figures).",
    )
    return ap.parse_args()


def load_sector_weights(
    *,
    results_dir: Path,
    fold: str,
    split: str,
    config: str,
    seed: int,
    config_dir_template: str,
    portfolio: str,
    include_unknown: bool,
) -> tuple[pd.DataFrame, Path, dict[str, object]]:
    run_dir = config_dir_template.format(fold=fold)
    path = results_dir / run_dir / split / "custom" / config / f"seed{seed}" / "sector_weights_by_rebalance.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing sector_weights_by_rebalance.csv for fold k{fold}: {path}")

    df = pd.read_csv(path)
    required = ["date", "portfolio", "sector", "weight"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"sector_weights_by_rebalance.csv missing columns: {missing}")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out["portfolio"] = out["portfolio"].astype(str).str.strip().str.lower()
    out["sector"] = out["sector"].astype(str).str.strip()
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    out = out.dropna(subset=["date", "portfolio", "sector", "weight"])
    out = out[out["portfolio"] == str(portfolio).lower()].copy()
    rows_portfolio = int(out.shape[0])
    out["sector_norm"] = out["sector"].str.upper()
    rows_unknown = int(out["sector_norm"].isin(["UNKNOWN", "UNK"]).sum())
    if not include_unknown:
        out = out[~out["sector_norm"].isin(["UNKNOWN", "UNK"])].copy()
    if out.empty:
        raise ValueError(
            "No rows left after cleaning/filtering; check --portfolio and --include-unknown options."
        )
    out = out.drop(columns=["sector_norm"])

    grouped = (
        out.groupby(["date", "sector"], as_index=False)["weight"]
        .sum()
        .sort_values(["date", "sector"], kind="mergesort")
        .reset_index(drop=True)
    )
    by_date_sum = grouped.groupby("date", as_index=False)["weight"].sum()
    visible_sum_min = float(by_date_sum["weight"].min()) if not by_date_sum.empty else float("nan")
    visible_sum_mean = float(by_date_sum["weight"].mean()) if not by_date_sum.empty else float("nan")
    visible_sum_max = float(by_date_sum["weight"].max()) if not by_date_sum.empty else float("nan")
    stats = {
        "rows_portfolio_before_unknown_filter": rows_portfolio,
        "rows_unknown_in_portfolio": rows_unknown,
        "rows_after_unknown_filter": int(out.shape[0]),
        "visible_weight_sum_min": visible_sum_min,
        "visible_weight_sum_mean": visible_sum_mean,
        "visible_weight_sum_max": visible_sum_max,
    }
    return grouped, path, stats


def make_weight_matrix(
    grouped: pd.DataFrame,
    *,
    top_sectors: int,
    aggregate_other: bool,
) -> pd.DataFrame:
    pivot = grouped.pivot(index="sector", columns="date", values="weight").fillna(0.0)
    order = pivot.mean(axis=1).sort_values(ascending=False, kind="mergesort").index
    pivot = pivot.loc[order].copy()

    if top_sectors > 0:
        if top_sectors < 1:
            raise ValueError("--top-sectors must be >= 1 when provided.")
        if top_sectors < pivot.shape[0]:
            top = pivot.iloc[:top_sectors].copy()
            if aggregate_other:
                other = pd.DataFrame([pivot.iloc[top_sectors:].sum(axis=0)], index=["Other"])
                pivot = pd.concat([top, other], axis=0)
            else:
                pivot = top
    return pivot


def set_sparse_date_ticks(ax: plt.Axes, dates: list[pd.Timestamp], max_ticks: int = 12) -> None:
    if not dates:
        return
    n = len(dates)
    n_ticks = min(max_ticks, n)
    if n_ticks == n:
        idx = np.arange(n, dtype=int)
    else:
        idx = np.linspace(0, n - 1, n_ticks, dtype=int)
        idx = np.unique(idx)
    labels = [pd.Timestamp(dates[i]).strftime("%Y-%m") for i in idx]
    ax.set_xticks(idx.tolist())
    ax.set_xticklabels(labels, rotation=45, ha="right")


def main() -> None:
    args = parse_args()
    fold_token, _ = normalize_fold_id(args.fold)
    if int(args.top_sectors) < 0:
        raise ValueError("--top-sectors must be >= 0.")

    project_root = Path(__file__).resolve().parent.parent
    results_dir = resolve_results_dir(project_root / "results", args.results_date)
    out_dir = (project_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped, source_csv, coverage_stats = load_sector_weights(
        results_dir=results_dir,
        fold=fold_token,
        split=str(args.split),
        config=str(args.config),
        seed=int(args.seed),
        config_dir_template=str(args.config_dir_template),
        portfolio=str(args.portfolio),
        include_unknown=bool(args.include_unknown),
    )
    matrix = make_weight_matrix(
        grouped,
        top_sectors=int(args.top_sectors),
        aggregate_other=bool(args.aggregate_other),
    )
    if matrix.empty:
        raise ValueError("Weight matrix is empty after processing.")

    data = matrix.to_numpy(dtype=float)
    dates = [pd.Timestamp(c) for c in matrix.columns]
    sectors = list(matrix.index.astype(str))

    width = max(11.0, min(22.0, 10.0 + 0.02 * len(dates)))
    height = max(4.4, min(12.5, 2.0 + 0.46 * len(sectors)))
    fig, ax = plt.subplots(figsize=(width, height))
    im = ax.imshow(
        data,
        aspect="auto",
        interpolation="nearest",
        cmap=str(args.cmap),
        vmin=0.0,
        vmax=(float(args.vmax) if args.vmax is not None else None),
    )

    ax.set_yticks(np.arange(len(sectors)))
    ax.set_yticklabels(sectors)
    set_sparse_date_ticks(ax, dates, max_ticks=12)
    ax.set_xlabel("Rebalance Date")
    ax.set_ylabel("Sector")
    cfg_label = config_display_label(str(args.config))
    cbar = fig.colorbar(im, ax=ax, pad=0.015)
    cbar.set_label("Portfolio Weight")
    fig.tight_layout()

    suffix = ""
    if int(args.top_sectors) > 0:
        suffix = f"_top{int(args.top_sectors)}"
        if bool(args.aggregate_other):
            suffix += "_other"
    if not bool(args.include_unknown):
        suffix += "_noUNK"
    base = (
        f"sector_heatmap_k{fold_token}_{sanitize_token(args.split)}_{sanitize_token(args.portfolio)}"
        f"_{sanitize_token(args.config)}_seed{int(args.seed)}{suffix}"
    )

    png_path = out_dir / f"{base}.png"
    long_csv_path = out_dir / f"{base}_long.csv"
    matrix_csv_path = out_dir / f"{base}_matrix.csv"
    meta_path = out_dir / f"{base}.json"

    fig.savefig(png_path, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)

    # Keep long export exactly consistent with plotted matrix (after top-N/Other filtering).
    matrix_named = matrix.rename_axis("sector")
    long_out = matrix_named.reset_index().melt(id_vars="sector", var_name="date", value_name="weight")
    long_out["date"] = pd.to_datetime(long_out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    long_out["portfolio"] = str(args.portfolio)
    long_out = long_out[["date", "portfolio", "sector", "weight"]]
    long_out.to_csv(long_csv_path, index=False)

    matrix_out = matrix_named.copy()
    matrix_out.columns = [pd.Timestamp(c).strftime("%Y-%m-%d") for c in matrix_out.columns]
    matrix_out.to_csv(matrix_csv_path, index=True, index_label="sector")

    meta = {
        "results_dir": str(results_dir),
        "source_csv": str(source_csv),
        "output_png": str(png_path),
        "output_long_csv": str(long_csv_path),
        "output_matrix_csv": str(matrix_csv_path),
        "fold": f"k{fold_token}",
        "split": str(args.split),
        "portfolio": str(args.portfolio),
        "config": str(args.config),
        "seed": int(args.seed),
        "n_dates": int(len(dates)),
        "n_sectors": int(len(sectors)),
        "top_sectors": int(args.top_sectors),
        "aggregate_other": bool(args.aggregate_other),
        "include_unknown": bool(args.include_unknown),
        "cmap": str(args.cmap),
        "vmax": (float(args.vmax) if args.vmax is not None else None),
        "coverage": coverage_stats,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Results source: {results_dir}")
    print(f"Loaded sector weights: {source_csv}")
    print(f"Saved heatmap PNG:   {png_path}")
    print(f"Saved long CSV:      {long_csv_path}")
    print(f"Saved matrix CSV:    {matrix_csv_path}")
    print(f"Saved metadata JSON: {meta_path}")
    if not bool(args.include_unknown) and float(coverage_stats["visible_weight_sum_min"]) < 0.999:
        print(
            "[warning] Excluding UNKNOWN sectors reduced visible weight mass below 1.0 on some dates; "
            f"min visible sum={coverage_stats['visible_weight_sum_min']:.6f}. "
            "See metadata coverage stats."
        )


if __name__ == "__main__":
    main()
