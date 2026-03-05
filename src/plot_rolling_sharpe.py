#!/usr/bin/env python3
"""
Plot rolling Sharpe ratio time series from existing backtest monthly.csv outputs.

Defaults match the selected reference test configuration:
  - folds: k01..k05
  - split: confirm (test)
  - seed: 123
  - config: c10_t0.1_d1.5
  - run dir template: final_lock_k{fold}_c10_t010_d15

No model retraining/backtesting is required.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_FOLDS = ["01", "02", "03", "04", "05"]
DEFAULT_SPLIT = "confirm"
DEFAULT_SEED = 123
DEFAULT_CONFIG = "c10_t0.1_d1.5"
DEFAULT_CONFIG_DIR_TEMPLATE = "final_lock_k{fold}_c10_t010_d15"
DEFAULT_OUTPUT_SUBDIR = Path("reports") / "figures"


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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot rolling Sharpe time series from existing monthly.csv backtest outputs.")
    ap.add_argument("--results-date", default="latest", help="Results date folder under results/ to read (latest or YYYY-MM-DD).")
    ap.add_argument("--split", default=DEFAULT_SPLIT, help="Split to plot (default: confirm).")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed number (default: 123).")
    ap.add_argument("--folds", nargs="+", default=DEFAULT_FOLDS, help="Fold ids (default: 01 02 03 04 05).")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="Config name inside custom/ (default: c10_t0.1_d1.5).")
    ap.add_argument(
        "--config-dir-template",
        default=DEFAULT_CONFIG_DIR_TEMPLATE,
        help="Template for fold run directory name (default: final_lock_k{fold}_c10_t010_d15).",
    )
    ap.add_argument(
        "--rolling-window",
        type=int,
        default=252,
        help="Rolling window length in observations (default: 252, ~12 months for daily rows).",
    )
    ap.add_argument(
        "--min-periods",
        type=int,
        default=None,
        help="Minimum observations required within each window (default: same as rolling-window).",
    )
    ap.add_argument(
        "--horizon-days",
        type=int,
        default=21,
        help="Return horizon in trading days used for annualization sqrt(252 / horizon_days) (default: 21).",
    )
    ap.add_argument("--dpi", type=int, default=160, help="Figure DPI (default: 160).")
    ap.add_argument(
        "--nonoverlap-step",
        type=int,
        default=0,
        help=(
            "If >1, subsample each series at fixed step (for example, 21 for non-overlapping "
            "21-day horizon returns). Default: 0 (no subsampling)."
        ),
    )
    ap.add_argument(
        "--nonoverlap-anchor",
        type=int,
        default=0,
        help="Anchor index for stepped subsampling (default: 0).",
    )
    ap.add_argument(
        "--pooled-nonoverlap-mode",
        choices=["global", "inherit"],
        default="global",
        help=(
            "How non-overlap is applied to the pooled curve when --nonoverlap-step > 1: "
            "'global' applies step/anchor after pooled date dedupe (strict), "
            "'inherit' pools already-subsampled fold series."
        ),
    )
    ap.add_argument(
        "--include-ew",
        action="store_true",
        help="Include EW rolling Sharpe if ew_net_logret exists.",
    )
    ap.add_argument(
        "--no-regime-shading",
        action="store_true",
        help="Disable background shading for BL>=MKT and BL<MKT rolling Sharpe regimes.",
    )
    ap.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUTPUT_SUBDIR),
        help="Output directory for figure files, relative to project root by default (default: reports/figures).",
    )
    return ap.parse_args()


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


def load_fold_monthly(
    *,
    results_dir: Path,
    fold: str,
    split: str,
    config: str,
    seed: int,
    config_dir_template: str,
) -> pd.DataFrame:
    run_dir = config_dir_template.format(fold=fold)
    path = results_dir / run_dir / split / "custom" / config / f"seed{seed}" / "monthly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing monthly.csv for fold k{fold}: {path}")

    df = pd.read_csv(path, parse_dates=["date"])
    needed = ["date", "bl_net_logret", "mkt_net_logret"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"monthly.csv missing required columns for k{fold}: {missing}")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out["bl_net_logret"] = pd.to_numeric(out["bl_net_logret"], errors="coerce")
    out["mkt_net_logret"] = pd.to_numeric(out["mkt_net_logret"], errors="coerce")
    if "ew_net_logret" in out.columns:
        out["ew_net_logret"] = pd.to_numeric(out["ew_net_logret"], errors="coerce")
    out = out.dropna(subset=["date", "bl_net_logret", "mkt_net_logret"]).sort_values("date").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"No valid rows after cleaning for fold k{fold}: {path}")
    return out


def subsample_nonoverlap(df: pd.DataFrame, *, step: int, anchor: int) -> pd.DataFrame:
    if step <= 1:
        return df
    if anchor < 0:
        raise ValueError("--nonoverlap-anchor must be >= 0.")
    if anchor >= len(df):
        raise ValueError(
            f"--nonoverlap-anchor={anchor} is out of range for fold with {len(df)} rows."
        )
    out = df.iloc[anchor::step].copy()
    if out.empty:
        raise ValueError(
            f"Subsampling with step={step}, anchor={anchor} produced no rows."
        )
    return out.reset_index(drop=True)


def build_pooled_unique_date_series(fold_frames: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for frame in fold_frames:
        fold_rank = int(frame["fold_rank"].iloc[0])
        cols = ["date", "bl_net_logret", "mkt_net_logret", "fold_rank"]
        tmp = frame[["date", "bl_net_logret", "mkt_net_logret"]].copy()
        tmp["fold_rank"] = fold_rank
        if "ew_net_logret" in frame.columns:
            tmp["ew_net_logret"] = frame["ew_net_logret"]
            cols.append("ew_net_logret")
        rows.append(tmp[cols])

    pooled = pd.concat(rows, ignore_index=True)
    pooled["date"] = pd.to_datetime(pooled["date"], errors="coerce").dt.normalize()
    pooled = pooled.dropna(subset=["date", "bl_net_logret", "mkt_net_logret", "fold_rank"]).copy()
    pooled = pooled.sort_values(["date", "fold_rank"])
    pooled_unique = pooled.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    return pooled_unique


def rolling_sharpe(series: pd.Series, *, window: int, min_periods: int, annualization: float) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    mean = x.rolling(window=window, min_periods=min_periods).mean()
    std = x.rolling(window=window, min_periods=min_periods).std(ddof=1)
    out = (mean / std) * float(annualization)
    return out.replace([np.inf, -np.inf], np.nan)


def sanitize_token(token: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(token))


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    results_root = project_root / "results"
    results_dir = resolve_results_dir(results_root, args.results_date)
    out_dir = (project_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.rolling_window <= 1:
        raise ValueError("--rolling-window must be > 1.")
    min_periods = args.min_periods if args.min_periods is not None else args.rolling_window
    if min_periods <= 1:
        raise ValueError("--min-periods must be > 1.")
    if min_periods > args.rolling_window:
        raise ValueError("--min-periods cannot exceed --rolling-window.")
    if args.horizon_days <= 0:
        raise ValueError("--horizon-days must be a positive integer.")
    if args.nonoverlap_step < 0:
        raise ValueError("--nonoverlap-step must be >= 0.")

    annualization = np.sqrt(252.0 / float(args.horizon_days))
    fold_frames = []
    fold_frames_full = []
    fold_ranks = []
    for raw_fold in args.folds:
        fold, rank = normalize_fold_id(raw_fold)
        df = load_fold_monthly(
            results_dir=results_dir,
            fold=fold,
            split=args.split,
            config=args.config,
            seed=args.seed,
            config_dir_template=args.config_dir_template,
        )
        df["fold"] = f"k{fold}"
        df["fold_rank"] = rank
        fold_frames_full.append(df.copy())
        df = subsample_nonoverlap(df, step=int(args.nonoverlap_step), anchor=int(args.nonoverlap_anchor))
        fold_frames.append(df)
        fold_ranks.append(rank)

    pooled_source = fold_frames_full if args.pooled_nonoverlap_mode == "global" else fold_frames
    pooled = build_pooled_unique_date_series(pooled_source)
    if args.nonoverlap_step > 1 and args.pooled_nonoverlap_mode == "global":
        pooled = subsample_nonoverlap(
            pooled.sort_values("date").reset_index(drop=True),
            step=int(args.nonoverlap_step),
            anchor=int(args.nonoverlap_anchor),
        )

    pooled["bl_roll_sharpe"] = rolling_sharpe(
        pooled["bl_net_logret"], window=args.rolling_window, min_periods=min_periods, annualization=annualization
    )
    pooled["mkt_roll_sharpe"] = rolling_sharpe(
        pooled["mkt_net_logret"], window=args.rolling_window, min_periods=min_periods, annualization=annualization
    )
    has_ew = args.include_ew and "ew_net_logret" in pooled.columns
    if has_ew:
        pooled["ew_roll_sharpe"] = rolling_sharpe(
            pooled["ew_net_logret"], window=args.rolling_window, min_periods=min_periods, annualization=annualization
        )

    diff = pooled["bl_roll_sharpe"] - pooled["mkt_roll_sharpe"]
    diff_valid = diff.dropna()
    if diff_valid.empty:
        raise ValueError(
            "No valid rolling Sharpe values were produced. "
            f"rows={len(pooled)}, rolling_window={args.rolling_window}, min_periods={min_periods}, "
            f"nonoverlap_step={args.nonoverlap_step}. "
            "Reduce --rolling-window / --min-periods or disable/reduce non-overlap sampling."
        )
    pct_bl_ge_mkt = float((diff_valid >= 0).mean()) if len(diff_valid) else np.nan

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.plot(pooled["date"], pooled["bl_roll_sharpe"], label="BL", linewidth=1.8)
    ax.plot(pooled["date"], pooled["mkt_roll_sharpe"], label="MKT", linewidth=1.6)
    if has_ew:
        ax.plot(pooled["date"], pooled["ew_roll_sharpe"], label="EW", linewidth=1.3, alpha=0.9)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9, alpha=0.5)

    if not args.no_regime_shading and len(diff_valid):
        good = diff >= 0
        bad = diff < 0
        if bool(good.any()):
            ax.fill_between(
                pooled["date"],
                0,
                1,
                where=good,
                transform=ax.get_xaxis_transform(),
                color="#2E8B57",
                alpha=0.08,
                label="BL >= MKT (rolling Sharpe)",
            )
        if bool(bad.any()):
            ax.fill_between(
                pooled["date"],
                0,
                1,
                where=bad,
                transform=ax.get_xaxis_transform(),
                color="#B22222",
                alpha=0.05,
                label="BL < MKT (rolling Sharpe)",
            )

    cfg_lbl = config_display_label(args.config)
    split_lbl = split_display_label(args.split)
    precedence = " > ".join([f"k{r:02d}" for r in sorted(set(fold_ranks), reverse=True)])
    window_lbl = "12M" if (args.rolling_window == 252 and args.nonoverlap_step <= 1) else f"{args.rolling_window}-obs"
    ax.set_ylabel(r"Annualized Rolling Sharpe ($\sqrt{252 / H}$)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    token_cfg = sanitize_token(args.config)
    sampling_token = (
        f"_step{args.nonoverlap_step}_a{args.nonoverlap_anchor}"
        if args.nonoverlap_step > 1
        else ""
    )
    pooled_mode_token = (
        f"_p{args.pooled_nonoverlap_mode}"
        if args.nonoverlap_step > 1
        else ""
    )
    window_token = f"_w{args.rolling_window}"
    fig_path = out_dir / f"rolling_sharpe_pooled_unique_dates_{token_cfg}_{args.split}_seed{args.seed}.png"
    fig_path = fig_path.with_name(fig_path.stem + window_token + sampling_token + pooled_mode_token + fig_path.suffix)
    fig.savefig(fig_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    csv_path = out_dir / f"rolling_sharpe_pooled_unique_dates_{token_cfg}_{args.split}_seed{args.seed}.csv"
    csv_path = csv_path.with_name(csv_path.stem + window_token + sampling_token + pooled_mode_token + csv_path.suffix)
    cols = [
        "date",
        "fold_rank",
        "bl_net_logret",
        "mkt_net_logret",
        "bl_roll_sharpe",
        "mkt_roll_sharpe",
    ]
    if has_ew:
        cols.extend(["ew_net_logret", "ew_roll_sharpe"])
    pooled[cols].to_csv(csv_path, index=False)

    print(f"Results source: {results_dir}")
    print(f"Saved rolling Sharpe figure: {fig_path}")
    print(f"Saved rolling Sharpe CSV:    {csv_path}")


if __name__ == "__main__":
    main()
