#!/usr/bin/env python3
"""
Plot cumulative wealth curves from existing backtest monthly.csv outputs.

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
import math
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
    ap = argparse.ArgumentParser(description="Plot cumulative wealth curves from existing monthly.csv backtest outputs.")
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
        "--y-space",
        choices=["wealth", "log_cum"],
        default="wealth",
        help="Plot either cumulative wealth index (exp cumulative log return) or cumulative log return.",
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


def series_for_space(cum_log: pd.Series, y_space: str, rebase: bool = True) -> pd.Series:
    s = pd.to_numeric(cum_log, errors="coerce")
    if len(s) == 0:
        return s
    if rebase:
        s = s - float(s.iloc[0])
    if y_space == "log_cum":
        return s
    return np.exp(s)


def y_axis_label(y_space: str) -> str:
    if y_space == "log_cum":
        return "Rebased Cumulative Log Return (Start = 0.0)"
    return "Cumulative Wealth Index (Start = 1.0)"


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
    """
    Format config token into display notation when possible.
    Example: c10_t0.1_d1.5 -> cost=10 bps, τ=0.10, δ=1.5
    """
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
    """Apply fixed-step subsampling by row index after date sort."""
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


def enrich_cumulative_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["bl_cum_log"] = out["bl_net_logret"].cumsum()
    out["mkt_cum_log"] = out["mkt_net_logret"].cumsum()
    if "ew_net_logret" in out.columns:
        ew = pd.to_numeric(out["ew_net_logret"], errors="coerce")
        out["ew_cum_log"] = ew.cumsum() if ew.notna().all() else np.nan
    return out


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
    pooled_unique["bl_cum_log"] = pooled_unique["bl_net_logret"].cumsum()
    pooled_unique["mkt_cum_log"] = pooled_unique["mkt_net_logret"].cumsum()
    if "ew_net_logret" in pooled_unique.columns:
        ew = pd.to_numeric(pooled_unique["ew_net_logret"], errors="coerce")
        if ew.notna().all():
            pooled_unique["ew_cum_log"] = ew.cumsum()
    return pooled_unique


def sanitize_token(token: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(token))


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    results_root = project_root / "results"
    results_dir = resolve_results_dir(results_root, args.results_date)
    out_dir = (project_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.nonoverlap_step < 0:
        raise ValueError("--nonoverlap-step must be >= 0.")

    fold_frames: list[pd.DataFrame] = []
    fold_frames_full: list[pd.DataFrame] = []
    fold_tokens: list[str] = []
    for raw_fold in args.folds:
        fold_id, fold_rank = normalize_fold_id(raw_fold)
        df_full = load_fold_monthly(
            results_dir=results_dir,
            fold=fold_id,
            split=str(args.split),
            config=str(args.config),
            seed=int(args.seed),
            config_dir_template=str(args.config_dir_template),
        )
        df_full["fold"] = f"k{fold_id}"
        df_full["fold_rank"] = fold_rank
        fold_frames_full.append(df_full.copy())

        df = subsample_nonoverlap(
            df_full,
            step=int(args.nonoverlap_step),
            anchor=int(args.nonoverlap_anchor),
        )
        df["fold"] = f"k{fold_id}"
        df["fold_rank"] = fold_rank
        df = enrich_cumulative_columns(df)
        fold_frames.append(df)
        fold_tokens.append(f"k{fold_id}")

    n_folds = len(fold_frames)
    split_lbl = split_display_label(args.split)
    cfg_lbl = config_display_label(args.config)
    note_text = (
        f"Note: per-fold non-overlapping sampling with step={args.nonoverlap_step}, anchor={args.nonoverlap_anchor}."
        if args.nonoverlap_step > 1
        else ""
    )
    ncols = 2
    nrows = int(math.ceil(n_folds / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(13, 3.8 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    for i, frame in enumerate(fold_frames):
        ax = axes_flat[i]
        x = frame["date"]
        bl_y = series_for_space(frame["bl_cum_log"], args.y_space, rebase=True)
        mkt_y = series_for_space(frame["mkt_cum_log"], args.y_space, rebase=True)
        ax.plot(x, bl_y, label="BL", linewidth=1.6)
        ax.plot(x, mkt_y, label="MKT", linewidth=1.4)
        if "ew_cum_log" in frame.columns and pd.to_numeric(frame["ew_cum_log"], errors="coerce").notna().all():
            ew_y = series_for_space(frame["ew_cum_log"], args.y_space, rebase=True)
            ax.plot(x, ew_y, label="EW", linewidth=1.2, alpha=0.9)

        start = frame["date"].iloc[0].strftime("%Y-%m-%d")
        end = frame["date"].iloc[-1].strftime("%Y-%m-%d")
        ax.set_title(f"{frame['fold'].iloc[0]} ({start} to {end}, N={len(frame)})", fontsize=10)
        ax.set_ylabel(y_axis_label(args.y_space))
        ax.grid(True, alpha=0.25)
        if i % ncols == 0:
            ax.legend(loc="best", fontsize=8)

    for j in range(n_folds, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.tight_layout()

    token_cfg = sanitize_token(args.config)
    folds_token = "-".join(fold_tokens)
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
    by_fold_path = out_dir / f"cum_{args.y_space}_by_fold_{folds_token}_{token_cfg}_{args.split}_seed{args.seed}.png"
    by_fold_path = by_fold_path.with_name(by_fold_path.stem + sampling_token + by_fold_path.suffix)
    fig.savefig(by_fold_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    pooled_source = fold_frames_full if args.pooled_nonoverlap_mode == "global" else fold_frames
    pooled = build_pooled_unique_date_series(pooled_source)
    if args.nonoverlap_step > 1 and args.pooled_nonoverlap_mode == "global":
        pooled = subsample_nonoverlap(
            pooled.sort_values("date").reset_index(drop=True),
            step=int(args.nonoverlap_step),
            anchor=int(args.nonoverlap_anchor),
        )
    pooled = enrich_cumulative_columns(pooled)

    pooled_note_text = ""
    if args.nonoverlap_step > 1:
        if args.pooled_nonoverlap_mode == "global":
            pooled_note_text = (
                f"Note: strict global non-overlap after pooled date dedupe "
                f"(step={args.nonoverlap_step}, anchor={args.nonoverlap_anchor})."
            )
        else:
            pooled_note_text = (
                f"Note: pooled series inherits per-fold non-overlap sampling "
                f"(step={args.nonoverlap_step}, anchor={args.nonoverlap_anchor})."
            )
    precedence = " > ".join([f"k{r:02d}" for r in sorted({int(f['fold_rank'].iloc[0]) for f in fold_frames}, reverse=True)])
    fig2, ax2 = plt.subplots(figsize=(11.5, 4.5))
    ax2.plot(pooled["date"], series_for_space(pooled["bl_cum_log"], args.y_space, rebase=True), label="BL", linewidth=1.7)
    ax2.plot(pooled["date"], series_for_space(pooled["mkt_cum_log"], args.y_space, rebase=True), label="MKT", linewidth=1.5)
    if "ew_cum_log" in pooled.columns and pd.to_numeric(pooled["ew_cum_log"], errors="coerce").notna().all():
        ax2.plot(pooled["date"], series_for_space(pooled["ew_cum_log"], args.y_space, rebase=True), label="EW", linewidth=1.3, alpha=0.9)
    ax2.set_ylabel(y_axis_label(args.y_space))
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="best")
    fig2.tight_layout()

    pooled_path = out_dir / f"cum_{args.y_space}_pooled_unique_dates_{token_cfg}_{args.split}_seed{args.seed}.png"
    pooled_path = pooled_path.with_name(pooled_path.stem + sampling_token + pooled_mode_token + pooled_path.suffix)
    fig2.savefig(pooled_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig2)

    pooled_csv = out_dir / f"cum_pooled_unique_dates_{token_cfg}_{args.split}_seed{args.seed}.csv"
    pooled_csv = pooled_csv.with_name(pooled_csv.stem + sampling_token + pooled_mode_token + pooled_csv.suffix)
    pooled_export_cols = ["date", "fold_rank", "bl_net_logret", "mkt_net_logret", "bl_cum_log", "mkt_cum_log"]
    if "ew_net_logret" in pooled.columns:
        pooled_export_cols.append("ew_net_logret")
    if "ew_cum_log" in pooled.columns:
        pooled_export_cols.append("ew_cum_log")
    pooled[pooled_export_cols].to_csv(pooled_csv, index=False)

    print(f"Results source: {results_dir}")
    print(f"Saved by-fold figure: {by_fold_path}")
    print(f"Saved pooled figure:  {pooled_path}")
    print(f"Saved pooled CSV:     {pooled_csv}")


if __name__ == "__main__":
    main()
