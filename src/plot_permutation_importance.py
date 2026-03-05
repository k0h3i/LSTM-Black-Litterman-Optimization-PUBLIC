#!/usr/bin/env python3
"""
Plot permutation feature-importance bars from saved attribution artifacts.

Reads per-seed files:
  models/<universe>/wf_ratio_kXX/factor_h{H}_ts{T}__ab_{mode}*__seed_{seed}/attribution_perm_importance.csv

No model retraining is required.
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


DEFAULT_UNIVERSE = "equity"
DEFAULT_FOLD = "01"
DEFAULT_HORIZON = 21
DEFAULT_TIME_STEPS = 63
DEFAULT_ABLATION = "factors_plus_macro"
DEFAULT_SEEDS = [123, 124, 125]
DEFAULT_OUT_DIR = Path("reports") / "figures"
DEFAULT_SHARE_METHOD = "share_of_mean"
DEFAULT_IMPORTANCE_TRANSFORM = "abs"

GROUP_COLORS = {
    "factor": "#1f77b4",
    "macro": "#ff7f0e",
}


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


def sanitize_token(token: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(token)).strip("_")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot permutation feature importance from saved attribution CSV files.")
    ap.add_argument("--universe", default=DEFAULT_UNIVERSE, help="Universe id under models/ (default: equity).")
    ap.add_argument("--fold", default=DEFAULT_FOLD, help="Fold id (default: 01).")
    ap.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="Forecast horizon (default: 21).")
    ap.add_argument("--time-steps", type=int, default=DEFAULT_TIME_STEPS, help="LSTM lookback (default: 63).")
    ap.add_argument("--ablation", default=DEFAULT_ABLATION, help="Ablation mode token in model dir (default: factors_plus_macro).")
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS, help="Seed list (default: 123 124 125).")
    ap.add_argument(
        "--share-method",
        choices=["share_of_mean", "mean_of_share"],
        default=DEFAULT_SHARE_METHOD,
        help="Group-share estimator (default: share_of_mean).",
    )
    ap.add_argument(
        "--importance-transform",
        choices=["abs", "signed"],
        default=DEFAULT_IMPORTANCE_TRANSFORM,
        help="Feature bar transform (default: abs).",
    )
    ap.add_argument("--dpi", type=int, default=170, help="Figure DPI (default: 170).")
    ap.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Output directory relative to project root (default: reports/figures).",
    )
    return ap.parse_args()


def resolve_attr_csv_for_seed(
    *,
    project_root: Path,
    universe: str,
    fold_token: str,
    horizon: int,
    time_steps: int,
    ablation: str,
    seed: int,
) -> Path:
    model_root = project_root / "models" / str(universe) / f"wf_ratio_k{fold_token}"
    if not model_root.exists():
        raise FileNotFoundError(f"Model fold directory not found: {model_root}")

    pattern = (
        f"factor_h{int(horizon)}_ts{int(time_steps)}__ab_{ablation}"
        f"*__seed_{int(seed)}/attribution_perm_importance.csv"
    )
    candidates = sorted(model_root.glob(pattern))
    if not candidates:
        raise FileNotFoundError(
            f"No attribution CSV found for seed {seed} with pattern '{pattern}' under {model_root}"
        )

    if len(candidates) == 1:
        return candidates[0]

    split_token = f"__sp_wf_ratio_k{fold_token}_"
    preferred = [p for p in candidates if split_token in p.parent.name]
    if len(preferred) == 1:
        return preferred[0]
    if len(preferred) > 1:
        preferred = sorted(preferred, key=lambda p: p.stat().st_mtime, reverse=True)
        return preferred[0]

    # Fallback: use newest candidate deterministically.
    candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def load_attribution_csv(path: Path, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["feature", "group", "baseline_mse", "delta_mse_mean", "delta_mse_std", "repeats", "n_samples"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    out = df.copy()
    out["feature"] = out["feature"].astype(str).str.strip()
    out["group"] = out["group"].astype(str).str.strip().str.lower()
    invalid_tokens = {"", "nan", "none", "null"}
    out = out[
        ~out["feature"].str.lower().isin(invalid_tokens)
        & ~out["group"].str.lower().isin(invalid_tokens)
    ].copy()
    out["baseline_mse"] = pd.to_numeric(out["baseline_mse"], errors="coerce")
    out["delta_mse_mean"] = pd.to_numeric(out["delta_mse_mean"], errors="coerce")
    out["delta_mse_std"] = pd.to_numeric(out["delta_mse_std"], errors="coerce")
    out["repeats"] = pd.to_numeric(out["repeats"], errors="coerce")
    out["n_samples"] = pd.to_numeric(out["n_samples"], errors="coerce")
    out["seed"] = int(seed)
    out = out.dropna(subset=["feature", "group", "delta_mse_mean"])
    if out.empty:
        raise ValueError(f"No valid rows after cleaning: {path}")
    return out


def aggregate_feature_importance(stacked: pd.DataFrame, transform: str) -> pd.DataFrame:
    def seed_std(x: pd.Series) -> float:
        arr = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
        if arr.size <= 1:
            return 0.0
        return float(np.std(arr, ddof=1))

    feat = (
        stacked.groupby(["feature", "group"], as_index=False)
        .agg(
            delta_mse_mean=("delta_mse_mean", "mean"),
            delta_mse_abs_mean=("delta_mse_mean", lambda x: float(np.mean(np.abs(np.asarray(list(x), dtype=float))))),
            delta_mse_seed_std=("delta_mse_mean", seed_std),
            delta_mse_within_seed_std_mean=("delta_mse_std", "mean"),
            baseline_mse_mean=("baseline_mse", "mean"),
            repeats_mean=("repeats", "mean"),
            n_samples_mean=("n_samples", "mean"),
            n_seeds=("seed", "nunique"),
        )
        .copy()
    )
    if transform == "abs":
        # Paper-consistent magnitude: mean over seeds of absolute delta.
        feat["importance_plot"] = feat["delta_mse_abs_mean"]
    else:
        feat["importance_plot"] = feat["delta_mse_mean"]
    feat = feat.sort_values("importance_plot", ascending=False, kind="mergesort").reset_index(drop=True)
    return feat


def compute_group_share_share_of_mean(stacked: pd.DataFrame) -> pd.DataFrame:
    """
    Paper Method 1:
      1) Compute per-seed group absolute importance sums.
      2) Average those raw group-abs values across seeds.
      3) Compute shares from the averaged raw values.
    """
    tmp = stacked.copy()
    tmp["abs_importance"] = tmp["delta_mse_mean"].abs()
    per_seed = (
        tmp.groupby(["seed", "group"], as_index=False)["abs_importance"]
        .sum()
        .rename(columns={"abs_importance": "group_abs_seed"})
    )
    grp = (
        per_seed.groupby("group", as_index=False)
        .agg(group_abs=("group_abs_seed", "mean"))
        .copy()
    )
    total = float(grp["group_abs"].sum())
    grp["share"] = grp["group_abs"] / total if total > 0.0 else 0.0
    return grp


def compute_group_share_mean_of_share(stacked: pd.DataFrame) -> pd.DataFrame:
    tmp = stacked.copy()
    tmp["abs_importance"] = tmp["delta_mse_mean"].abs()
    per_seed = (
        tmp.groupby(["seed", "group"], as_index=False)["abs_importance"]
        .sum()
        .rename(columns={"abs_importance": "group_abs_seed"})
    )
    totals = per_seed.groupby("seed", as_index=False)["group_abs_seed"].sum().rename(columns={"group_abs_seed": "total_seed"})
    per_seed = per_seed.merge(totals, on="seed", how="left")
    per_seed["share_seed"] = np.where(per_seed["total_seed"] > 0.0, per_seed["group_abs_seed"] / per_seed["total_seed"], 0.0)
    grp = (
        per_seed.groupby("group", as_index=False)
        .agg(
            share=("share_seed", "mean"),
            share_seed_std=("share_seed", lambda x: float(np.std(np.asarray(list(x), dtype=float), ddof=1)) if len(x) > 1 else 0.0),
        )
        .copy()
    )
    return grp


def pretty_group_label(group: str) -> str:
    g = str(group).strip().lower()
    if g == "factor":
        return "Factors"
    if g == "macro":
        return "Macro"
    return str(group)


def main() -> None:
    args = parse_args()
    fold_token, _ = normalize_fold_id(args.fold)
    if int(args.horizon) <= 0:
        raise ValueError("--horizon must be positive.")
    if int(args.time_steps) <= 0:
        raise ValueError("--time-steps must be positive.")
    if not args.seeds:
        raise ValueError("Provide at least one seed in --seeds.")

    project_root = Path(__file__).resolve().parent.parent
    out_dir = (project_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_to_path: dict[int, Path] = {}
    frames: list[pd.DataFrame] = []
    for seed in [int(s) for s in args.seeds]:
        path = resolve_attr_csv_for_seed(
            project_root=project_root,
            universe=str(args.universe),
            fold_token=fold_token,
            horizon=int(args.horizon),
            time_steps=int(args.time_steps),
            ablation=str(args.ablation),
            seed=seed,
        )
        seed_to_path[seed] = path
        frames.append(load_attribution_csv(path, seed))

    stacked = pd.concat(frames, ignore_index=True)
    features = aggregate_feature_importance(stacked, transform=str(args.importance_transform))

    if str(args.share_method) == "share_of_mean":
        groups = compute_group_share_share_of_mean(stacked)
    else:
        groups = compute_group_share_mean_of_share(stacked)
        groups["group_abs"] = np.nan

    groups["group_label"] = groups["group"].map(pretty_group_label)
    groups = groups.sort_values("share", ascending=False, kind="mergesort").reset_index(drop=True)

    y_labels = list(features["feature"].astype(str))
    y_pos = np.arange(len(y_labels))
    bar_colors = [GROUP_COLORS.get(str(g), "#7f7f7f") for g in features["group"]]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.6, max(4.8, 0.48 * len(y_labels) + 2.2)),
        gridspec_kw={"width_ratios": [3.4, 1.3]},
    )

    ax1.barh(y_pos, features["importance_plot"].to_numpy(dtype=float), color=bar_colors, edgecolor="white", linewidth=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels)
    ax1.invert_yaxis()
    if str(args.importance_transform) == "signed":
        ax1.axvline(0.0, color="black", linewidth=0.8, alpha=0.7)
        ax1.set_xlabel("Mean Permutation Delta MSE (signed)")
    else:
        ax1.set_xlabel("Mean |Permutation Delta MSE|")
    ax1.set_title("Feature-Level Permutation Importance")
    ax1.grid(axis="x", alpha=0.25, linewidth=0.7)
    ax1.set_axisbelow(True)

    legend_handles = []
    for g in ["factor", "macro"]:
        if g in set(features["group"].astype(str)):
            legend_handles.append(plt.Line2D([0], [0], color=GROUP_COLORS[g], lw=6, label=pretty_group_label(g)))
    if legend_handles:
        ax1.legend(handles=legend_handles, loc="lower right", frameon=True)

    ax2.bar(groups["group_label"], groups["share"].to_numpy(dtype=float), color=[GROUP_COLORS.get(str(g), "#7f7f7f") for g in groups["group"]])
    ax2.set_ylim(0.0, max(1.0, float(groups["share"].max()) * 1.18))
    ax2.set_ylabel("Share")
    ax2.set_title("Group Share")
    ax2.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax2.set_axisbelow(True)
    for i, v in enumerate(groups["share"].to_numpy(dtype=float)):
        ax2.text(i, v + 0.02, f"{100.0 * v:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()

    seed_token = "-".join(str(int(s)) for s in args.seeds)
    base = (
        f"perm_importance_k{fold_token}_{sanitize_token(args.ablation)}"
        f"_h{int(args.horizon)}_ts{int(args.time_steps)}_s{seed_token}"
        f"_{sanitize_token(args.share_method)}_{sanitize_token(args.importance_transform)}"
    )
    png_path = out_dir / f"{base}.png"
    feat_csv = out_dir / f"{base}_features.csv"
    group_csv = out_dir / f"{base}_groups.csv"
    seed_csv = out_dir / f"{base}_seed_paths.csv"
    meta_json = out_dir / f"{base}.json"

    fig.savefig(png_path, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)

    features.to_csv(feat_csv, index=False)
    groups.to_csv(group_csv, index=False)
    pd.DataFrame(
        [{"seed": int(k), "attribution_csv": str(v)} for k, v in sorted(seed_to_path.items(), key=lambda kv: kv[0])]
    ).to_csv(seed_csv, index=False)

    alt_share = compute_group_share_mean_of_share(stacked)
    alt_share = alt_share.sort_values("group", kind="mergesort").reset_index(drop=True)
    meta = {
        "fold": f"k{fold_token}",
        "universe": str(args.universe),
        "horizon": int(args.horizon),
        "time_steps": int(args.time_steps),
        "ablation": str(args.ablation),
        "seeds": [int(s) for s in args.seeds],
        "share_method_selected": str(args.share_method),
        "importance_transform": str(args.importance_transform),
        "outputs": {
            "png": str(png_path),
            "features_csv": str(feat_csv),
            "groups_csv": str(group_csv),
            "seed_paths_csv": str(seed_csv),
        },
        "group_share_selected": groups[["group", "share"]].to_dict(orient="records"),
        "group_share_mean_of_share": alt_share[["group", "share"]].to_dict(orient="records"),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved figure:       {png_path}")
    print(f"Saved features CSV: {feat_csv}")
    print(f"Saved groups CSV:   {group_csv}")
    print(f"Saved seed paths:   {seed_csv}")
    print(f"Saved metadata:     {meta_json}")
    for _, row in groups.iterrows():
        print(f"{pretty_group_label(row['group'])}: {100.0 * float(row['share']):.2f}%")


if __name__ == "__main__":
    main()
