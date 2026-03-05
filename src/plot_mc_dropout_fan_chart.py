#!/usr/bin/env python3
"""
Inference-only MC Dropout fan chart for a representative factor forecast.

This script reuses existing trained checkpoints and sequence artifacts.
No model retraining is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from backtest_bl_factor_monthly import LSTMFactor, mc_predict, sequence_output_dir
from split_spec_utils import load_split_spec, parse_iso_date

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_RESULTS_DATE = "latest"
DEFAULT_UNIVERSE = "equity"
DEFAULT_FOLD = "05"
DEFAULT_SPLIT = "test"
DEFAULT_ABLATION = "factors_plus_macro"
DEFAULT_HORIZON = 21
DEFAULT_TIME_STEPS = 63
DEFAULT_FACTOR = "MKT"
DEFAULT_MC_SAMPLES = 200
DEFAULT_SEED = 123
DEFAULT_RUN_DIR_TEMPLATE = "final_lock_k{fold}_c10_t010_d15"
DEFAULT_OUT_SUBDIR = "MC Dropout fan chart"
DEFAULT_BAND_MODE = "hybrid_calibrated"
DEFAULT_CONFIG_LABEL = "c10_t0.1_d1.5"
DEFAULT_TAU = 0.10
DEFAULT_DELTA = 1.5
DEFAULT_COST_BPS = 10
DEFAULT_OMEGA_ERROR_WINDOW = 24
DEFAULT_OMEGA_WARMUP_MIN = 6
DEFAULT_OMEGA_VAR_FLOOR = 1e-8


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
    out = results_root / str(results_date)
    if not out.exists() or not out.is_dir():
        raise FileNotFoundError(f"Requested results date directory not found: {out}")
    return out


def normalize_fold_id(raw_fold: str) -> tuple[str, int]:
    token = str(raw_fold).strip().lower()
    if token.startswith("k"):
        token = token[1:]
    if not token.isdigit():
        raise ValueError(f"Invalid fold id '{raw_fold}'. Expected values like 05, 5, or k05.")
    rank = int(token)
    if rank <= 0:
        raise ValueError(f"Invalid fold id '{raw_fold}'. Fold rank must be positive.")
    return f"{rank:02d}", rank


def split_display_label(split: str) -> str:
    token = str(split).strip().lower()
    if token == "test":
        return "TEST"
    if token == "val":
        return "VAL"
    if token == "train":
        return "TRAIN"
    return str(split).upper()


def sanitize_token(token: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(token)).strip("_")


def quantile_linear(x: np.ndarray, alpha: float) -> float:
    q_fn = np.quantile
    try:
        return float(q_fn(x, float(alpha), method="linear"))
    except TypeError:
        return float(q_fn(x, float(alpha), interpolation="linear"))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def set_reproducible(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def parse_config_display_label(config_label: str) -> str:
    """
    Render common config token format into display notation.
    Example: c10_t0.1_d1.5 -> cost=10 bps, tau=0.10, delta=1.5
    """
    m = re.fullmatch(r"c(?P<c>\d+)_t(?P<t>\d+(?:\.\d+)?)_d(?P<d>\d+(?:\.\d+)?)", str(config_label).strip())
    if not m:
        return str(config_label)
    c = int(m.group("c"))
    t = float(m.group("t"))
    d = m.group("d")
    return rf"cost={c} bps, $\tau={t:.2f}$, $\delta={d}$"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate MC Dropout factor fan chart from existing checkpoints.")
    ap.add_argument("--results-date", default=DEFAULT_RESULTS_DATE, help="Results date folder under results/ (latest or YYYY-MM-DD).")
    ap.add_argument("--universe", default=DEFAULT_UNIVERSE, help="Universe id used by sequence artifacts (default: equity).")
    ap.add_argument("--fold", default=DEFAULT_FOLD, help="Representative fold id (default: 05).")
    ap.add_argument("--split", default=DEFAULT_SPLIT, choices=["train", "val", "test"], help="Split to evaluate (default: test).")
    ap.add_argument("--ablation", default=DEFAULT_ABLATION, help="Ablation mode for sequence dir (default: factors_plus_macro).")
    ap.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="Forecast horizon in trading days (default: 21).")
    ap.add_argument("--time-steps", type=int, default=DEFAULT_TIME_STEPS, help="LSTM lookback length (default: 63).")
    ap.add_argument("--factor", default=DEFAULT_FACTOR, help="Factor name for fan chart (default: MKT).")
    ap.add_argument("--mc-samples", type=int, default=DEFAULT_MC_SAMPLES, help="MC dropout forward passes (default: 200).")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Checkpoint seed + inference RNG seed (default: 123).")
    ap.add_argument("--run-dir-template", default=DEFAULT_RUN_DIR_TEMPLATE, help="Template for fold run dir under results date.")
    ap.add_argument(
        "--band-mode",
        choices=["raw_mc", "hybrid_calibrated"],
        default=DEFAULT_BAND_MODE,
        help="Uncertainty band mode: raw MC quantiles or hybrid calibrated quantiles (default: hybrid_calibrated).",
    )
    ap.add_argument(
        "--omega-error-window",
        type=int,
        default=DEFAULT_OMEGA_ERROR_WINDOW,
        help="Trailing matured-error window for hybrid calibration (default: 24).",
    )
    ap.add_argument(
        "--omega-warmup-min",
        type=int,
        default=DEFAULT_OMEGA_WARMUP_MIN,
        help="Warmup count for alpha ramp in hybrid calibration (default: 6).",
    )
    ap.add_argument(
        "--omega-var-floor",
        type=float,
        default=DEFAULT_OMEGA_VAR_FLOOR,
        help="Variance floor for MC and calibrated variances (default: 1e-8).",
    )
    ap.add_argument("--q-low", type=float, default=0.05, help="Lower fan quantile (default: 0.05).")
    ap.add_argument("--q-high", type=float, default=0.95, help="Upper fan quantile (default: 0.95).")
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu", help="Inference device (default: cpu).")
    ap.add_argument("--dpi", type=int, default=160, help="Figure DPI (default: 160).")
    ap.add_argument("--out-subdir", default=DEFAULT_OUT_SUBDIR, help="Output subdir under results/<date>/.")
    ap.add_argument("--config-label", default=DEFAULT_CONFIG_LABEL, help="Config label shown in figure title.")
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU, help="Tau shown in title annotation.")
    ap.add_argument("--delta", type=float, default=DEFAULT_DELTA, help="Delta shown in title annotation.")
    ap.add_argument("--cost-bps", type=int, default=DEFAULT_COST_BPS, help="Cost (bps) shown in title annotation.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.horizon <= 0:
        raise ValueError("--horizon must be a positive integer.")
    if args.time_steps <= 0:
        raise ValueError("--time-steps must be a positive integer.")
    if args.mc_samples < 2:
        raise ValueError("--mc-samples must be >= 2.")
    if not (0.0 < float(args.q_low) < float(args.q_high) < 1.0):
        raise ValueError("Require 0 < q_low < q_high < 1.")
    if int(args.omega_error_window) <= 0:
        raise ValueError("--omega-error-window must be a positive integer.")
    if int(args.omega_warmup_min) <= 0:
        raise ValueError("--omega-warmup-min must be a positive integer.")
    if float(args.omega_var_floor) <= 0.0:
        raise ValueError("--omega-var-floor must be > 0.")

    fold_token, fold_rank = normalize_fold_id(args.fold)
    project_root = Path(__file__).resolve().parent.parent
    results_dir = resolve_results_dir(project_root / "results", args.results_date)

    run_dir_name = args.run_dir_template.format(fold=fold_token)
    run_root = results_dir / run_dir_name
    model_path = run_root / "cache" / f"train_seed_{args.seed}" / "lstm_mc_dropout.pt"
    train_metrics_path = run_root / "cache" / f"train_seed_{args.seed}" / "train_metrics.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    split_spec_path = project_root / "configs" / "splits" / f"wf_ratio_k{fold_token}.json"
    split_spec = load_split_spec(split_spec_path)
    expected_split_label = str(split_spec.get("split_label", f"wf_ratio_k{fold_token}"))

    seq_dir = sequence_output_dir(
        project_root=project_root,
        universe=str(args.universe),
        horizon=int(args.horizon),
        time_steps=int(args.time_steps),
        ablation_mode=str(args.ablation),
    )
    split_meta_path = seq_dir / "split_meta.json"
    if not split_meta_path.exists():
        raise FileNotFoundError(f"Missing split metadata: {split_meta_path}")
    split_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))
    seq_split_label = str(split_meta.get("split_label", ""))
    if seq_split_label != expected_split_label:
        raise ValueError(
            "Sequence split mismatch for reproducible fan-chart inference. "
            f"Fold k{fold_token} expects sequence split_label={expected_split_label}, "
            f"but current sequence artifacts are {seq_split_label} at {seq_dir}. "
            "Regenerate sequence artifacts for this fold or run with the matching fold."
        )

    x = np.load(seq_dir / f"X_{args.split}.npy", mmap_mode="r")
    y = np.load(seq_dir / f"y_{args.split}.npy", mmap_mode="r")
    d = np.load(seq_dir / f"date_{args.split}.npy", mmap_mode="r").astype("int64", copy=False)
    m = np.load(seq_dir / f"maturity_{args.split}.npy", mmap_mode="r").astype("int64", copy=False)
    factor_map_path = seq_dir / "factor_map.json"
    factor_map = json.loads(factor_map_path.read_text(encoding="utf-8")) if factor_map_path.exists() else {}
    factor_names = list(split_meta.get("factor_cols") or factor_map.get("factors") or [])
    feature_cols = list(split_meta.get("feature_cols") or factor_map.get("feature_cols") or [])
    if not factor_names:
        raise ValueError("No factor names found in split metadata/factor map.")
    if args.factor not in factor_names:
        raise ValueError(f"--factor {args.factor} not found. Available: {factor_names}")
    factor_idx = int(factor_names.index(args.factor))

    windows = {k: parse_iso_date(v) for k, v in split_spec["windows"].items()}
    if args.split == "train":
        eval_start, eval_end = windows["train_start"], windows["train_end"]
    elif args.split == "val":
        eval_start, eval_end = windows["val_start"], windows["val_end"]
    else:
        eval_start, eval_end = windows["test_start"], windows["test_end"]
    eval_start_ts = pd.Timestamp(eval_start)
    eval_end_ts = pd.Timestamp(eval_end)

    month_dates = pd.Series(pd.to_datetime(pd.Series(d.astype("int64"), dtype="datetime64[ns]")).dt.normalize().unique()).sort_values()
    month_dates = month_dates[(month_dates >= eval_start_ts) & (month_dates <= eval_end_ts)]
    month_dates_ns = [int(np.datetime64(ts, "ns").astype("int64")) for ts in month_dates]

    seq_idx_by_dns: dict[int, int] = {}
    dup_dns: list[int] = []
    for seq_i, seq_dns in enumerate(d.tolist()):
        key = int(seq_dns)
        if key in seq_idx_by_dns:
            dup_dns.append(key)
            continue
        seq_idx_by_dns[key] = int(seq_i)
    if dup_dns:
        dup_dates = pd.to_datetime(pd.Series(sorted(set(dup_dns)), dtype="datetime64[ns]")).dt.strftime("%Y-%m-%d").tolist()
        sample = ", ".join(dup_dates[:5])
        raise ValueError(
            "Duplicate signal dates found in sequence split. "
            f"count={len(dup_dns)} unique={len(set(dup_dns))}. "
            f"Examples: {sample}. "
            "Expected invariant: one sample per signal date."
        )

    ckpt = torch.load(model_path, map_location="cpu")
    cfg = ckpt["config"]
    ckpt_factors = list(cfg.get("factor_names") or [])
    ckpt_features = list(cfg.get("feature_cols") or [])
    ckpt_time_steps = int(cfg.get("time_steps", -1))
    ckpt_horizon = int(cfg.get("horizon", -1))
    if ckpt_factors and ckpt_factors != factor_names:
        raise ValueError(
            "Checkpoint/sequence factor ordering mismatch. "
            f"checkpoint={ckpt_factors} sequence={factor_names}"
        )
    if ckpt_features and feature_cols and ckpt_features != feature_cols:
        raise ValueError(
            "Checkpoint/sequence feature ordering mismatch. "
            "Refusing to run to avoid mislabeled fan-chart outputs."
        )
    if ckpt_time_steps != int(args.time_steps):
        raise ValueError(
            f"Checkpoint time_steps={ckpt_time_steps} != --time-steps={args.time_steps}."
        )
    if ckpt_horizon != int(args.horizon):
        raise ValueError(
            f"Checkpoint horizon={ckpt_horizon} != --horizon={args.horizon}."
        )
    model = LSTMFactor(
        cfg["input_size"],
        cfg["output_size"],
        cfg["hidden_size"],
        cfg["num_layers"],
        cfg["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available.")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model = model.to(device)
    set_reproducible(int(args.seed), device)

    rows: list[dict[str, object]] = []
    err_hist: list[tuple[int, float]] = []
    for i, dns in enumerate(month_dates_ns):
        seq_idx = seq_idx_by_dns.get(int(dns))
        if seq_idx is None:
            continue
        x_i = np.asarray(x[seq_idx : seq_idx + 1], dtype=np.float32)
        p_mc = mc_predict(model, x_i, int(args.mc_samples), device)
        draws = np.asarray(p_mc[:, factor_idx], dtype=np.float64)
        draws = draws[np.isfinite(draws)]
        if draws.size == 0:
            continue

        signal_date = pd.Timestamp(np.datetime64(int(d[seq_idx]), "ns")).normalize()
        maturity_date = pd.Timestamp(np.datetime64(int(m[seq_idx]), "ns")).normalize()
        mean_pred = float(np.mean(draws))
        realized = float(y[seq_idx, factor_idx]) if np.isfinite(float(y[seq_idx, factor_idx])) else np.nan
        draw_var = float(np.var(draws, ddof=1)) if draws.size > 1 else 0.0
        var_mc = max(draw_var, float(args.omega_var_floor))

        matured_errors = [e for (mn, e) in err_hist if mn <= int(dns) and np.isfinite(e)]
        matured_count = int(len(matured_errors))
        alpha = min(1.0, matured_count / max(1, int(args.omega_warmup_min)))
        var_err = var_mc
        if matured_count >= 2:
            var_err = float(np.var(np.asarray(matured_errors[-int(args.omega_error_window) :], dtype=np.float64), ddof=1))
        var_used = max((1.0 - alpha) * var_mc + alpha * var_err, float(args.omega_var_floor))

        if args.band_mode == "hybrid_calibrated":
            if draw_var > 0.0:
                scale = float(np.sqrt(var_used / draw_var))
                draws_band = mean_pred + (draws - mean_pred) * scale
            else:
                draws_band = np.full_like(draws, fill_value=mean_pred, dtype=np.float64)
        else:
            draws_band = draws

        q_low = quantile_linear(draws_band, float(args.q_low))
        q_med = quantile_linear(draws_band, 0.50)
        q_high = quantile_linear(draws_band, float(args.q_high))
        row = {
            "fold": f"k{fold_token}",
            "fold_rank": int(fold_rank),
            "signal_date": signal_date.strftime("%Y-%m-%d"),
            "maturity_date": maturity_date.strftime("%Y-%m-%d"),
            "factor": str(args.factor),
            "mc_samples": int(args.mc_samples),
            "band_mode": str(args.band_mode),
            "pred_mean": mean_pred,
            "pred_std": float(np.std(draws, ddof=1)) if draws.size > 1 else 0.0,
            "pred_q_low": float(q_low),
            "pred_q50": float(q_med),
            "pred_q_high": float(q_high),
            "var_i_mc": float(var_mc),
            "a_i": float(alpha),
            "var_i_err": float(var_err),
            "var_i_used": float(var_used),
            "matured_error_count": int(matured_count),
            "realized_fwd_logret": float(realized),
        }
        rows.append(row)
        if np.isfinite(realized):
            err_hist.append((int(m[seq_idx]), float(realized - mean_pred)))
        if (i + 1) % 150 == 0:
            print(f"[progress] processed {i + 1}/{len(month_dates_ns)} dates...")

    if not rows:
        raise RuntimeError("No fan-chart rows produced.")

    df = pd.DataFrame(rows).sort_values("signal_date").reset_index(drop=True)
    out_dir = results_dir / str(args.out_subdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q_lo_pct = int(round(float(args.q_low) * 100))
    q_hi_pct = int(round(float(args.q_high) * 100))
    mode_token = "hybrid" if str(args.band_mode) == "hybrid_calibrated" else "raw"
    omega_token = ""
    if str(args.band_mode) == "hybrid_calibrated":
        var_floor_tok = sanitize_token(f"{float(args.omega_var_floor):.1e}")
        omega_token = (
            f"_ow{int(args.omega_error_window)}"
            f"_owm{int(args.omega_warmup_min)}"
            f"_ovf{var_floor_tok}"
        )
    base = (
        f"mc_dropout_fan_k{fold_token}_{args.split}_{sanitize_token(args.factor)}"
        f"_seed{args.seed}_s{args.mc_samples}_q{q_lo_pct:02d}-{q_hi_pct:02d}_{mode_token}{omega_token}"
    )
    csv_path = out_dir / f"{base}.csv"
    png_path = out_dir / f"{base}.png"
    meta_path = out_dir / f"{base}.json"

    df.to_csv(csv_path, index=False)

    plot_df = df.copy()
    plot_df["signal_date"] = pd.to_datetime(plot_df["signal_date"], errors="coerce")
    plot_df = plot_df.dropna(subset=["signal_date"]).sort_values("signal_date")

    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    band_label = (
        f"Hybrid-calibrated {q_lo_pct}th-{q_hi_pct}th percentile"
        if args.band_mode == "hybrid_calibrated"
        else f"Raw MC {q_lo_pct}th-{q_hi_pct}th percentile"
    )
    ax.fill_between(
        plot_df["signal_date"],
        pd.to_numeric(plot_df["pred_q_low"], errors="coerce"),
        pd.to_numeric(plot_df["pred_q_high"], errors="coerce"),
        alpha=0.22,
        label=band_label,
    )
    ax.plot(plot_df["signal_date"], pd.to_numeric(plot_df["pred_mean"], errors="coerce"), linewidth=1.6, label="MC mean forecast")
    ax.plot(plot_df["signal_date"], pd.to_numeric(plot_df["pred_q50"], errors="coerce"), linewidth=1.2, alpha=0.95, label="MC median forecast")
    ax.plot(
        plot_df["signal_date"],
        pd.to_numeric(plot_df["realized_fwd_logret"], errors="coerce"),
        linewidth=0.9,
        alpha=0.85,
        label=f"Realized {args.horizon}-day factor return",
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.grid(True, alpha=0.25)
    ax.set_ylabel(f"{args.horizon}-day Log Return")
    raw_cfg_label = str(args.config_label).strip()
    cfg_label = parse_config_display_label(raw_cfg_label)
    if cfg_label == raw_cfg_label:
        cfg_label = rf"cost={int(args.cost_bps)} bps, $\tau={float(args.tau):.2f}$, $\delta={float(args.delta):.1f}$"
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(png_path, dpi=int(args.dpi), bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "results_dir": str(results_dir),
        "out_dir": str(out_dir),
        "run_root": str(run_root),
        "fold": f"k{fold_token}",
        "split": str(args.split),
        "factor": str(args.factor),
        "config_label": str(args.config_label),
        "band_mode": str(args.band_mode),
        "omega_error_window": int(args.omega_error_window),
        "omega_warmup_min": int(args.omega_warmup_min),
        "omega_var_floor": float(args.omega_var_floor),
        "tau": float(args.tau),
        "delta": float(args.delta),
        "cost_bps": int(args.cost_bps),
        "mc_samples": int(args.mc_samples),
        "q_low": float(args.q_low),
        "q_high": float(args.q_high),
        "seed": int(args.seed),
        "device": str(device.type),
        "sequence_dir": str(seq_dir),
        "sequence_split_label": seq_split_label,
        "expected_split_label": expected_split_label,
        "split_spec_path": str(split_spec_path),
        "model_path": str(model_path),
        "train_metrics_path": str(train_metrics_path),
        "n_rows": int(len(df)),
        "signal_date_min": str(df["signal_date"].iloc[0]),
        "signal_date_max": str(df["signal_date"].iloc[-1]),
        "csv_path": str(csv_path),
        "png_path": str(png_path),
        "csv_sha256": file_sha256(csv_path),
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Results source: {results_dir}")
    print(f"Saved fan-chart CSV:  {csv_path}")
    print(f"Saved fan-chart PNG:  {png_path}")
    print(f"Saved metadata JSON:  {meta_path}")
    print(f"CSV sha256: {metadata['csv_sha256']}")


if __name__ == "__main__":
    main()
