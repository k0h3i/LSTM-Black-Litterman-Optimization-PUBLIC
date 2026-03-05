#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from datetime import datetime
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from manifest_gate import gate_canonical
from split_spec_utils import default_run_tag_from_spec, load_split_spec, parse_iso_date
from universe_utils import (
    load_data_version,
    load_deprecation_policy,
    load_symbols_manifest,
    path_to_project_rel,
    path_to_project_rel_or_fail,
    resolve_maybe_relative,
    symbols_set_from_manifest,
)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ABLATION_CHOICES = [
    "none",
    "factors_only",
    "factors_plus_macro",
    "macro_only",
    "factors_plus_shuffled_macro",
]
RISK_MODEL_CHOICES = ["asset", "factor"]


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def sequence_output_dir(project_root: Path, universe: str, horizon: int, time_steps: int, ablation_mode: str) -> Path:
    base = project_root / "curated" / universe / "factor_sequences" / f"h{horizon}_ts{time_steps}"
    if ablation_mode == "none":
        return base
    return Path(str(base) + f"__ab_{ablation_mode}")


def sanitize_split_label_for_path(raw: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw).strip()).strip("._-")
    return token or "split"


def model_output_dir(
    project_root: Path,
    universe: str,
    horizon: int,
    time_steps: int,
    ablation_mode: str,
    split_label: str,
) -> Path:
    split_token = sanitize_split_label_for_path(split_label)
    base = project_root / "models" / universe / split_token / f"factor_h{horizon}_ts{time_steps}"
    if ablation_mode == "none":
        return base
    return Path(str(base) + f"__ab_{ablation_mode}")


def model_output_dir_legacy(project_root: Path, universe: str, horizon: int, time_steps: int, ablation_mode: str) -> Path:
    base = project_root / "models" / universe / f"factor_h{horizon}_ts{time_steps}"
    if ablation_mode == "none":
        return base
    return Path(str(base) + f"__ab_{ablation_mode}")


def resolve_results_root(project_root: Path, results_dir: Optional[str]) -> Path:
    if results_dir:
        return resolve_maybe_relative(project_root, results_dir)
    return project_root / "results" / datetime.now().strftime("%Y-%m-%d")


def ridge_pd(a: np.ndarray, eps: float) -> np.ndarray:
    a = 0.5 * (a + a.T)
    return a + eps * np.eye(a.shape[0])


def ensure_psd_finite(
    matrix: np.ndarray,
    name: str,
    base_ridge: float,
    max_tries: int,
    context: str,
) -> Tuple[np.ndarray, bool]:
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise RuntimeError(f"{name} must be square. context={context} shape={a.shape}")
    a = 0.5 * (a + a.T)
    if not np.all(np.isfinite(a)):
        raise RuntimeError(f"{name} contains non-finite values before repair. context={context}")

    diag = np.diag(a)
    scale = float(np.nanmean(diag)) if diag.size else 1.0
    if not np.isfinite(scale):
        scale = 1.0
    scale = max(1e-12, scale)
    jitter0 = max(float(base_ridge) * scale, 1e-12)
    eye = np.eye(a.shape[0], dtype=np.float64)

    best_min_eig = float("nan")
    for k in range(max(1, int(max_tries))):
        if k == 0:
            jitter = 0.0
        else:
            jitter = jitter0 * (10.0 ** (k - 1))
        a_try = a if jitter == 0.0 else (a + jitter * eye)
        if not np.all(np.isfinite(a_try)):
            continue
        min_eig = float(np.min(np.linalg.eigvalsh(a_try)))
        best_min_eig = min_eig
        if min_eig >= -1e-12:
            return a_try, bool(jitter > 0.0)

    raise RuntimeError(
        f"{name} unrecoverable after PSD/finite repair attempts. "
        f"context={context} min_eig={best_min_eig:.6e} base_ridge={base_ridge} max_tries={max_tries}"
    )


def solve_with_fallback(a: np.ndarray, b: np.ndarray, counters: Dict[str, int]) -> np.ndarray:
    try:
        return np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        counters["solver_fallback_count"] = int(counters.get("solver_fallback_count", 0)) + 1
        return np.linalg.pinv(a) @ b


def invert_with_fallback(a: np.ndarray, counters: Dict[str, int]) -> np.ndarray:
    try:
        cond = float(np.linalg.cond(a))
    except Exception:
        cond = float("inf")
    if not np.isfinite(cond) or cond > 1e12:
        counters["inverse_condition_fallback_count"] = int(counters.get("inverse_condition_fallback_count", 0)) + 1
        return np.linalg.pinv(a)
    try:
        return np.linalg.inv(a)
    except np.linalg.LinAlgError:
        counters["inverse_fallback_count"] = int(counters.get("inverse_fallback_count", 0)) + 1
        return np.linalg.pinv(a)


def ffill_2d_and_fill0(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("ffill_2d_and_fill0 expects a 2D array.")
    if arr.size == 0:
        return np.asarray(arr, dtype=np.float64)
    valid = np.isfinite(arr)
    row_ids = np.arange(arr.shape[0], dtype=np.int64)[:, None]
    idx = np.where(valid, row_ids, 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    filled = arr[idx, np.arange(arr.shape[1])]
    filled = np.where(np.isfinite(filled), filled, 0.0)
    return np.asarray(filled, dtype=np.float64)


def safe_corr_from_cov(cov: np.ndarray, var_floor: float) -> np.ndarray:
    var = np.maximum(np.diag(cov), float(var_floor))
    std = np.sqrt(var)
    denom = np.outer(std, std)
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0.0)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    return 0.5 * (corr + corr.T)


def project_to_capped_simplex(v: np.ndarray, caps: np.ndarray | float) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    if isinstance(caps, Real):
        c = float(caps)
        c = max(c, 1.0 / max(1, n))
        cap_vec = np.full(n, c, dtype=np.float64)
    else:
        cap_vec = np.asarray(caps, dtype=np.float64).reshape(-1)
        if cap_vec.size != n:
            raise ValueError("caps length mismatch in project_to_capped_simplex.")
        cap_vec = np.maximum(cap_vec, 0.0)
        if cap_vec.sum() < 1.0:
            raise ValueError("Infeasible caps: sum(caps) < 1.")

    lo = float(np.min(v - cap_vec))
    hi = float(np.max(v))
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        w = np.clip(v - mid, 0.0, cap_vec)
        s = float(w.sum())
        if abs(s - 1.0) < 1e-10:
            return w
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - 0.5 * (lo + hi), 0.0, cap_vec)
    s = float(w.sum())
    return w / s if s > 1e-12 else np.ones(n, dtype=np.float64) / n


def estimate_sigma_daily(r: np.ndarray, mode: str) -> np.ndarray:
    x = np.asarray(r, dtype=np.float64)
    if mode == "none":
        return np.cov(x, rowvar=False)
    try:
        from sklearn.covariance import LedoitWolf, OAS
    except Exception as exc:
        raise ImportError("Install scikit-learn for shrinkage modes.") from exc
    est = OAS(store_precision=False, assume_centered=False) if mode == "oas" else LedoitWolf(store_precision=False, assume_centered=False)
    est.fit(x)
    return np.asarray(est.covariance_, dtype=np.float64)


def parse_sector_caps(raw: str) -> List[float]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip() != ""]
    if not parts:
        raise ValueError("--sector-diagnostic-caps must contain at least one numeric cap.")
    caps: List[float] = []
    for p in parts:
        v = float(p)
        if not np.isfinite(v) or v <= 0.0:
            raise ValueError(f"Invalid sector cap '{p}'. Caps must be positive finite values.")
        caps.append(v)
    return caps


def _normalize_int(v: object) -> Optional[int]:
    try:
        if v is None:
            return None
        return int(v)
    except Exception:
        return None


def normalize_sector_value(x: object) -> str:
    s = str(x).strip()
    return s if s else "UNKNOWN"


def dedupe_by_symbol_keep_last(df: pd.DataFrame) -> pd.DataFrame:
    if "symbol" not in df.columns:
        return df
    return df.drop_duplicates(["symbol"], keep="last")


def load_sector_map_lookup(project_root: Path, universe: str, sector_map_arg: Optional[str]) -> Tuple[Dict[str, str], Optional[Path]]:
    if sector_map_arg:
        path = resolve_maybe_relative(project_root, sector_map_arg)
        if not path.exists():
            print(f"[warn] --sector-map-path not found: {path}. Sector diagnostics disabled.")
            return {}, None
    else:
        default_path = project_root / "curated" / universe / "sector_map.parquet"
        if not default_path.exists():
            return {}, None
        path = default_path
    try:
        sm = pd.read_parquet(path).copy()
    except Exception as exc:
        print(f"[warn] failed reading sector map at {path}: {exc}. Sector diagnostics disabled.")
        return {}, None
    if "symbol" not in sm.columns or "sector" not in sm.columns:
        print(f"[warn] sector map missing required columns symbol/sector at {path}. Sector diagnostics disabled.")
        return {}, None
    sm["symbol"] = sm["symbol"].astype(str).str.upper().str.strip()
    sm["sector"] = sm["sector"].map(normalize_sector_value)
    sm = sm[sm["symbol"] != ""].drop_duplicates(["symbol"], keep="last")
    lookup = dict(zip(sm["symbol"], sm["sector"]))
    return lookup, path.resolve()


def build_factor_sigma_for_date(
    dts: pd.Timestamp,
    symbols_risky: List[str],
    ex_day: pd.DataFrame,
    asset_returns_window_np: np.ndarray,
    asset_returns_dates: pd.Index,
    sigma_asset: np.ndarray,
    factor_daily_idx: Optional[pd.DataFrame],
    factor_cols: List[str],
    sigma_mode: str,
    horizon: int,
    ridge: float,
    specvar_floor: float,
) -> Tuple[Optional[np.ndarray], Optional[str], bool]:
    context = f"date={str(dts)[:10]}"
    if factor_daily_idx is None:
        return None, "missing_factor_daily", False
    missing_factor_cols = [c for c in factor_cols if c not in factor_daily_idx.columns]
    if missing_factor_cols:
        return None, f"missing_factor_columns:{','.join(missing_factor_cols)}", False
    b = ex_day.to_numpy(dtype=np.float64)
    if b.shape[0] != len(symbols_risky) or b.shape[1] != len(factor_cols):
        return None, "factor_exposure_shape_mismatch", False
    if not np.all(np.isfinite(b)):
        return None, "nonfinite_factor_exposures", False
    fw = factor_daily_idx[factor_cols].reindex(asset_returns_dates)
    fw_np = fw.to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(fw_np).all(axis=1)
    fw_np = fw_np[valid_mask]
    min_rows = max(60, int(asset_returns_window_np.shape[0]) // 3)
    if fw_np.shape[0] < min_rows:
        return None, "factor_window_too_short", False
    try:
        sigma_f = float(horizon) * estimate_sigma_daily(fw_np, sigma_mode)
        sigma_f, _ = ensure_psd_finite(
            sigma_f,
            name="Sigma_f",
            base_ridge=float(ridge),
            max_tries=6,
            context=context,
        )
    except Exception:
        return None, "factor_cov_estimation_failed", False
    explained_diag = np.einsum("ij,jk,ik->i", b, sigma_f, b)
    asset_diag = np.diag(np.asarray(sigma_asset, dtype=np.float64))
    if explained_diag.shape[0] != asset_diag.shape[0] or not np.all(np.isfinite(explained_diag)):
        return None, "nonfinite_explained_variance", False
    spec = np.maximum(asset_diag - explained_diag, float(specvar_floor))
    if not np.all(np.isfinite(spec)):
        return None, "nonfinite_specific_variance", False
    sigma_factor = b @ sigma_f @ b.T + np.diag(spec)
    try:
        sigma_factor, sigma_factor_repaired = ensure_psd_finite(
            sigma_factor,
            name="Sigma_factor",
            base_ridge=float(ridge),
            max_tries=6,
            context=context,
        )
    except Exception:
        return None, "sigma_factor_psd_repair_failed", False
    return sigma_factor, None, bool(sigma_factor_repaired)


def summarize_series(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    mean_21d = float(np.mean(x))
    std_21d = float(np.std(x, ddof=1)) if x.size > 1 else float("nan")
    ann_mean = 12.0 * mean_21d
    ann_std = math.sqrt(12.0) * std_21d
    return {
        "mean_21d": mean_21d,
        "std_21d": std_21d,
        "ann_mean_log": float(ann_mean),
        "ann_std_log": float(ann_std),
        "ann_sharpe": float(ann_mean / (ann_std + 1e-12)),
        "cum_return_simple": float(np.exp(np.sum(x)) - 1.0),
    }


def compute_win_rate(flags: np.ndarray) -> float:
    x = np.asarray(flags, dtype=np.float64)
    if x.size == 0:
        return float("nan")
    valid = np.isfinite(x)
    if not np.any(valid):
        return float("nan")
    return float(np.mean(x[valid]))


def parse_risk_metric_levels(raw: str) -> List[float]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError("--risk-metrics-levels must contain at least one confidence level in (0,1).")
    vals: List[float] = []
    for p in parts:
        v = float(p)
        if not np.isfinite(v) or not (0.0 < v < 1.0):
            raise ValueError(f"Invalid confidence level '{p}'. Expected a float in (0,1).")
        vals.append(v)
    return sorted(set(vals))


def risk_level_tag(confidence: float) -> str:
    pct = float(confidence) * 100.0
    rounded = round(pct)
    if abs(pct - rounded) < 1e-9:
        return str(int(rounded))
    return f"{pct:.4f}".rstrip("0").rstrip(".").replace(".", "p")


def quantile_linear(x: np.ndarray, alpha: float) -> Tuple[float, str]:
    quantile_fn: Any = np.quantile
    try:
        q = float(quantile_fn(x, float(alpha), method="linear"))
        return q, "linear"
    except TypeError:
        q = float(quantile_fn(x, float(alpha), interpolation="linear"))
        return q, "linear_legacy_interpolation"


def merge_quantile_method(current: str, candidate: str) -> str:
    if str(candidate) == "linear_legacy_interpolation":
        return "linear_legacy_interpolation"
    if str(current):
        return str(current)
    return "linear"


def compute_historical_var_es(
    returns: np.ndarray,
    levels: List[float],
    min_samples: int,
) -> Tuple[Dict[str, object], str, Optional[str]]:
    x_all = np.asarray(returns, dtype=np.float64).reshape(-1)
    finite_mask = np.isfinite(x_all)
    x = x_all[finite_mask]
    n = int(x.shape[0])
    n_dropped = int(x_all.shape[0] - n)
    out: Dict[str, object] = {
        "n": n,
        "n_dropped": n_dropped,
    }
    for c in levels:
        tag = risk_level_tag(float(c))
        out[f"q_{tag}"] = None
        out[f"var_{tag}"] = None
        out[f"es_{tag}"] = None

    min_n = max(1, int(min_samples))
    if n < min_n:
        return out, "linear", f"insufficient samples (n={n} < min_samples={min_n})"

    quantile_method_used = "linear"
    for c in levels:
        tag = risk_level_tag(float(c))
        alpha = 1.0 - float(c)
        q, method_used = quantile_linear(x, alpha)
        quantile_method_used = method_used
        tail = x[x <= q]
        es_raw = float(np.mean(tail)) if tail.size > 0 else float("nan")
        var_mag = max(0.0, -float(q)) if np.isfinite(q) else float("nan")
        es_mag = max(0.0, -float(es_raw)) if np.isfinite(es_raw) else float("nan")
        out[f"q_{tag}"] = float(q) if np.isfinite(q) else None
        out[f"var_{tag}"] = float(var_mag) if np.isfinite(var_mag) else None
        out[f"es_{tag}"] = float(es_mag) if np.isfinite(es_mag) else None

    return out, quantile_method_used, None


def forward_log_return(s: pd.Series, horizon: int) -> pd.Series:
    return s.shift(-1).rolling(window=horizon, min_periods=horizon).sum().shift(-(horizon - 1))


def build_rf_horizon_map(
    project_root: Path,
    trading_dates: pd.Series,
    horizon: int,
    source_col: str,
    daycount: int,
) -> Dict[pd.Timestamp, float]:
    rf_path = project_root / "staging" / "macro" / "daily_treasury_yield.parquet"
    if not rf_path.exists():
        raise FileNotFoundError(f"Missing risk-free source file: {rf_path}")
    rf = pd.read_parquet(rf_path).copy()
    if "date" not in rf.columns:
        if "report_date" in rf.columns:
            rf = rf.rename(columns={"report_date": "date"})
        else:
            raise ValueError(f"Risk-free file missing date/report_date: {rf_path}")
    if source_col not in rf.columns:
        raise ValueError(f"Risk-free source column '{source_col}' not found in {rf_path}")

    rf["date"] = pd.to_datetime(rf["date"], errors="coerce").dt.normalize()
    rf = rf.dropna(subset=["date"]).copy()
    rf[source_col] = pd.to_numeric(rf[source_col], errors="coerce")
    # Convert percent values to decimal when needed.
    med = float(rf[source_col].dropna().median()) if rf[source_col].notna().any() else np.nan
    if np.isfinite(med) and med > 1.0:
        rf[source_col] = rf[source_col] / 100.0

    rf["rf_log_1d"] = np.log1p(np.clip(rf[source_col], -0.99, None)) / float(daycount)
    rf = rf[["date", "rf_log_1d"]].drop_duplicates(["date"], keep="last").sort_values("date")

    td = pd.Series(pd.to_datetime(trading_dates, errors="coerce").dropna().dt.normalize().unique()).sort_values()
    rf_s = rf.set_index("date")["rf_log_1d"].reindex(td).ffill().fillna(0.0)
    rf_h = rf_s.shift(-1).rolling(window=horizon, min_periods=horizon).sum().shift(-(horizon - 1))
    out = {pd.Timestamp(d).normalize(): float(v) for d, v in rf_h.items() if np.isfinite(v)}
    return out


class LSTMFactor(nn.Module):
    def __init__(self, input_size: int, output_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :]))


def mc_predict(model: nn.Module, x: np.ndarray, mc_samples: int, device: torch.device) -> np.ndarray:
    if mc_samples < 2:
        raise ValueError("--mc-samples must be >= 2 for covariance estimation.")
    model.train()
    preds_batches: List[np.ndarray] = []
    chunk_size = 256
    with torch.no_grad():
        # Ensure a writable buffer before from_numpy to avoid undefined behavior
        # when upstream arrays are read-only memmaps.
        xb_np = np.array(x, dtype=np.float32, copy=True)
        if xb_np.ndim != 3 or xb_np.shape[0] != 1:
            raise ValueError("mc_predict expects input shaped (1, time_steps, features).")
        xb_base = torch.from_numpy(xb_np).to(device)
        remaining = int(mc_samples)
        while remaining > 0:
            take = min(remaining, chunk_size)
            xb = xb_base.repeat(take, 1, 1)
            preds_batches.append(model(xb).detach().cpu().numpy())
            remaining -= take
    return np.asarray(np.concatenate(preds_batches, axis=0), dtype=np.float64)  # (S, K)


def _is_cuda_runtime_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if (
        "cuda error" in msg
        or "cudaerror" in msg
        or "device-side assert" in msg
        or "cuda out of memory" in msg
        or "out of memory" in msg
    ):
        return True
    acc_err = getattr(torch, "AcceleratorError", None)
    return isinstance(exc, acc_err) if isinstance(acc_err, type) else False


def bl_posterior(
    sigma: np.ndarray,
    pi: np.ndarray,
    q: np.ndarray,
    p_mat: np.ndarray,
    omega: np.ndarray,
    tau: float,
    ridge: float,
    counters: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    sigma = ridge_pd(sigma, ridge)
    a_inv = invert_with_fallback(ridge_pd(float(tau) * sigma, ridge), counters)
    o_inv = invert_with_fallback(ridge_pd(omega, ridge), counters)
    m = ridge_pd(a_inv + p_mat.T @ o_inv @ p_mat, ridge)
    rhs = a_inv @ pi + p_mat.T @ o_inv @ q
    mu = solve_with_fallback(m, rhs, counters)
    sigma_post = ridge_pd(sigma + invert_with_fallback(m, counters), ridge)
    return mu, sigma_post


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Factor-view monthly BL backtest.")
    ap.add_argument("--project-root", type=str, default=None)
    ap.add_argument("--universe", type=str, required=True)
    ap.add_argument("--symbols-file", type=str, required=True)
    ap.add_argument("--horizon", type=int, default=21)
    ap.add_argument("--time-steps", type=int, default=63)
    ap.add_argument(
        "--risk-model",
        type=str,
        default="asset",
        choices=RISK_MODEL_CHOICES,
        help="Risk model for Sigma construction. 'asset' keeps current default behavior; 'factor' composes B*Sigma_f*B' + D.",
    )
    ap.add_argument(
        "--factor-sigma-specvar-floor",
        type=float,
        default=1e-8,
        help="Diagonal floor for specific variance when --risk-model factor.",
    )
    ap.add_argument(
        "--sector-map-path",
        type=str,
        default=None,
        help="Optional sector map path. Defaults to curated/<universe>/sector_map.parquet when present.",
    )
    ap.add_argument(
        "--sector-diagnostic-caps",
        type=str,
        default="0.20,0.25",
        help="Comma-separated cap levels used for hypothetical breach diagnostics only.",
    )
    ap.add_argument(
        "--sector-top-k",
        type=int,
        default=5,
        help="Number of sectors to keep in top-sector diagnostics.",
    )
    ap.add_argument(
        "--ablation",
        type=str,
        default="none",
        choices=ABLATION_CHOICES,
        help="Feature ablation mode. Must match trained sequence/model artifacts.",
    )
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--mc-samples", type=int, default=200)
    ap.add_argument("--lookback", type=int, default=252)
    ap.add_argument("--sigma-shrinkage", type=str, default="oas", choices=["none", "oas", "ledoitwolf"])
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=2.5)
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--omega-scale", type=float, default=1.0)
    ap.add_argument("--omega-calibration", type=str, default="hybrid_error_var", choices=["none", "hybrid_error_var"])
    ap.add_argument("--omega-error-window", type=int, default=24)
    ap.add_argument("--omega-warmup-min", type=int, default=6)
    ap.add_argument("--omega-var-floor", type=float, default=1e-8)
    ap.add_argument("--omega-corr-shrink-gamma", type=float, default=0.10)
    long_only_group = ap.add_mutually_exclusive_group()
    long_only_group.add_argument(
        "--long-only",
        dest="long_only",
        action="store_true",
        help="Enforce long-only weights (default).",
    )
    long_only_group.add_argument(
        "--allow-short",
        dest="long_only",
        action="store_false",
        help="Allow short positions in the unconstrained BL target before projection.",
    )
    ap.set_defaults(long_only=True)
    ap.add_argument("--max-weight", type=float, default=0.10)
    ap.add_argument("--smooth-lambda", type=float, default=0.25)
    ap.add_argument("--no-trade-band", type=float, default=0.02)
    ap.add_argument("--cost-bps", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--run-tag", type=str, default=None)
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument(
        "--write-prediction-log",
        action="store_true",
        help="Write per-factor prediction_log.csv (can be large for sweeps).",
    )
    ap.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional explicit model checkpoint path. When omitted, default model directory resolution is used.",
    )
    ap.add_argument(
        "--train-metrics-path",
        type=str,
        default=None,
        help="Optional explicit train_metrics.json path used for provenance fields.",
    )
    ap.add_argument("--split-spec", type=str, required=True)
    ap.add_argument("--split-label", type=str, default=None)
    ap.add_argument("--return-mode", type=str, default="total", choices=["price", "total"])
    ap.add_argument("--risk-free-mode", type=str, default="excess", choices=["none", "excess", "cash"])
    ap.add_argument("--risk-free-source", type=str, default="bc3_month", choices=["bc3_month", "bc6_month", "bc1_year"])
    ap.add_argument("--risk-free-daycount", type=int, default=252)
    ap.add_argument("--cash-max-weight", type=float, default=0.30)
    ap.add_argument(
        "--risk-metrics-basis",
        type=str,
        default="net",
        choices=["net", "net_excess", "both"],
        help="Return basis for HS VaR/ES diagnostics.",
    )
    ap.add_argument(
        "--risk-metrics-levels",
        type=str,
        default="0.95,0.99",
        help="Comma-separated confidence levels for HS VaR/ES (values in (0,1)).",
    )
    ap.add_argument(
        "--risk-metrics-min-samples",
        type=int,
        default=24,
        help="Minimum finite samples required per portfolio stream for VaR/ES estimates.",
    )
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
        "--require-download-manifest",
        action="store_true",
        help="Backward-compatible alias for --require-fresh.",
    )
    ap.add_argument(
        "--download-manifest-max-age-days",
        type=int,
        default=30,
        help="Staleness threshold (days). Set 0 to disable staleness checks.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if int(args.sector_top_k) < 1:
        raise ValueError("--sector-top-k must be >= 1.")
    sector_caps = parse_sector_caps(args.sector_diagnostic_caps)
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()
    dep_policy = load_deprecation_policy(project_root)
    dep_status = str(dep_policy.get("etf_backtest_status", "active"))
    migration_note_path = dep_policy.get("migration_note_path")
    if str(args.universe).strip().lower() == "etf":
        if dep_status == "retired":
            msg = "ETF backtest path is retired by policy. "
            msg += f"Use {dep_policy.get('replacement_entrypoint')}."
            if migration_note_path:
                msg += f" See {migration_note_path}."
            raise RuntimeError(
                msg
            )
        if dep_status == "deprecated":
            msg = "[deprecation] ETF backtest path is deprecated. "
            msg += f"Use {dep_policy.get('replacement_entrypoint')}."
            if migration_note_path:
                msg += f" Migration note: {migration_note_path}"
            print(msg)

    symbols_manifest = load_symbols_manifest(project_root, args.symbols_file)
    allowed_symbols = symbols_set_from_manifest(symbols_manifest)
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

    split_spec_path_obj = resolve_maybe_relative(project_root, args.split_spec)
    split_spec = load_split_spec(split_spec_path_obj)
    if args.split_label and str(split_spec.get("split_label")) != str(args.split_label):
        raise ValueError(f"--split-label mismatch: spec has {split_spec.get('split_label')} vs cli {args.split_label}")
    ablation_mode = str(args.ablation)
    seq_dir = sequence_output_dir(project_root, str(args.universe), int(args.horizon), int(args.time_steps), ablation_mode)
    if args.model_path:
        model_path = resolve_maybe_relative(project_root, args.model_path)
    else:
        split_label_for_model = str(split_spec.get("split_label", args.split_label or Path(args.split_spec).stem))
        model_dir = model_output_dir(
            project_root,
            str(args.universe),
            int(args.horizon),
            int(args.time_steps),
            ablation_mode,
            split_label_for_model,
        )
        model_path = model_dir / "lstm_mc_dropout.pt"
        if not model_path.exists():
            legacy_model_dir = model_output_dir_legacy(
                project_root,
                str(args.universe),
                int(args.horizon),
                int(args.time_steps),
                ablation_mode,
            )
            legacy_model_path = legacy_model_dir / "lstm_mc_dropout.pt"
            if legacy_model_path.exists():
                print(f"[warn] using legacy model path layout: {legacy_model_path}")
                model_path = legacy_model_path
    model_artifacts_dir = model_path.parent
    if args.train_metrics_path:
        train_metrics_path = resolve_maybe_relative(project_root, args.train_metrics_path)
    else:
        train_metrics_path = model_path.parent / "train_metrics.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    panel_path = project_root / "curated" / args.universe / "panel_with_macro.parquet"
    expo_path = project_root / "curated" / args.universe / "factor_exposures.parquet"
    factor_daily_path = project_root / "curated" / args.universe / "factor_daily.parquet"

    split_meta = {}
    split_meta_path = seq_dir / "split_meta.json"
    if split_meta_path.exists():
        try:
            split_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))
        except Exception:
            split_meta = {}
    split_meta_ablation = str(split_meta.get("ablation_mode", "none"))
    if split_meta_ablation != ablation_mode:
        raise ValueError(
            f"Ablation mode mismatch: sequence split_meta has '{split_meta_ablation}' but backtest requested '{ablation_mode}'."
        )
    ablation_seed = split_meta.get("ablation_seed")

    x = np.load(seq_dir / f"X_{args.split}.npy", mmap_mode="r")
    y = np.load(seq_dir / f"y_{args.split}.npy", mmap_mode="r")
    d = np.load(seq_dir / f"date_{args.split}.npy", mmap_mode="r").astype("int64", copy=False)
    m = np.load(seq_dir / f"maturity_{args.split}.npy", mmap_mode="r").astype("int64", copy=False)
    factor_map = json.loads((seq_dir / "factor_map.json").read_text(encoding="utf-8"))
    factor_names = list(split_meta.get("factor_cols") or factor_map.get("factors") or [])
    macro_cols = list(split_meta.get("macro_cols") or factor_map.get("macro_cols") or [])
    feature_cols = list(split_meta.get("feature_cols") or factor_map.get("feature_cols") or factor_names)
    k = len(factor_names)
    if k <= 0:
        raise ValueError("No factor columns resolved from split metadata/factor map.")

    ckpt = torch.load(model_path, map_location="cpu")
    cfg = ckpt["config"]
    model = LSTMFactor(cfg["input_size"], cfg["output_size"], cfg["hidden_size"], cfg["num_layers"], cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    inference_device = device

    panel = pd.read_parquet(panel_path)
    panel["symbol"] = panel["symbol"].astype(str).str.upper()
    panel = panel[panel["symbol"].isin(allowed_symbols)].copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce").dt.normalize()
    panel = panel.sort_values(["symbol", "date"]).copy()

    if "log_return_price_1d" not in panel.columns:
        panel["log_return_price_1d"] = np.log(panel["close"] / panel.groupby("symbol")["close"].shift(1))
    if "log_return_total_1d" not in panel.columns:
        panel["log_return_total_1d"] = panel["log_return_price_1d"]

    ret_daily_col = "log_return_total_1d" if args.return_mode == "total" else "log_return_price_1d"
    panel["fwd_logret_price"] = panel.groupby("symbol")["log_return_price_1d"].transform(
        lambda s: forward_log_return(s, int(args.horizon))
    )
    panel["fwd_logret_total"] = panel.groupby("symbol")["log_return_total_1d"].transform(
        lambda s: forward_log_return(s, int(args.horizon))
    )
    panel["fwd_logret"] = panel["fwd_logret_total"] if args.return_mode == "total" else panel["fwd_logret_price"]

    expo = pd.read_parquet(expo_path)
    expo["symbol"] = expo["symbol"].astype(str).str.upper()
    expo["date"] = pd.to_datetime(expo["date"], errors="coerce").dt.normalize()
    beta_cols = ["beta_mkt", "beta_mom", "beta_rev", "beta_lowvol", "beta_liq"]
    factor_daily_idx: Optional[pd.DataFrame] = None
    if str(args.risk_model) == "factor":
        if factor_daily_path.exists():
            factor_daily = pd.read_parquet(factor_daily_path).copy()
            if "date" not in factor_daily.columns:
                raise ValueError(f"factor_daily missing date column: {factor_daily_path}")
            factor_daily["date"] = pd.to_datetime(factor_daily["date"], errors="coerce").dt.normalize()
            factor_daily = factor_daily.dropna(subset=["date"]).sort_values("date").drop_duplicates(["date"], keep="last")
            factor_daily_idx = factor_daily.set_index("date")
        else:
            print(f"[warn] --risk-model factor requested but factor_daily not found at {factor_daily_path}; using asset Sigma fallback.")

    sector_lookup, sector_map_path_obj = load_sector_map_lookup(
        project_root=project_root,
        universe=str(args.universe),
        sector_map_arg=args.sector_map_path,
    )

    windows = {k0: parse_iso_date(v0) for k0, v0 in split_spec["windows"].items()}
    if args.split == "train":
        eval_start = windows["train_start"]
        eval_end = windows["train_end"]
    elif args.split == "val":
        eval_start = windows["val_start"]
        eval_end = windows["val_end"]
    else:
        eval_start = windows["test_start"]
        eval_end = windows["test_end"]

    month_dates = pd.Series(pd.to_datetime(pd.Series(d.astype("int64"), dtype="datetime64[ns]")).dt.normalize().unique()).sort_values()
    if eval_start is not None and eval_end is not None:
        month_dates = month_dates[(month_dates >= pd.Timestamp(eval_start)) & (month_dates <= pd.Timestamp(eval_end))]
    month_dates_ns = [int(np.datetime64(ts, "ns").astype("int64")) for ts in month_dates]

    # Precompute reusable lookup structures once to avoid expensive per-date scans.
    seq_idx_by_dns: Dict[int, int] = {}
    for seq_i, seq_dns in enumerate(d.tolist()):
        seq_key = int(seq_dns)
        if seq_key not in seq_idx_by_dns:
            seq_idx_by_dns[seq_key] = int(seq_i)

    panel_active = panel[panel["active_universe"] == 1].copy()
    day_by_date: Dict[pd.Timestamp, pd.DataFrame] = {
        pd.Timestamp(day_key).normalize(): dedupe_by_symbol_keep_last(grp)
        for day_key, grp in panel_active.groupby("date", sort=False)
    }

    ret_wide = panel.pivot_table(index="date", columns="symbol", values=ret_daily_col).sort_index()
    ret_index = ret_wide.index
    ret_matrix = ret_wide.to_numpy(dtype=np.float64, copy=False)
    ret_col_idx: Dict[str, int] = {str(s): int(i) for i, s in enumerate(ret_wide.columns.tolist())}

    expo_by_date: Dict[pd.Timestamp, pd.DataFrame] = {
        pd.Timestamp(day_key).normalize(): dedupe_by_symbol_keep_last(grp).set_index("symbol")[beta_cols]
        for day_key, grp in expo.groupby("date", sort=False)
    }

    rf_h_map: Dict[pd.Timestamp, float] = {}
    if args.risk_free_mode in {"excess", "cash"}:
        rf_h_map = build_rf_horizon_map(
            project_root=project_root,
            trading_dates=panel["date"],
            horizon=int(args.horizon),
            source_col=str(args.risk_free_source),
            daycount=int(args.risk_free_daycount),
        )

    prev_bl: Dict[str, float] = {}
    prev_m: Dict[str, float] = {}
    prev_ew: Dict[str, float] = {}
    err_hist: Dict[str, List[Tuple[int, float]]] = {fn: [] for fn in factor_names}
    omega_alpha_sum = np.zeros(k, dtype=np.float64)
    omega_alpha_count = np.zeros(k, dtype=np.int64)
    omega_matured_sum = np.zeros(k, dtype=np.float64)
    omega_matured_count = np.zeros(k, dtype=np.int64)
    omega_matured_nonzero_count = np.zeros(k, dtype=np.int64)
    omega_matured_warm_count = np.zeros(k, dtype=np.int64)
    leak_pass = leak_fail = 0
    telemetry = {
        "sigma_repair_count": 0,
        "omega_repair_count": 0,
        "sigma_post_repair_count": 0,
        "solver_fallback_count": 0,
        "inverse_fallback_count": 0,
        "inverse_condition_fallback_count": 0,
        "nan_guard_fail_count": 0,
        "risk_model_factor_dates": 0,
        "risk_model_asset_dates": 0,
        "risk_model_fallback_count": 0,
        "risk_model_fallback_reasons": {},
        "cuda_mc_retry_count": 0,
        "cuda_mc_cpu_fallback_count": 0,
        "cuda_mc_cpu_fallback_dates": [],
    }
    rows: List[Dict[str, object]] = []
    pred_rows: List[Dict[str, object]] = []
    sector_weights_rows: List[Dict[str, object]] = []
    observed_symbols: set[str] = set()

    for dns in month_dates_ns:
        i = seq_idx_by_dns.get(int(dns))
        if i is None:
            continue
        dts = pd.Timestamp(np.datetime64(int(dns), "ns")).normalize()
        day = day_by_date.get(dts)
        if day is None or day.empty:
            continue
        symbols_risky = sorted([s for s in pd.unique(day["symbol"]).tolist() if str(s) in ret_col_idx])
        if len(symbols_risky) < 5:
            continue

        fwd = day.set_index("symbol").reindex(symbols_risky)
        fwd_risky = fwd["fwd_logret"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(fwd_risky)):
            continue

        pos = int(ret_index.searchsorted(dts, side="left"))
        hist_start = max(0, pos - int(args.lookback))
        col_idx = np.asarray([ret_col_idx[str(s)] for s in symbols_risky], dtype=np.int64)
        r_np = ffill_2d_and_fill0(ret_matrix[hist_start:pos][:, col_idx])
        r_dates = ret_index[hist_start:pos]
        if r_np.shape[0] < max(60, args.lookback // 3):
            continue
        ex_day_base = expo_by_date.get(dts)
        if ex_day_base is None:
            ex_day_raw = pd.DataFrame(index=symbols_risky, columns=beta_cols, dtype=np.float64)
        else:
            ex_day_raw = ex_day_base.reindex(symbols_risky)
        ex_day = ex_day_raw.fillna(0.0)
        sigma_asset = args.horizon * estimate_sigma_daily(r_np, args.sigma_shrinkage)
        try:
            sigma_asset, sigma_asset_repaired = ensure_psd_finite(
                sigma_asset,
                name="Sigma",
                base_ridge=float(args.ridge),
                max_tries=6,
                context=f"date={str(dts)[:10]}",
            )
        except Exception:
            telemetry["nan_guard_fail_count"] += 1
            raise
        sigma_repaired = bool(sigma_asset_repaired)
        sigma_used = sigma_asset
        risk_model_used = "asset"
        if str(args.risk_model) == "factor":
            sigma_factor, fallback_reason, sigma_factor_repaired = build_factor_sigma_for_date(
                dts=dts,
                symbols_risky=symbols_risky,
                ex_day=ex_day_raw,
                asset_returns_window_np=r_np,
                asset_returns_dates=r_dates,
                sigma_asset=sigma_asset,
                factor_daily_idx=factor_daily_idx,
                factor_cols=factor_names,
                sigma_mode=str(args.sigma_shrinkage),
                horizon=int(args.horizon),
                ridge=float(args.ridge),
                specvar_floor=float(args.factor_sigma_specvar_floor),
            )
            if sigma_factor is None:
                telemetry["risk_model_fallback_count"] += 1
                reasons = telemetry.get("risk_model_fallback_reasons", {})
                if not isinstance(reasons, dict):
                    reasons = {}
                reasons[str(fallback_reason or "unknown")] = int(reasons.get(str(fallback_reason or "unknown"), 0)) + 1
                telemetry["risk_model_fallback_reasons"] = reasons
                sigma_used = sigma_asset
                risk_model_used = "asset"
                telemetry["risk_model_asset_dates"] += 1
            else:
                sigma_used = sigma_factor
                risk_model_used = "factor"
                sigma_repaired = bool(sigma_factor_repaired)
                telemetry["risk_model_factor_dates"] += 1
        else:
            telemetry["risk_model_asset_dates"] += 1
        if sigma_repaired:
            telemetry["sigma_repair_count"] += 1
        dv = (fwd["close"] * fwd["volume"]).to_numpy(dtype=np.float64)
        dv = np.where(np.isfinite(dv) & (dv > 0), dv, np.nan)
        w_m_risky = np.nan_to_num(dv, nan=float(np.nanmean(dv))) if np.isfinite(dv).sum() > 0 else np.ones(len(symbols_risky), dtype=np.float64)
        w_m_risky = w_m_risky / np.sum(w_m_risky)
        pi = args.delta * (sigma_used @ w_m_risky)

        x_i = np.asarray(x[i : i + 1], dtype=np.float32)
        try:
            p_mc = mc_predict(model, x_i, args.mc_samples, inference_device)
        except Exception as exc:
            if not (inference_device.type == "cuda" and _is_cuda_runtime_error(exc)):
                raise
            telemetry["cuda_mc_retry_count"] = int(telemetry.get("cuda_mc_retry_count", 0)) + 1
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
            try:
                p_mc = mc_predict(model, x_i, args.mc_samples, inference_device)
            except Exception as exc_retry:
                if not (inference_device.type == "cuda" and _is_cuda_runtime_error(exc_retry)):
                    raise
                telemetry["cuda_mc_cpu_fallback_count"] = int(telemetry.get("cuda_mc_cpu_fallback_count", 0)) + 1
                fallback_dates = telemetry.get("cuda_mc_cpu_fallback_dates", [])
                if isinstance(fallback_dates, list):
                    dts_str = str(dts)[:10]
                    if dts_str not in fallback_dates:
                        fallback_dates.append(dts_str)
                    telemetry["cuda_mc_cpu_fallback_dates"] = fallback_dates
                print(f"[warn] CUDA MC inference failed at date={str(dts)[:10]}; switching to CPU inference for remaining dates.")
                inference_device = torch.device("cpu")
                model = model.to(inference_device)
                p_mc = mc_predict(model, x_i, args.mc_samples, inference_device)
        q = np.mean(p_mc, axis=0)
        omega_mc = np.cov(p_mc, rowvar=False)
        if omega_mc.ndim == 0:
            omega_mc = np.asarray([[float(omega_mc)]], dtype=np.float64)
        var_mc = np.maximum(np.diag(omega_mc), args.omega_var_floor)
        a = np.zeros(k, dtype=np.float64)
        var_used = var_mc.copy()
        max_used = -1
        if args.omega_calibration == "hybrid_error_var":
            var_err = var_mc.copy()
            for j, fn in enumerate(factor_names):
                matured = [e for (mn, e) in err_hist[fn] if mn <= dns and np.isfinite(e)]
                matured_count_j = int(len(matured))
                a[j] = min(1.0, matured_count_j / max(1, args.omega_warmup_min))
                if len(matured) >= 2:
                    var_err[j] = float(np.var(np.asarray(matured[-args.omega_error_window :], dtype=np.float64), ddof=1))
                used = [mn for (mn, e) in err_hist[fn] if mn <= dns and np.isfinite(e)]
                if used:
                    max_used = max(max_used, max(used))
                omega_alpha_sum[j] += float(a[j])
                omega_alpha_count[j] += 1
                omega_matured_sum[j] += float(matured_count_j)
                omega_matured_count[j] += 1
                if matured_count_j > 0:
                    omega_matured_nonzero_count[j] += 1
                if matured_count_j >= int(args.omega_warmup_min):
                    omega_matured_warm_count[j] += 1
            if max_used > dns:
                leak_fail += 1
                raise AssertionError("Omega leakage assertion failed.")
            leak_pass += 1
            var_used = np.maximum((1.0 - a) * var_mc + a * var_err, args.omega_var_floor)
            corr = safe_corr_from_cov(omega_mc, args.omega_var_floor)
            corr = (1.0 - args.omega_corr_shrink_gamma) * corr + args.omega_corr_shrink_gamma * np.eye(k)
            dmat = np.diag(np.sqrt(var_used))
            omega = args.omega_scale * ridge_pd(dmat @ corr @ dmat, args.ridge)
        else:
            omega = ridge_pd(args.omega_scale * omega_mc, args.ridge)
        try:
            omega, omega_repaired = ensure_psd_finite(
                omega,
                name="Omega",
                base_ridge=float(args.ridge),
                max_tries=6,
                context=f"date={str(dts)[:10]}",
            )
        except Exception:
            telemetry["nan_guard_fail_count"] += 1
            raise

        p_mat = ex_day.to_numpy(dtype=np.float64).T
        if omega_repaired:
            telemetry["omega_repair_count"] += 1
        mu, sigma_post = bl_posterior(sigma_used, pi, q, p_mat, omega, args.tau, args.ridge, telemetry)
        try:
            sigma_post, sigma_post_repaired = ensure_psd_finite(
                sigma_post,
                name="Sigma_post",
                base_ridge=float(args.ridge),
                max_tries=6,
                context=f"date={str(dts)[:10]}",
            )
        except Exception:
            telemetry["nan_guard_fail_count"] += 1
            raise
        if sigma_post_repaired:
            telemetry["sigma_post_repair_count"] += 1

        rf_h = 0.0
        if args.risk_free_mode in {"excess", "cash"}:
            rf_h = float(rf_h_map.get(dts, np.nan))
            if not np.isfinite(rf_h):
                continue

        if args.risk_free_mode == "excess":
            mu_opt_risky = mu - rf_h
        else:
            mu_opt_risky = mu.copy()

        symbols_port = list(symbols_risky)
        fwd_port = fwd_risky.copy()
        sigma_opt = sigma_post.copy()
        mu_opt = mu_opt_risky.copy()
        caps_vec = np.full(len(symbols_risky), float(args.max_weight), dtype=np.float64)

        if args.risk_free_mode == "cash":
            symbols_port.append("__CASH__")
            fwd_port = np.concatenate([fwd_port, np.array([rf_h], dtype=np.float64)])
            sigma_opt = np.pad(sigma_opt, ((0, 1), (0, 1)), mode="constant")
            sigma_opt[-1, -1] = max(args.ridge, 1e-8)
            mu_opt = np.concatenate([mu_opt, np.array([rf_h], dtype=np.float64)])
            caps_vec = np.concatenate([caps_vec, np.array([float(args.cash_max_weight)], dtype=np.float64)])

        w_raw = solve_with_fallback(ridge_pd(sigma_opt, args.ridge), mu_opt, telemetry)
        if args.long_only:
            w_tgt = project_to_capped_simplex(w_raw, caps_vec)
        else:
            s = float(np.sum(w_raw))
            w_tgt = w_raw / s if abs(s) > 1e-12 else np.ones_like(w_raw) / len(w_raw)

        w_prev = np.asarray([prev_bl.get(s0, 0.0) for s0 in symbols_port], dtype=np.float64) if prev_bl else w_tgt.copy()
        w_bl = (1.0 - args.smooth_lambda) * w_prev + args.smooth_lambda * w_tgt if prev_bl else w_tgt
        if args.long_only:
            w_bl = project_to_capped_simplex(w_bl, caps_vec)
        to_bl = 0.5 * float(np.sum(np.abs(w_bl - w_prev)))
        if prev_bl and to_bl < args.no_trade_band:
            w_bl = w_prev.copy()
            to_bl = 0.0

        w_ew = np.ones(len(symbols_risky), dtype=np.float64) / len(symbols_risky)
        w_m = w_m_risky.copy()
        if args.risk_free_mode == "cash":
            w_ew = np.concatenate([w_ew, np.array([0.0], dtype=np.float64)])
            w_m = np.concatenate([w_m, np.array([0.0], dtype=np.float64)])

        w_prev_m = np.asarray([prev_m.get(s0, 0.0) for s0 in symbols_port], dtype=np.float64) if prev_m else w_m.copy()
        w_prev_ew = np.asarray([prev_ew.get(s0, 0.0) for s0 in symbols_port], dtype=np.float64) if prev_ew else w_ew.copy()
        to_m = 0.5 * float(np.sum(np.abs(w_m - w_prev_m)))
        to_ew = 0.5 * float(np.sum(np.abs(w_ew - w_prev_ew)))

        def net(gross: float, to: float) -> Tuple[float, float]:
            c = min(max(to * args.cost_bps / 10000.0, 0.0), 0.999)
            return float(gross + math.log(1.0 - c)), float(c)

        g_bl, g_ew, g_m = float(np.dot(w_bl, fwd_port)), float(np.dot(w_ew, fwd_port)), float(np.dot(w_m, fwd_port))
        n_bl, c_bl = net(g_bl, to_bl)
        n_ew, c_ew = net(g_ew, to_ew)
        n_m, c_m = net(g_m, to_m)

        rf_excess = rf_h if args.risk_free_mode in {"excess", "cash"} else 0.0
        n_bl_ex = float(n_bl - rf_excess)
        n_ew_ex = float(n_ew - rf_excess)
        n_m_ex = float(n_m - rf_excess)
        if not np.all(np.isfinite([g_bl, g_ew, g_m, n_bl, n_ew, n_m, n_bl_ex, n_ew_ex, n_m_ex])):
            telemetry["nan_guard_fail_count"] += 1
            continue

        observed_symbols.update(symbols_risky)
        if sector_lookup:
            portfolio_weights = {
                "bl": w_bl[: len(symbols_risky)],
                "ew": w_ew[: len(symbols_risky)],
                "mkt": w_m[: len(symbols_risky)],
            }
            for pf_name, pf_weights in portfolio_weights.items():
                by_sector: Dict[str, float] = {}
                for sym, wt in zip(symbols_risky, np.asarray(pf_weights, dtype=np.float64)):
                    sec = normalize_sector_value(sector_lookup.get(str(sym).upper(), "UNKNOWN"))
                    by_sector[sec] = float(by_sector.get(sec, 0.0) + float(wt))
                for sec, wt in sorted(by_sector.items(), key=lambda kv: kv[0]):
                    sector_weights_rows.append(
                        {
                            "date": str(dts)[:10],
                            "portfolio": pf_name,
                            "sector": str(sec),
                            "weight": float(wt),
                        }
                    )

        rows.append(
            {
                "date": str(dts)[:10],
                "n_assets": len(symbols_port),
                "n_assets_risky": len(symbols_risky),
                "risk_model_used": risk_model_used,
                "sigma_shrinkage": args.sigma_shrinkage,
                "omega_mode": args.omega_calibration,
                "return_mode": args.return_mode,
                "risk_free_mode": args.risk_free_mode,
                "risk_free_source": args.risk_free_source,
                "risk_free_daycount": int(args.risk_free_daycount),
                "rf_h": float(rf_excess),
                "max_weight": args.max_weight,
                "cash_max_weight": args.cash_max_weight,
                "no_trade_band": args.no_trade_band,
                "smooth_lambda": args.smooth_lambda,
                "bl_gross_logret": g_bl,
                "bl_net_logret": n_bl,
                "bl_net_excess_logret": n_bl_ex,
                "bl_turnover": to_bl,
                "bl_cost_rate": c_bl,
                "bl_sum_w": float(np.sum(w_bl)),
                "bl_min_w": float(np.min(w_bl)),
                "bl_max_w": float(np.max(w_bl)),
                "ew_gross_logret": g_ew,
                "ew_net_logret": n_ew,
                "ew_net_excess_logret": n_ew_ex,
                "ew_turnover": to_ew,
                "ew_cost_rate": c_ew,
                "mkt_gross_logret": g_m,
                "mkt_net_logret": n_m,
                "mkt_net_excess_logret": n_m_ex,
                "mkt_turnover": to_m,
                "mkt_cost_rate": c_m,
            }
        )

        for j, fn in enumerate(factor_names):
            e = float(y[i, j] - q[j])
            pred_rows.append(
                {
                    "signal_date": str(dts)[:10],
                    "maturity_date": str(np.datetime64(int(m[i]), "ns"))[:10],
                    "factor": fn,
                    "pred_mean": float(q[j]),
                    "realized_fwd_logret": float(y[i, j]),
                    "error": e,
                    "var_i_mc": float(var_mc[j]),
                    "a_i": float(a[j]),
                    "var_used_i": float(var_used[j]),
                }
            )
            err_hist[fn].append((int(m[i]), e))
        prev_bl = {s0: float(w) for s0, w in zip(symbols_port, w_bl)}
        prev_m = {s0: float(w) for s0, w in zip(symbols_port, w_m)}
        prev_ew = {s0: float(w) for s0, w in zip(symbols_port, w_ew)}

    if not rows:
        raise RuntimeError("No rebalance rows produced.")
    res = pd.DataFrame(rows)
    for p in ["bl", "ew", "mkt"]:
        res[f"{p}_cum_log_gross"] = res[f"{p}_gross_logret"].cumsum()
        res[f"{p}_cum_simple_gross"] = np.exp(res[f"{p}_cum_log_gross"]) - 1.0
        res[f"{p}_cum_log_net"] = res[f"{p}_net_logret"].cumsum()
        res[f"{p}_cum_simple_net"] = np.exp(res[f"{p}_cum_log_net"]) - 1.0
        res[f"{p}_cum_log_net_excess"] = res[f"{p}_net_excess_logret"].cumsum()
        res[f"{p}_cum_simple_net_excess"] = np.exp(res[f"{p}_cum_log_net_excess"]) - 1.0
    bl_net = pd.to_numeric(res["bl_net_logret"], errors="coerce")
    ew_net = pd.to_numeric(res["ew_net_logret"], errors="coerce")
    mkt_net = pd.to_numeric(res["mkt_net_logret"], errors="coerce")
    abs_valid = bl_net.notna()
    vs_mkt_valid = bl_net.notna() & mkt_net.notna()
    vs_ew_valid = bl_net.notna() & ew_net.notna()
    res["bl_win_abs"] = np.where(abs_valid, (bl_net > 0.0).astype(float), np.nan)
    res["bl_win_vs_mkt"] = np.where(vs_mkt_valid, (bl_net > mkt_net).astype(float), np.nan)
    res["bl_win_vs_ew"] = np.where(vs_ew_valid, (bl_net > ew_net).astype(float), np.nan)

    risk_levels = parse_risk_metric_levels(args.risk_metrics_levels)
    risk_basis = str(args.risk_metrics_basis)
    risk_min_samples = int(args.risk_metrics_min_samples)
    risk_notes: List[str] = []
    risk_by_portfolio: Dict[str, object] = {}
    risk_by_portfolio_basis: Dict[str, object] = {}
    risk_quantile_method = "linear"

    portfolios = ["bl", "ew", "mkt"]
    for p in portfolios:
        series_map: Dict[str, np.ndarray] = {
            "net": pd.to_numeric(res[f"{p}_net_logret"], errors="coerce").to_numpy(dtype=np.float64),
            "net_excess": pd.to_numeric(res[f"{p}_net_excess_logret"], errors="coerce").to_numpy(dtype=np.float64),
        }
        if risk_basis == "both":
            p_basis_obj: Dict[str, object] = {}
            for basis_name, basis_series in series_map.items():
                diag_obj, method_used, warn = compute_historical_var_es(
                    returns=basis_series,
                    levels=risk_levels,
                    min_samples=risk_min_samples,
                )
                p_basis_obj[basis_name] = diag_obj
                risk_quantile_method = merge_quantile_method(risk_quantile_method, method_used)
                if warn:
                    risk_notes.append(f"{p}:{basis_name}: {warn}")
            net_obj = p_basis_obj.get("net", {})
            risk_by_portfolio[p] = net_obj if isinstance(net_obj, dict) else {}
            risk_by_portfolio_basis[p] = p_basis_obj
        else:
            selected = series_map[risk_basis]
            diag_obj, method_used, warn = compute_historical_var_es(
                returns=selected,
                levels=risk_levels,
                min_samples=risk_min_samples,
            )
            risk_by_portfolio[p] = diag_obj
            risk_quantile_method = merge_quantile_method(risk_quantile_method, method_used)
            if warn:
                risk_notes.append(f"{p}: {warn}")

    risk_diagnostics = {
        "method": "historical",
        "frequency": "rebalance_period",
        "return_type": "log",
        "basis": risk_basis,
        "levels": [float(c) for c in risk_levels],
        "min_samples": int(risk_min_samples),
        "quantile_method": str(risk_quantile_method),
        "notes": risk_notes,
        "by_portfolio": risk_by_portfolio,
    }
    if risk_basis == "both":
        risk_diagnostics["by_portfolio_basis"] = risk_by_portfolio_basis

    run_tag = args.run_tag or default_run_tag_from_spec(split_spec, seed=args.seed)
    out_root = resolve_results_root(project_root, args.results_dir)
    run_dir = out_root / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    train_metrics = {}
    if train_metrics_path.exists():
        try:
            train_metrics = json.loads(train_metrics_path.read_text(encoding="utf-8"))
        except Exception:
            train_metrics = {}
    attribution_csv_path = model_artifacts_dir / "attribution_perm_importance.csv"
    attribution_path_rel = (
        path_to_project_rel(project_root, attribution_csv_path)
        if attribution_csv_path.exists()
        else None
    )
    tm_group_summary = train_metrics.get("attribution_group_summary")
    if not isinstance(tm_group_summary, dict):
        tm_group_summary = train_metrics.get("run_meta", {}).get("attribution_group_summary", {})

    ablation_seed_resolved = split_meta.get("ablation_seed")
    if ablation_seed_resolved is None:
        ablation_seed_resolved = train_metrics.get("ablation_seed")
    if ablation_seed_resolved is None:
        ablation_seed_resolved = train_metrics.get("run_meta", {}).get("ablation_seed")
    try:
        ablation_seed_resolved = int(ablation_seed_resolved) if ablation_seed_resolved is not None else None
    except Exception:
        ablation_seed_resolved = None

    sector_diag: Dict[str, object] = {
        "enabled": bool(sector_lookup),
        "sector_map_path": (
            path_to_project_rel_or_fail(project_root, sector_map_path_obj, "sector_map_path")
            if sector_map_path_obj is not None and sector_map_path_obj.exists()
            else None
        ),
        "hypothetical_caps": [float(c) for c in sector_caps],
    }
    if sector_lookup and sector_weights_rows:
        sector_weights_df = pd.DataFrame(sector_weights_rows)
        sector_weights_csv = run_dir / "sector_weights_by_rebalance.csv"
        sector_weights_df.to_csv(sector_weights_csv, index=False)
        sector_diag["sector_weights_by_rebalance_path"] = path_to_project_rel_or_fail(
            project_root, sector_weights_csv, "sector_weights_by_rebalance_path"
        )

        bl_sector = sector_weights_df[sector_weights_df["portfolio"] == "bl"].copy()
        if not bl_sector.empty:
            unknown_w = bl_sector.loc[bl_sector["sector"] == "UNKNOWN", "weight"].astype(float)
            max_sector_weight = float(bl_sector["weight"].max())
            sector_top = (
                bl_sector.groupby("sector", as_index=False)
                .agg(mean_weight=("weight", "mean"), max_weight=("weight", "max"))
                .sort_values(["max_weight", "sector"], ascending=[False, True], kind="mergesort")
                .head(int(args.sector_top_k))
            )
            top_sectors = [
                {
                    "sector": str(r["sector"]),
                    "max_weight": float(r["max_weight"]),
                    "mean_weight": float(r["mean_weight"]),
                }
                for _, r in sector_top.iterrows()
            ]
            cap_breaches: Dict[str, object] = {}
            for cap in sector_caps:
                b = bl_sector[bl_sector["weight"] > float(cap)].copy()
                key = f"{float(cap):.2f}"
                if b.empty:
                    cap_breaches[key] = {
                        "breach_count": 0,
                        "n_rebalance_dates_breached": 0,
                        "max_breach_amount": 0.0,
                        "sectors_breaching": [],
                    }
                else:
                    cap_breaches[key] = {
                        "breach_count": int(b.shape[0]),
                        "n_rebalance_dates_breached": int(b["date"].nunique()),
                        "max_breach_amount": float((b["weight"] - float(cap)).max()),
                        "sectors_breaching": sorted(set(b["sector"].astype(str).tolist())),
                    }
            mapped = {s: normalize_sector_value(sector_lookup.get(s, "UNKNOWN")) for s in sorted(observed_symbols)}
            unknown_count = int(sum(1 for _, sec in mapped.items() if sec == "UNKNOWN"))
            total_mapped = int(len(mapped))
            sector_diag.update(
                {
                    "unknown_sector_count": unknown_count,
                    "pct_unknown_symbols": float(unknown_count / total_mapped) if total_mapped > 0 else 0.0,
                    "unknown_sector_weight_max": float(unknown_w.max()) if not unknown_w.empty else 0.0,
                    "unknown_sector_weight_mean": float(unknown_w.mean()) if not unknown_w.empty else 0.0,
                    "max_sector_weight": max_sector_weight,
                    "top_sectors_by_weight": top_sectors,
                    "hypothetical_cap_breaches": cap_breaches,
                }
            )
    elif not sector_lookup:
        sector_diag["note"] = "Sector map unavailable; diagnostics skipped."

    omega_coverage_by_factor: Dict[str, Dict[str, object]] = {}
    if args.omega_calibration == "hybrid_error_var":
        for j, fn in enumerate(factor_names):
            n_obs = int(omega_alpha_count[j])
            if n_obs <= 0:
                omega_coverage_by_factor[str(fn)] = {
                    "n_rebalances_observed": 0,
                    "mean_alpha": None,
                    "mean_matured_error_count": None,
                    "pct_rebalances_with_error_history": None,
                    "pct_rebalances_warm": None,
                }
            else:
                omega_coverage_by_factor[str(fn)] = {
                    "n_rebalances_observed": n_obs,
                    "mean_alpha": float(omega_alpha_sum[j] / n_obs),
                    "mean_matured_error_count": float(omega_matured_sum[j] / n_obs),
                    "pct_rebalances_with_error_history": float(omega_matured_nonzero_count[j] / n_obs),
                    "pct_rebalances_warm": float(omega_matured_warm_count[j] / n_obs),
                }

    summary = {
        "config": {
            "path_style": "project_relative_v1",
            "phase_label": data_meta.get("phase_label"),
            "phase_epoch": data_meta.get("phase_epoch"),
            "universe": args.universe,
            "deprecation_policy_status": dep_status,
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
            "download_manifest_download_time_utc": download_meta.get("download_time_utc"),
            "download_manifest_resolved_revision": download_meta.get("resolved_revision"),
            "download_manifest_source_id": download_meta.get("source_id"),
            "download_manifest_file_count": _normalize_int(download_meta.get("file_count")) or 0,
            "horizon": args.horizon,
            "time_steps": args.time_steps,
            "split": args.split,
            "lookback": args.lookback,
            "risk_model_requested": str(args.risk_model),
            "risk_model_default": "asset",
            "factor_sigma_specvar_floor": float(args.factor_sigma_specvar_floor),
            "sigma_shrinkage": args.sigma_shrinkage,
            "tau": args.tau,
            "delta": args.delta,
            "omega_scale": args.omega_scale,
            "omega_calibration": args.omega_calibration,
            "omega_error_window": args.omega_error_window,
            "omega_corr_shrink_gamma": args.omega_corr_shrink_gamma,
            "long_only": bool(args.long_only),
            "max_weight": args.max_weight,
            "return_mode": args.return_mode,
            "uses_split_adjusted_returns": bool(args.return_mode == "total"),
            "uses_dividend_adjusted_returns": bool(args.return_mode == "total"),
            "risk_free_mode": args.risk_free_mode,
            "risk_free_source": args.risk_free_source,
            "risk_free_daycount": int(args.risk_free_daycount),
            "cash_max_weight": float(args.cash_max_weight),
            "smooth_lambda": args.smooth_lambda,
            "no_trade_band": args.no_trade_band,
            "cost_bps": args.cost_bps,
            "seed": args.seed,
            "ablation_mode": ablation_mode,
            "ablation_seed": ablation_seed_resolved,
            "run_tag": run_tag,
            "split_spec_path": path_to_project_rel_or_fail(project_root, split_spec_path_obj, "split_spec_path"),
            "split_label": split_spec.get("split_label"),
            "protocol_tag": split_spec.get("protocol_tag"),
            "migration_note_path": dep_policy.get("migration_note_path"),
            "view_generator": "lstm_mc_dropout_factor",
            "view_uncertainty_mode": str(args.omega_calibration),
            "benchmark_definition": "mkt_proxy=liquidity_weighted_active_universe; ew=equal_weight_active_universe",
            "model_path": path_to_project_rel(project_root, model_path),
            "train_metrics_path": (
                path_to_project_rel(project_root, train_metrics_path)
                if train_metrics_path.exists()
                else None
            ),
            "feature_cols": feature_cols,
            "factor_cols": factor_names,
            "macro_cols": macro_cols,
            "sector_map_path": (
                path_to_project_rel_or_fail(project_root, sector_map_path_obj, "sector_map_path")
                if sector_map_path_obj is not None and sector_map_path_obj.exists()
                else None
            ),
            "sector_diagnostic_caps": [float(c) for c in sector_caps],
            "sector_top_k": int(args.sector_top_k),
            "write_prediction_log": bool(args.write_prediction_log),
        },
        "n_rebalances": int(res.shape[0]),
        "avg_turnover_bl": float(res["bl_turnover"].mean()),
        "avg_turnover_ew": float(res["ew_turnover"].mean()),
        "avg_turnover_mkt": float(res["mkt_turnover"].mean()),
        "gross": {
            "bl": summarize_series(res["bl_gross_logret"].to_numpy()),
            "ew": summarize_series(res["ew_gross_logret"].to_numpy()),
            "mkt": summarize_series(res["mkt_gross_logret"].to_numpy()),
        },
        "net": {
            "bl": summarize_series(res["bl_net_logret"].to_numpy()),
            "ew": summarize_series(res["ew_net_logret"].to_numpy()),
            "mkt": summarize_series(res["mkt_net_logret"].to_numpy()),
        },
        "net_excess": {
            "bl": summarize_series(res["bl_net_excess_logret"].to_numpy()),
            "ew": summarize_series(res["ew_net_excess_logret"].to_numpy()),
            "mkt": summarize_series(res["mkt_net_excess_logret"].to_numpy()),
        },
        "win_rates": {
            "n_periods": int(res.shape[0]),
            "n_valid_periods_bl_abs": int(np.isfinite(pd.to_numeric(res["bl_win_abs"], errors="coerce")).sum()),
            "n_valid_periods_bl_vs_mkt": int(np.isfinite(pd.to_numeric(res["bl_win_vs_mkt"], errors="coerce")).sum()),
            "n_valid_periods_bl_vs_ew": int(np.isfinite(pd.to_numeric(res["bl_win_vs_ew"], errors="coerce")).sum()),
            "bl_net_abs": compute_win_rate(res["bl_win_abs"].to_numpy()),
            "bl_net_vs_mkt": compute_win_rate(res["bl_win_vs_mkt"].to_numpy()),
            "bl_net_vs_ew": compute_win_rate(res["bl_win_vs_ew"].to_numpy()),
            "bl_net_abs_wins": int(np.nansum(pd.to_numeric(res["bl_win_abs"], errors="coerce").to_numpy(dtype=np.float64))),
            "bl_net_vs_mkt_wins": int(np.nansum(pd.to_numeric(res["bl_win_vs_mkt"], errors="coerce").to_numpy(dtype=np.float64))),
            "bl_net_vs_ew_wins": int(np.nansum(pd.to_numeric(res["bl_win_vs_ew"], errors="coerce").to_numpy(dtype=np.float64))),
        },
        "telemetry": {
            "sigma_repair_count": int(telemetry["sigma_repair_count"]),
            "omega_repair_count": int(telemetry["omega_repair_count"]),
            "sigma_post_repair_count": int(telemetry["sigma_post_repair_count"]),
            "solver_fallback_count": int(telemetry["solver_fallback_count"]),
            "inverse_fallback_count": int(telemetry["inverse_fallback_count"]),
            "inverse_condition_fallback_count": int(telemetry.get("inverse_condition_fallback_count", 0)),
            "nan_guard_fail_count": int(telemetry["nan_guard_fail_count"]),
            "risk_model_factor_dates": int(telemetry["risk_model_factor_dates"]),
            "risk_model_asset_dates": int(telemetry["risk_model_asset_dates"]),
            "risk_model_fallback_count": int(telemetry["risk_model_fallback_count"]),
            "risk_model_fallback_reasons": dict(telemetry.get("risk_model_fallback_reasons", {})),
            "cuda_mc_retry_count": int(telemetry.get("cuda_mc_retry_count", 0)),
            "cuda_mc_cpu_fallback_count": int(telemetry.get("cuda_mc_cpu_fallback_count", 0)),
            "cuda_mc_cpu_fallback_dates": (
                [str(x) for x in telemetry.get("cuda_mc_cpu_fallback_dates", [])]
                if isinstance(telemetry.get("cuda_mc_cpu_fallback_dates", []), list)
                else []
            ),
        },
        "omega_calibration_coverage": {
            "mode": str(args.omega_calibration),
            "error_window": int(args.omega_error_window),
            "warmup_min": int(args.omega_warmup_min),
            "by_factor": omega_coverage_by_factor,
        },
        "sector_diagnostics": sector_diag,
        "attribution_path": attribution_path_rel,
        "attribution_group_summary": tm_group_summary if isinstance(tm_group_summary, dict) else {},
        "risk_diagnostics": risk_diagnostics,
    }
    omega_summary = {
        "leakage_assertion": {"pass_count": int(leak_pass), "fail_count": int(leak_fail)},
        "coverage": {
            "mode": str(args.omega_calibration),
            "error_window": int(args.omega_error_window),
            "warmup_min": int(args.omega_warmup_min),
            "by_factor": omega_coverage_by_factor,
        },
    }
    res.to_csv(run_dir / "monthly.csv", index=False)
    if bool(args.write_prediction_log):
        pd.DataFrame(pred_rows).to_csv(run_dir / "prediction_log.csv", index=False)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "config_snapshot.json").write_text(json.dumps(summary["config"], indent=2), encoding="utf-8")
    (run_dir / "omega_calibration_summary.json").write_text(json.dumps(omega_summary, indent=2), encoding="utf-8")
    (run_dir / "universe_snapshot.json").write_text(
        json.dumps(
            {
                "path_style": "project_relative_v1",
                "phase_label": data_meta.get("phase_label"),
                "phase_epoch": data_meta.get("phase_epoch"),
                "candidate_symbols_count": symbols_manifest["symbols_count"],
                "candidate_symbols_file_sha1": symbols_manifest["symbols_file_sha1"],
                "candidate_symbols_file_canonical_path": symbols_manifest.get("symbols_file_canonical_path"),
                "source_id": data_meta.get("source_id"),
                "data_version": data_meta.get("data_version"),
                "dataset_revision": data_meta.get("dataset_revision"),
                "download_manifest_path": download_meta.get("download_manifest_path"),
                "download_manifest_exists": bool(download_meta.get("download_manifest_exists")),
                "download_manifest_stale": bool(download_meta.get("download_manifest_stale")),
                "download_manifest_download_time_utc": download_meta.get("download_time_utc"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved run dir: {run_dir}")


if __name__ == "__main__":
    main()
