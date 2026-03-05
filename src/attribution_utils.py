#!/usr/bin/env python3
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


@torch.no_grad()
def _mse(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    model.eval()
    xb = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    yb = torch.from_numpy(np.asarray(y, dtype=np.float32)).to(device)
    pred = model(xb)
    return float(torch.mean((pred - yb) ** 2).item())


def compute_perm_importance(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    feature_cols: List[str],
    factor_cols: List[str],
    macro_cols: List[str],
    repeats: int,
    seed: int,
    device: torch.device,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if x.ndim != 3:
        raise ValueError(f"Expected x with 3 dims (N,T,D), got shape={x.shape}")
    if y.ndim != 2:
        raise ValueError(f"Expected y with 2 dims (N,K), got shape={y.shape}")
    if int(x.shape[0]) <= 0:
        raise ValueError("Permutation attribution requires non-empty samples.")
    if int(x.shape[2]) != len(feature_cols):
        raise ValueError(
            f"feature_cols length mismatch: len(feature_cols)={len(feature_cols)} x.shape[2]={x.shape[2]}"
        )

    factor_set = set(str(c) for c in factor_cols)
    macro_set = set(str(c) for c in macro_cols)
    baseline_mse = _mse(model=model, x=x, y=y, device=device)
    rows: List[Dict[str, float | str | int]] = []

    for k, feat in enumerate(feature_cols):
        deltas: List[float] = []
        x_perm = np.array(x, dtype=np.float32, copy=True)
        for r in range(repeats):
            seed_k_r = (int(seed) + int(k + 1) * 10007 + int(r + 1) * 101) % (2**32)
            perm = np.random.default_rng(seed_k_r).permutation(int(x.shape[0]))
            x_perm[:, :, k] = x[perm, :, k]
            mse_perm = _mse(model=model, x=x_perm, y=y, device=device)
            deltas.append(float(mse_perm - baseline_mse))

        if feat in factor_set:
            group = "factor"
        elif feat in macro_set:
            group = "macro"
        else:
            group = "other"
        rows.append(
            {
                "feature": str(feat),
                "group": group,
                "baseline_mse": float(baseline_mse),
                "delta_mse_mean": float(np.mean(deltas)),
                "delta_mse_std": float(np.std(deltas, ddof=1) if len(deltas) > 1 else 0.0),
                "repeats": int(repeats),
                "n_samples": int(x.shape[0]),
            }
        )

    df = pd.DataFrame(rows, columns=["feature", "group", "baseline_mse", "delta_mse_mean", "delta_mse_std", "repeats", "n_samples"])
    factors_group_abs = float(df.loc[df["group"] == "factor", "delta_mse_mean"].abs().sum()) if not df.empty else 0.0
    macro_group_abs = float(df.loc[df["group"] == "macro", "delta_mse_mean"].abs().sum()) if not df.empty else 0.0
    denom = factors_group_abs + macro_group_abs
    macro_share = float(macro_group_abs / denom) if denom > 0.0 else 0.0
    summary = {
        "factors_group_abs": factors_group_abs,
        "macro_group_abs": macro_group_abs,
        "macro_share": macro_share,
    }
    return df, summary
