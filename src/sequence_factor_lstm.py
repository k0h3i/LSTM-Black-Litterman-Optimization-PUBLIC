#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from split_spec_utils import (
    file_sha1,
    load_split_spec,
    parse_iso_date,
    split_membership,
)
from manifest_gate import gate_canonical
from universe_utils import load_data_version, load_symbols_manifest
from universe_utils import path_to_project_rel_or_fail, resolve_maybe_relative


FACTOR_SETS = {
    "px5": ["MKT", "MOM_252_21", "REV_21", "LOWVOL_63", "LIQ_63"],
}
ABLATION_CHOICES = [
    "none",
    "factors_only",
    "factors_plus_macro",
    "macro_only",
    "factors_plus_shuffled_macro",
]
DEFAULT_MACRO_COLS = ["spread_10y_2y", "spread_10y_3m", "spread_5y_2y"]
TRANSFORM_VERSION = "zscore_train_only_v1"


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    safe_mkdir(path.parent)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    # Write bytes to a temp file first, then atomically replace target.
    with tmp_path.open("wb") as fh:
        np.save(fh, arr)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def build_targets(input_values: np.ndarray, target_values: np.ndarray, dates: np.ndarray, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    n = input_values.shape[0]
    k = target_values.shape[1]
    y = np.full((n, k), np.nan, dtype=np.float32)
    maturity = np.full((n,), np.datetime64("NaT"), dtype="datetime64[ns]")
    for i in range(n):
        j = i + horizon
        if j >= n:
            continue
        seg = target_values[i + 1 : j + 1, :]
        y[i, :] = np.nansum(seg, axis=0).astype(np.float32)
        maturity[i] = dates[j]
    return y, maturity


def parse_macro_cols_arg(raw: str) -> List[str]:
    vals = [x.strip() for x in str(raw).split(",")]
    vals = [x for x in vals if x]
    seen: set[str] = set()
    out: List[str] = []
    for v in vals:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _normalize_list(v: Any) -> List[str]:
    if isinstance(v, list):
        return [str(x) for x in v]
    return []


def _normalize_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(v)
    except Exception:
        return None


def _require_int(v: Any, name: str) -> int:
    parsed = _normalize_int(v)
    if parsed is None:
        raise ValueError(f"Expected integer value for {name}, got {v!r}")
    return parsed


def _date_to_ns(ts: Optional[pd.Timestamp]) -> Optional[int]:
    if ts is None:
        return None
    return int(np.datetime64(pd.Timestamp(ts).normalize(), "ns").astype("int64"))


def _ns_to_iso(ns_val: int) -> str:
    return str(np.datetime64(int(ns_val), "ns"))[:10]


def horizon_membership_stats(
    *,
    split_name: str,
    signal_ns: np.ndarray,
    maturity_ns: np.ndarray,
    split_start: Optional[pd.Timestamp],
    split_end: Optional[pd.Timestamp],
) -> Dict[str, Any]:
    sig = np.asarray(signal_ns, dtype=np.int64)
    mat = np.asarray(maturity_ns, dtype=np.int64)
    n = int(sig.shape[0])
    start_ns = _date_to_ns(split_start)
    end_ns = _date_to_ns(split_end)
    if n == 0 or start_ns is None or end_ns is None:
        return {
            "split": split_name,
            "n_samples": n,
            "window_start": str(split_start)[:10] if split_start is not None else None,
            "window_end": str(split_end)[:10] if split_end is not None else None,
            "signal_date_min": None,
            "signal_date_max": None,
            "maturity_date_min": None,
            "maturity_date_max": None,
            "signal_outside_window": 0,
            "maturity_outside_window": 0,
            "either_outside_window": 0,
            "all_horizon_complete": True,
        }

    sig_in = (sig >= start_ns) & (sig <= end_ns)
    mat_in = (mat >= start_ns) & (mat <= end_ns)
    either_out = np.logical_not(sig_in & mat_in)
    return {
        "split": split_name,
        "n_samples": n,
        "window_start": str(split_start)[:10] if split_start is not None else None,
        "window_end": str(split_end)[:10] if split_end is not None else None,
        "signal_date_min": _ns_to_iso(int(sig.min())),
        "signal_date_max": _ns_to_iso(int(sig.max())),
        "maturity_date_min": _ns_to_iso(int(mat.min())),
        "maturity_date_max": _ns_to_iso(int(mat.max())),
        "signal_outside_window": int(np.sum(~sig_in)),
        "maturity_outside_window": int(np.sum(~mat_in)),
        "either_outside_window": int(np.sum(either_out)),
        "all_horizon_complete": bool(np.sum(either_out) == 0),
    }


def current_sequence_signature(
    args: argparse.Namespace,
    spec: Dict[str, Any],
    ablation_mode: str,
    ablation_seed: int,
    include_macro: bool,
    macro_cols: List[str],
    feature_cols: List[str],
    symbols_file_sha1: str,
) -> Dict[str, Any]:
    horizon = _require_int(getattr(args, "horizon", None), "horizon")
    time_steps = _require_int(getattr(args, "time_steps", None), "time_steps")
    return {
        "split_label": str(spec.get("split_label")),
        "windows": dict(spec.get("windows", {})),
        "include_macro": bool(include_macro),
        "macro_cols": list(macro_cols),
        "feature_cols": list(feature_cols),
        "horizon": horizon,
        "time_steps": time_steps,
        "factor_set": str(args.factor_set),
        "symbols_file_sha1": str(symbols_file_sha1),
        "transform_version": TRANSFORM_VERSION,
        "ablation_mode": str(ablation_mode),
        "ablation_seed": int(ablation_seed),
    }


def load_existing_sequence_signature(out_dir: Path) -> Optional[Dict[str, Any]]:
    meta_path = out_dir / "split_meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return {
        "split_label": str(meta.get("split_label")),
        "windows": dict(meta.get("windows", {})),
        "include_macro": bool(meta.get("include_macro", False)),
        "macro_cols": _normalize_list(meta.get("macro_cols")),
        "feature_cols": _normalize_list(meta.get("feature_cols")),
        "horizon": _normalize_int(meta.get("horizon")),
        "time_steps": _normalize_int(meta.get("time_steps")),
        "factor_set": str(meta.get("factor_set", "")),
        "symbols_file_sha1": str(meta.get("symbols_file_sha1", "")),
        "transform_version": str(meta.get("transform_version", "")),
        "ablation_mode": str(meta.get("ablation_mode", "none")),
        "ablation_seed": _normalize_int(meta.get("ablation_seed", 123)),
    }


def sequence_output_dir(project_root: Path, universe: str, horizon: int, time_steps: int, ablation_mode: str) -> Path:
    base = project_root / "curated" / universe / "factor_sequences" / f"h{horizon}_ts{time_steps}"
    if ablation_mode == "none":
        return base
    return Path(str(base) + f"__ab_{ablation_mode}")


def diff_signature(existing: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    diffs: Dict[str, Dict[str, Any]] = {}
    keys = sorted(set(existing.keys()) | set(current.keys()))
    for k in keys:
        if existing.get(k) != current.get(k):
            diffs[k] = {"existing": existing.get(k), "current": current.get(k)}
    return diffs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build factor-level LSTM sequences.")
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--universe", type=str, required=True)
    p.add_argument("--symbols-file", type=str, required=True)
    p.add_argument("--factor-set", type=str, default="px5", choices=sorted(FACTOR_SETS.keys()))
    p.add_argument("--horizon", type=int, default=21)
    p.add_argument("--time-steps", type=int, default=63)
    p.add_argument("--include-macro", action="store_true", help="Include lagged macro columns from panel_with_macro as additional input features.")
    p.add_argument("--macro-cols", type=str, default=None, help="Comma-separated macro columns to include when --include-macro is set.")
    p.add_argument(
        "--ablation",
        type=str,
        default="none",
        choices=ABLATION_CHOICES,
        help="Feature ablation mode. 'none' preserves current behavior/pathing.",
    )
    p.add_argument(
        "--ablation-seed",
        type=int,
        default=123,
        help="Seed used for deterministic shuffled-macro ablation.",
    )
    p.add_argument("--panel-path", type=str, default=None, help="Optional path override for panel_with_macro.parquet.")
    p.add_argument("--split-spec", type=str, required=True)
    p.add_argument("--overwrite", action="store_true", help="Allow rewriting incompatible existing sequence artifacts.")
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
    horizon = _require_int(getattr(args, "horizon", None), "horizon")
    time_steps = _require_int(getattr(args, "time_steps", None), "time_steps")
    ablation_seed = _require_int(getattr(args, "ablation_seed", None), "ablation_seed")
    max_age_days = _require_int(getattr(args, "download_manifest_max_age_days", None), "download_manifest_max_age_days")
    symbols_manifest = load_symbols_manifest(project_root, args.symbols_file)
    data_meta = load_data_version(project_root)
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

    factor_cols = FACTOR_SETS[args.factor_set]
    ablation_mode = str(args.ablation)
    include_macro = bool(args.include_macro)
    macro_cols: List[str] = []
    macro_lag_trading_days: Optional[int] = None
    macro_lag_source: Optional[str] = None
    macro_shuffle_applied = False
    macro_shuffle_cols: List[str] = []
    panel_path_used: Optional[Path] = None
    macro_report_path: Optional[Path] = None
    macro_needed = include_macro or (ablation_mode in {"factors_plus_macro", "macro_only", "factors_plus_shuffled_macro"})
    factor_path = project_root / "curated" / args.universe / "factor_daily.parquet"
    quality_report_path = project_root / "curated" / args.universe / "universe_quality_report.json"
    factor_meta_path = project_root / "curated" / args.universe / "factor_meta.json"
    if not factor_path.exists():
        raise FileNotFoundError(f"Missing factor daily file: {factor_path}")
    quality_report = {}
    if quality_report_path.exists():
        try:
            quality_report = json.loads(quality_report_path.read_text(encoding="utf-8"))
        except Exception:
            quality_report = {}
    panel_fingerprint = quality_report.get("panel_fingerprint", {})
    f = pd.read_parquet(factor_path).copy()
    for c in ["date"] + factor_cols:
        if c not in f.columns:
            raise ValueError(f"factor_daily missing column: {c}")
    f["date"] = pd.to_datetime(f["date"], errors="coerce").dt.normalize()
    f = f.dropna(subset=["date"]).sort_values("date").drop_duplicates(["date"], keep="last").reset_index(drop=True)

    if macro_needed:
        panel_path = (
            resolve_maybe_relative(project_root, args.panel_path)
            if args.panel_path
            else (project_root / "curated" / args.universe / "panel_with_macro.parquet").resolve()
        )
        panel_path_used = panel_path
        if not panel_path.exists():
            raise FileNotFoundError(
                f"--include-macro requires panel_with_macro path. Missing: {panel_path}"
            )
        macro_report_file = project_root / "reports" / args.universe / "panel_with_macro_quality.json"
        macro_report_path = macro_report_file
        macro_report = {}
        if macro_report_file.exists():
            try:
                macro_report = json.loads(macro_report_file.read_text(encoding="utf-8"))
            except Exception:
                macro_report = {}
        available_macro_cols = (
            list(macro_report.get("macro_cols_available") or [])
            or list(macro_report.get("macro_columns") or [])
        )
        if "macro_lag_trading_days" in macro_report or "macro_lag" in macro_report:
            macro_lag_raw = macro_report.get("macro_lag_trading_days", macro_report.get("macro_lag"))
            try:
                macro_lag_trading_days = int(macro_lag_raw)
            except Exception:
                macro_lag_trading_days = 1
            macro_lag_source = "panel_meta"
        else:
            macro_lag_trading_days = 1
            macro_lag_source = "unknown_defaulted"
            print(
                "[warn] macro_lag_trading_days missing from panel metadata; defaulting to 1. "
                "Ensure upstream macro lag is enforced in panel build."
            )

        macro_cols = parse_macro_cols_arg(args.macro_cols) if args.macro_cols else list(DEFAULT_MACRO_COLS)
        if not macro_cols:
            raise ValueError("Macro-inclusive mode requested but macro column list is empty.")
        missing_from_available = [c for c in macro_cols if available_macro_cols and c not in available_macro_cols]
        if missing_from_available:
            raise ValueError(
                "Requested macro columns missing from panel macro set. "
                f"Missing={missing_from_available}. Available={available_macro_cols}"
            )

        panel_req_cols = ["date"] + macro_cols
        try:
            p = pd.read_parquet(panel_path, columns=panel_req_cols).copy()
        except Exception as exc:
            raise ValueError(
                "Failed to read requested macro columns from panel_with_macro. "
                f"Requested={macro_cols}. Available macro columns={available_macro_cols}"
            ) from exc
        p["date"] = pd.to_datetime(p["date"], errors="coerce").dt.normalize()
        p = p.dropna(subset=["date"]).sort_values("date")
        p_macro = p.groupby("date", as_index=False)[macro_cols].first()
        f = f.merge(p_macro, on="date", how="left")

        lag_n = max(0, int(macro_lag_trading_days or 0))
        for c in macro_cols:
            s = pd.to_numeric(f[c], errors="coerce")
            if int(s.notna().sum()) == 0:
                continue
            if lag_n < len(s) and bool(s.iloc[lag_n:].isna().any()):
                n_bad = int(s.iloc[lag_n:].isna().sum())
                raise ValueError(
                    f"Macro alignment check failed for '{c}': {n_bad} NaNs found beyond expected initial lag window "
                    f"(lag={lag_n}). Verify upstream panel macro lag alignment."
                )

    if ablation_mode == "none":
        # Compatibility mode: preserve existing feature-selection behavior.
        feature_cols = list(factor_cols) + (list(macro_cols) if include_macro else [])
    elif ablation_mode == "factors_only":
        include_macro = False
        macro_cols = []
        feature_cols = list(factor_cols)
    elif ablation_mode == "factors_plus_macro":
        include_macro = True
        feature_cols = list(factor_cols) + list(macro_cols)
    elif ablation_mode == "macro_only":
        include_macro = True
        feature_cols = list(macro_cols)
    elif ablation_mode == "factors_plus_shuffled_macro":
        include_macro = True
        feature_cols = list(factor_cols) + list(macro_cols)
        macro_shuffle_applied = True
        macro_shuffle_cols = list(macro_cols)
    else:
        raise ValueError(f"Unknown ablation mode: {ablation_mode}")

    if ablation_mode in {"factors_plus_macro", "macro_only", "factors_plus_shuffled_macro"} and not macro_cols:
        raise ValueError(f"Ablation mode '{ablation_mode}' requires macro columns, but none were resolved.")
    for c in ["date"] + feature_cols:
        if c not in f.columns:
            raise ValueError(f"sequence features missing column: {c}")

    gap_days = f["date"].diff().dropna().dt.days
    cadence_median_gap_days = float(gap_days.median()) if not gap_days.empty else float("nan")
    if np.isfinite(cadence_median_gap_days) and cadence_median_gap_days > 7.0:
        raise ValueError(
            "factor_daily cadence appears non-daily (median gap "
            f"{cadence_median_gap_days:.1f} days). Rebuild panel so factor_daily uses trading-day cadence."
        )
    vals = f[feature_cols].to_numpy(dtype=np.float32)
    target_vals = f[factor_cols].to_numpy(dtype=np.float32)
    dates = f["date"].to_numpy(dtype="datetime64[ns]")

    y, maturity = build_targets(vals, target_vals, dates, horizon=horizon)
    mask_valid = np.all(np.isfinite(vals), axis=1) & np.all(np.isfinite(y), axis=1) & pd.notna(maturity)
    vals = vals[mask_valid]
    y = y[mask_valid]
    dates = dates[mask_valid]
    maturity = maturity[mask_valid]

    spec = load_split_spec(resolve_maybe_relative(project_root, args.split_spec))
    windows = {k: parse_iso_date(v) for k, v in spec["windows"].items()}

    out_dir = sequence_output_dir(
        project_root=project_root,
        universe=str(args.universe),
        horizon=horizon,
        time_steps=time_steps,
        ablation_mode=ablation_mode,
    )
    artifact_paths = [
        out_dir / "split_meta.json",
        out_dir / "factor_map.json",
        out_dir / "scaler.json",
        out_dir / "X_train.npy",
    ]
    existing_artifacts = [p for p in artifact_paths if p.exists()]
    if existing_artifacts:
        existing_sig = load_existing_sequence_signature(out_dir)
        if existing_sig is None:
            if not args.overwrite:
                existing_names = ", ".join([p.name for p in existing_artifacts])
                raise RuntimeError(
                    "Sequence output path already contains incompatible artifacts.\n"
                    f"path={out_dir}\n"
                    f"found={existing_names}\n"
                    "split_meta.json missing or unreadable, cannot verify compatibility.\n"
                    "Use --overwrite for intentional replacement or remove old artifacts manually."
                )
        else:
            current_sig = current_sequence_signature(
                args=args,
                spec=spec,
                ablation_mode=ablation_mode,
                ablation_seed=ablation_seed,
                include_macro=include_macro,
                macro_cols=macro_cols,
                feature_cols=feature_cols,
                symbols_file_sha1=str(symbols_manifest["symbols_file_sha1"]),
            )
            sig_diffs = diff_signature(existing_sig, current_sig)
            if sig_diffs and not args.overwrite:
                lines = []
                for k in sorted(sig_diffs.keys()):
                    lines.append(
                        f"  - {k}: existing={json.dumps(sig_diffs[k]['existing'], ensure_ascii=True, sort_keys=True)} "
                        f"current={json.dumps(sig_diffs[k]['current'], ensure_ascii=True, sort_keys=True)}"
                    )
                raise RuntimeError(
                    "Sequence output path already contains incompatible artifacts.\n"
                    f"path={out_dir}\n"
                    "signature_diffs:\n"
                    + "\n".join(lines)
                    + "\nUse --overwrite for intentional replacement or remove old artifacts manually."
                )

    X_tr: List[np.ndarray] = []
    y_tr: List[np.ndarray] = []
    d_tr: List[np.int64] = []
    m_tr: List[np.int64] = []
    X_va: List[np.ndarray] = []
    y_va: List[np.ndarray] = []
    d_va: List[np.int64] = []
    m_va: List[np.int64] = []
    X_te: List[np.ndarray] = []
    y_te: List[np.ndarray] = []
    d_te: List[np.int64] = []
    m_te: List[np.int64] = []
    assignment_counters = {
        "accepted_train": 0,
        "accepted_val": 0,
        "accepted_test": 0,
        "rejected_outside_window": 0,
        "rejected_maturity_missing": 0,
    }

    t = time_steps
    for i in range(t - 1, len(vals)):
        sig = pd.Timestamp(dates[i]).normalize()
        mat = pd.Timestamp(maturity[i]).normalize()
        if pd.isna(mat):
            assignment_counters["rejected_maturity_missing"] += 1
            continue
        window = vals[i - t + 1 : i + 1, :]
        target = y[i, :]
        sig_ns = np.datetime64(sig, "ns").astype("int64")
        mat_ns = np.datetime64(mat, "ns").astype("int64")

        if split_membership(sig, mat, windows["train_start"], windows["train_end"]):
            X_tr.append(window)
            y_tr.append(target)
            d_tr.append(sig_ns)
            m_tr.append(mat_ns)
            assignment_counters["accepted_train"] += 1
        elif split_membership(sig, mat, windows["val_start"], windows["val_end"]):
            X_va.append(window)
            y_va.append(target)
            d_va.append(sig_ns)
            m_va.append(mat_ns)
            assignment_counters["accepted_val"] += 1
        elif split_membership(sig, mat, windows["test_start"], windows["test_end"]):
            X_te.append(window)
            y_te.append(target)
            d_te.append(sig_ns)
            m_te.append(mat_ns)
            assignment_counters["accepted_test"] += 1
        else:
            assignment_counters["rejected_outside_window"] += 1

    if not X_tr:
        raise RuntimeError(
            "No training factor samples built. "
            f"Assignment counters: {assignment_counters}"
        )

    Xtr = np.asarray(X_tr, dtype=np.float32)
    ytr = np.asarray(y_tr, dtype=np.float32)
    Xva = np.asarray(X_va, dtype=np.float32) if X_va else np.zeros((0, t, len(feature_cols)), dtype=np.float32)
    yva = np.asarray(y_va, dtype=np.float32) if y_va else np.zeros((0, len(factor_cols)), dtype=np.float32)
    Xte = np.asarray(X_te, dtype=np.float32) if X_te else np.zeros((0, t, len(feature_cols)), dtype=np.float32)
    yte = np.asarray(y_te, dtype=np.float32) if y_te else np.zeros((0, len(factor_cols)), dtype=np.float32)
    dtr = np.asarray(d_tr, dtype=np.int64)
    dva = np.asarray(d_va, dtype=np.int64)
    dte = np.asarray(d_te, dtype=np.int64)
    mtr = np.asarray(m_tr, dtype=np.int64)
    mva = np.asarray(m_va, dtype=np.int64)
    mte = np.asarray(m_te, dtype=np.int64)
    horizon_report = {
        "schema_version": "v1",
        "split_label": str(spec.get("split_label")),
        "horizon": int(horizon),
        "time_steps": int(time_steps),
        "by_split": {
            "train": horizon_membership_stats(
                split_name="train",
                signal_ns=dtr,
                maturity_ns=mtr,
                split_start=windows["train_start"],
                split_end=windows["train_end"],
            ),
            "val": horizon_membership_stats(
                split_name="val",
                signal_ns=dva,
                maturity_ns=mva,
                split_start=windows["val_start"],
                split_end=windows["val_end"],
            ),
            "test": horizon_membership_stats(
                split_name="test",
                signal_ns=dte,
                maturity_ns=mte,
                split_start=windows["test_start"],
                split_end=windows["test_end"],
            ),
        },
    }
    total_horizon_violations = int(
        horizon_report["by_split"]["train"]["either_outside_window"]
        + horizon_report["by_split"]["val"]["either_outside_window"]
        + horizon_report["by_split"]["test"]["either_outside_window"]
    )
    horizon_report["total_either_outside_window"] = total_horizon_violations
    horizon_report["all_splits_horizon_complete"] = bool(total_horizon_violations == 0)
    safe_mkdir(out_dir)
    horizon_report_path = out_dir / "horizon_membership_report.json"
    horizon_report_path.write_text(json.dumps(horizon_report, indent=2), encoding="utf-8")
    if total_horizon_violations > 0:
        raise RuntimeError(
            "Horizon-complete split validation failed. "
            f"total_either_outside_window={total_horizon_violations} "
            f"report={horizon_report_path}"
        )

    feat_mean = Xtr.reshape(-1, Xtr.shape[-1]).mean(axis=0)
    feat_std = Xtr.reshape(-1, Xtr.shape[-1]).std(axis=0)
    feat_std = np.where(feat_std < 1e-8, 1.0, feat_std)

    def standardize(x: np.ndarray) -> np.ndarray:
        return ((x - feat_mean[None, None, :]) / feat_std[None, None, :]).astype(np.float32)

    Xtr = standardize(Xtr)
    Xva = standardize(Xva)
    Xte = standardize(Xte)

    if macro_shuffle_applied:
        n_train = int(Xtr.shape[0])
        if n_train <= 0:
            raise RuntimeError("Macro shuffle requested but X_train has no samples.")
        for j, col in enumerate(macro_cols):
            if col not in feature_cols:
                continue
            gidx = int(feature_cols.index(col))
            seed_j = (int(ablation_seed) + int(j + 1) * 10007) % (2**32)
            perm = np.random.default_rng(seed_j).permutation(n_train)
            Xtr[:, :, gidx] = Xtr[perm, :, gidx]

    safe_mkdir(out_dir)
    save_npy_atomic(out_dir / "X_train.npy", Xtr)
    save_npy_atomic(out_dir / "y_train.npy", ytr)
    save_npy_atomic(out_dir / "date_train.npy", dtr)
    save_npy_atomic(out_dir / "maturity_train.npy", mtr)
    save_npy_atomic(out_dir / "X_val.npy", Xva)
    save_npy_atomic(out_dir / "y_val.npy", yva)
    save_npy_atomic(out_dir / "date_val.npy", dva)
    save_npy_atomic(out_dir / "maturity_val.npy", mva)
    save_npy_atomic(out_dir / "X_test.npy", Xte)
    save_npy_atomic(out_dir / "y_test.npy", yte)
    save_npy_atomic(out_dir / "date_test.npy", dte)
    save_npy_atomic(out_dir / "maturity_test.npy", mte)

    (out_dir / "factor_map.json").write_text(
        json.dumps(
            {
                "factors": factor_cols,
                "macro_cols": macro_cols,
                "feature_cols": feature_cols,
                "include_macro": include_macro,
                "ablation_mode": ablation_mode,
                "ablation_seed": int(ablation_seed),
                "macro_shuffle_applied": bool(macro_shuffle_applied),
                "macro_shuffle_cols": list(macro_shuffle_cols),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    scaler_payload = {
        "transform_version": TRANSFORM_VERSION,
        "train_only_fit": True,
        "feature_cols": feature_cols,
        "factor_cols": factor_cols,
        "macro_cols": macro_cols,
        "include_macro": include_macro,
        "macro_included": bool(len(macro_cols) > 0 and include_macro),
        "macro_lag_trading_days": int(macro_lag_trading_days) if macro_lag_trading_days is not None else None,
        "macro_lag_source": macro_lag_source,
        "ablation_mode": ablation_mode,
        "ablation_seed": int(ablation_seed),
        "macro_shuffle_applied": bool(macro_shuffle_applied),
        "macro_shuffle_cols": list(macro_shuffle_cols),
        "macro_shuffle_scope": "train_only" if macro_shuffle_applied else None,
        "mean": feat_mean.tolist(),
        "std": feat_std.tolist(),
    }
    scaler_path = out_dir / "scaler.json"
    scaler_path.write_text(json.dumps(scaler_payload, indent=2), encoding="utf-8")
    split_meta = {
        "path_style": "project_relative_v1",
        "phase_label": data_meta.get("phase_label"),
        "phase_epoch": data_meta.get("phase_epoch"),
        "spec_version": spec["spec_version"],
        "calendar": spec["calendar"],
        "protocol_tag": spec["protocol_tag"],
        "split_label": spec["split_label"],
        "windows": spec["windows"],
        "factor_set": args.factor_set,
        "include_macro": include_macro,
        "macro_included": bool(len(macro_cols) > 0 and include_macro),
        "factor_cols": factor_cols,
        "macro_cols": macro_cols,
        "feature_cols": feature_cols,
        "feature_dim": int(len(feature_cols)),
        "macro_lag_trading_days": int(macro_lag_trading_days) if macro_lag_trading_days is not None else None,
        "macro_lag_source": macro_lag_source,
        "ablation_mode": ablation_mode,
        "ablation_seed": int(ablation_seed),
        "macro_shuffle_applied": bool(macro_shuffle_applied),
        "macro_shuffle_cols": list(macro_shuffle_cols),
        "macro_shuffle_scope": "train_only" if macro_shuffle_applied else None,
        "horizon": horizon,
        "time_steps": time_steps,
        "factor_daily_path": path_to_project_rel_or_fail(project_root, factor_path, "factor_daily_path"),
        "factor_daily_sha1": file_sha1(factor_path),
        "panel_path_used": path_to_project_rel_or_fail(project_root, panel_path_used, "panel_path_used") if panel_path_used is not None else None,
        "macro_report_path": path_to_project_rel_or_fail(project_root, macro_report_path, "macro_report_path") if macro_report_path is not None and macro_report_path.exists() else None,
        "factor_meta_path": path_to_project_rel_or_fail(project_root, factor_meta_path, "factor_meta_path") if factor_meta_path.exists() else None,
        "symbols_file_path": symbols_manifest["symbols_file_path"],
        "symbols_file_canonical_path": symbols_manifest.get("symbols_file_canonical_path"),
        "symbols_file_sha1": symbols_manifest["symbols_file_sha1"],
        "symbols_count": symbols_manifest["symbols_count"],
        "source_id": data_meta.get("source_id"),
        "data_version": data_meta.get("data_version"),
        "dataset_revision": data_meta.get("dataset_revision"),
        "hf_commit_hash": data_meta.get("hf_commit_hash"),
        "transform_version": TRANSFORM_VERSION,
        "train_only_fit": True,
        "scaler_path": path_to_project_rel_or_fail(project_root, scaler_path, "scaler_path"),
        "signal_date_arrays": {
            "train": "date_train.npy",
            "val": "date_val.npy",
            "test": "date_test.npy",
        },
        "maturity_date_arrays": {
            "train": "maturity_train.npy",
            "val": "maturity_val.npy",
            "test": "maturity_test.npy",
        },
        "assignment_counters": assignment_counters,
        "horizon_membership_report": path_to_project_rel_or_fail(
            project_root, horizon_report_path, "horizon_membership_report"
        ),
        "panel_fingerprint": panel_fingerprint,
        "panel_fingerprint_sha1": panel_fingerprint.get("coverage_sha1"),
        "download_manifest_path": download_meta.get("download_manifest_path"),
        "download_manifest_exists": bool(download_meta.get("download_manifest_exists")),
        "download_manifest_stale": bool(download_meta.get("download_manifest_stale")),
        "download_manifest_age_days": download_meta.get("download_manifest_age_days"),
        "download_manifest_download_time_utc": download_meta.get("download_time_utc"),
        "download_manifest_resolved_revision": download_meta.get("resolved_revision"),
        "download_manifest_source_id": download_meta.get("source_id"),
        "download_manifest_file_count": _normalize_int(download_meta.get("file_count")) or 0,
        "factor_cadence_median_gap_days": cadence_median_gap_days,
    }
    (out_dir / "split_meta.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")

    summary = {
        "path_style": "project_relative_v1",
        "phase_label": data_meta.get("phase_label"),
        "phase_epoch": data_meta.get("phase_epoch"),
        "universe": args.universe,
        "factor_set": args.factor_set,
        "include_macro": include_macro,
        "macro_included": bool(len(macro_cols) > 0 and include_macro),
        "factor_cols": factor_cols,
        "macro_cols": macro_cols,
        "feature_cols": feature_cols,
        "feature_dim": int(len(feature_cols)),
        "macro_lag_trading_days": int(macro_lag_trading_days) if macro_lag_trading_days is not None else None,
        "macro_lag_source": macro_lag_source,
        "ablation_mode": ablation_mode,
        "ablation_seed": int(ablation_seed),
        "macro_shuffle_applied": bool(macro_shuffle_applied),
        "macro_shuffle_cols": list(macro_shuffle_cols),
        "macro_shuffle_scope": "train_only" if macro_shuffle_applied else None,
        "horizon": horizon,
        "time_steps": time_steps,
        "split_spec": spec,
        "panel_path_used": path_to_project_rel_or_fail(project_root, panel_path_used, "panel_path_used") if panel_path_used is not None else None,
        "macro_report_path": path_to_project_rel_or_fail(project_root, macro_report_path, "macro_report_path") if macro_report_path is not None and macro_report_path.exists() else None,
        "symbols_file_path": symbols_manifest["symbols_file_path"],
        "symbols_file_canonical_path": symbols_manifest.get("symbols_file_canonical_path"),
        "symbols_file_sha1": symbols_manifest["symbols_file_sha1"],
        "symbols_count": symbols_manifest["symbols_count"],
        "source_id": data_meta.get("source_id"),
        "data_version": data_meta.get("data_version"),
        "dataset_revision": data_meta.get("dataset_revision"),
        "hf_commit_hash": data_meta.get("hf_commit_hash"),
        "transform_version": TRANSFORM_VERSION,
        "train_only_fit": True,
        "scaler_path": path_to_project_rel_or_fail(project_root, scaler_path, "scaler_path"),
        "signal_date_arrays": {
            "train": "date_train.npy",
            "val": "date_val.npy",
            "test": "date_test.npy",
        },
        "maturity_date_arrays": {
            "train": "maturity_train.npy",
            "val": "maturity_val.npy",
            "test": "maturity_test.npy",
        },
        "assignment_counters": assignment_counters,
        "horizon_membership_report": path_to_project_rel_or_fail(
            project_root, horizon_report_path, "horizon_membership_report"
        ),
        "factor_meta_path": path_to_project_rel_or_fail(project_root, factor_meta_path, "factor_meta_path") if factor_meta_path.exists() else None,
        "panel_fingerprint": panel_fingerprint,
        "panel_fingerprint_sha1": panel_fingerprint.get("coverage_sha1"),
        "download_manifest_path": download_meta.get("download_manifest_path"),
        "download_manifest_exists": bool(download_meta.get("download_manifest_exists")),
        "download_manifest_stale": bool(download_meta.get("download_manifest_stale")),
        "download_manifest_age_days": download_meta.get("download_manifest_age_days"),
        "download_manifest_download_time_utc": download_meta.get("download_time_utc"),
        "download_manifest_resolved_revision": download_meta.get("resolved_revision"),
        "download_manifest_source_id": download_meta.get("source_id"),
        "download_manifest_file_count": _normalize_int(download_meta.get("file_count")) or 0,
        "factor_cadence_median_gap_days": cadence_median_gap_days,
        "counts": {"train": int(len(Xtr)), "val": int(len(Xva)), "test": int(len(Xte))},
    }
    label = str(spec["split_label"]).replace("/", "_")
    suffix = "" if ablation_mode == "none" else f"__ab_{ablation_mode}"
    specific_summary = out_dir.parent / f"summary_h{args.horizon}__{label}{suffix}.json"
    specific_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved factor sequences: {out_dir}")
    print(f"Counts: train={len(Xtr)} val={len(Xva)} test={len(Xte)}")


if __name__ == "__main__":
    main()
