#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from contextlib import nullcontext
from pathlib import Path
from collections.abc import Sized
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from attribution_utils import compute_perm_importance
from manifest_gate import gate_canonical
from split_spec_utils import load_split_spec
from universe_utils import (
    load_data_version,
    load_symbols_manifest,
    path_to_project_rel_or_fail,
    resolve_maybe_relative,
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
LEGACY_OPTIONAL_SIGNATURE_KEYS = {
    "hidden_size",
    "num_layers",
    "dropout",
    "lr",
    "weight_decay",
    "batch_size",
    "epochs",
    "num_workers",
    "amp",
    "early_stopping_patience",
    "early_stopping_min_delta",
    "early_stopping_min_epochs",
    "model_output_suffix",
}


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


class NpyFactorDataset(Dataset):
    def __init__(self, x_path: Path, y_path: Path):
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")
        assert len(self.x) == len(self.y)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int):
        # Return ndarray views; collate performs a single contiguous float32 copy per batch.
        return self.x[idx], self.y[idx]


class LSTMFactorRegressor(nn.Module):
    def __init__(self, input_size: int, output_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = self.dropout(out[:, -1, :])
        return self.fc(last)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool = False) -> Dict[str, float]:
    model.eval()
    mse = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with _autocast_context(device, use_amp):
            pred = model(x)
            loss = torch.mean((pred - y) ** 2)
        b = y.shape[0]
        mse += float(loss.item()) * b
        n += b
    mse /= max(1, n)
    rmse = math.sqrt(mse)
    return {"mse": mse, "rmse": rmse}


def _seed_worker(worker_id: int) -> None:
    # Keep numpy/random deterministic per worker process.
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _collate_batch_float32(batch: List[tuple[np.ndarray, np.ndarray]]) -> tuple[torch.Tensor, torch.Tensor]:
    x_items, y_items = zip(*batch)
    x_np = np.stack(x_items, axis=0).astype(np.float32, copy=False)
    y_np = np.stack(y_items, axis=0).astype(np.float32, copy=False)
    if not x_np.flags.c_contiguous:
        x_np = np.ascontiguousarray(x_np)
    if not y_np.flags.c_contiguous:
        y_np = np.ascontiguousarray(y_np)
    return torch.from_numpy(x_np), torch.from_numpy(y_np)


def _autocast_context(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _make_grad_scaler(device: torch.device, use_amp: bool) -> Any:
    # Resolve dynamically to avoid static-export mismatches in torch stubs.
    amp_mod = getattr(torch, "amp", None)
    grad_scaler_cls = getattr(amp_mod, "GradScaler", None) if amp_mod is not None else None
    if callable(grad_scaler_cls):
        if device.type == "cuda":
            for kwargs in (
                {"device": "cuda", "enabled": use_amp},
                {"device_type": "cuda", "enabled": use_amp},
            ):
                try:
                    return grad_scaler_cls(**kwargs)
                except TypeError:
                    pass
            try:
                return grad_scaler_cls("cuda", enabled=use_amp)
            except TypeError:
                # Older signatures may not accept device type as positional arg.
                return grad_scaler_cls(enabled=use_amp)
        for kwargs in (
            {"device": "cpu", "enabled": False},
            {"device_type": "cpu", "enabled": False},
        ):
            try:
                return grad_scaler_cls(**kwargs)
            except TypeError:
                pass
        return grad_scaler_cls(enabled=False)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def ensure_non_empty_validation_split(ds_val: Sized) -> None:
    if len(ds_val) == 0:
        raise RuntimeError(
            "Validation split is empty. Check split spec/sequence generation before training."
        )


def early_stopping_enabled(args: argparse.Namespace) -> bool:
    return _require_int(getattr(args, "early_stopping_patience", None), "early_stopping_patience") > 0


def load_split_meta(seq_dir: Path, split_spec_path: str | None, split_label: str | None, project_root: Path) -> Dict:
    meta_path = seq_dir / "split_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing split_meta.json: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if split_label is not None and str(meta.get("split_label")) != str(split_label):
        raise ValueError(f"split_label mismatch: {meta.get('split_label')} vs {split_label}")
    if split_spec_path is not None:
        spec = load_split_spec(resolve_maybe_relative(project_root, split_spec_path))
        for k in ["spec_version", "calendar", "protocol_tag", "split_label"]:
            if str(meta.get(k)) != str(spec.get(k)):
                raise ValueError(f"split meta mismatch for {k}: {meta.get(k)} vs {spec.get(k)}")
        mw = meta.get("windows", {})
        sw = spec.get("windows", {})
        for k in ["train_start", "train_end", "val_start", "val_end", "test_start", "test_end"]:
            if str(mw.get(k)) != str(sw.get(k)):
                raise ValueError(f"split window mismatch {k}: {mw.get(k)} vs {sw.get(k)}")
    return meta


def load_transform_meta(seq_dir: Path) -> Dict:
    scaler_path = seq_dir / "scaler.json"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Missing scaler metadata: {scaler_path}")
    meta = json.loads(scaler_path.read_text(encoding="utf-8"))
    if "mean" not in meta or "std" not in meta:
        raise ValueError(f"Invalid scaler metadata (missing mean/std): {scaler_path}")
    if "transform_version" not in meta or "train_only_fit" not in meta:
        raise ValueError(f"Invalid scaler metadata (missing transform_version/train_only_fit): {scaler_path}")
    return meta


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


def _normalize_bool(v: Any) -> Optional[bool]:
    if v is None:
        return None
    return bool(v)


def current_training_signature(
    args: argparse.Namespace,
    split_meta: Dict[str, Any],
    symbols_manifest: Dict[str, Any],
    ablation_mode: str,
    ablation_seed: int,
    include_macro: bool,
    macro_cols: List[str],
    feature_cols: List[str],
    project_root: Path,
) -> Dict[str, Any]:
    horizon = _require_int(getattr(args, "horizon", None), "horizon")
    time_steps = _require_int(getattr(args, "time_steps", None), "time_steps")
    seed = _require_int(getattr(args, "seed", None), "seed")
    epochs = _require_int(getattr(args, "epochs", None), "epochs")
    num_workers = _require_int(getattr(args, "num_workers", None), "num_workers")
    split_spec_path = (
        path_to_project_rel_or_fail(project_root, resolve_maybe_relative(project_root, args.split_spec), "split_spec_path")
        if args.split_spec
        else None
    )
    return {
        "split_label": str(split_meta.get("split_label", "")),
        "windows": dict(split_meta.get("windows", {})),
        "split_spec_path": split_spec_path,
        "include_macro": bool(include_macro),
        "macro_cols": list(macro_cols),
        "feature_cols": list(feature_cols),
        "horizon": horizon,
        "time_steps": time_steps,
        "symbols_file_sha1": str(symbols_manifest["symbols_file_sha1"]),
        "seed": seed,
        "ablation_mode": str(ablation_mode),
        "ablation_seed": int(ablation_seed),
        "hidden_size": int(args.hidden_size),
        "num_layers": int(args.num_layers),
        "dropout": float(args.dropout),
        "lr": float(args.lr),
        "weight_decay": float(getattr(args, "weight_decay", 1e-4)),
        "batch_size": int(args.batch_size),
        "epochs": epochs,
        "num_workers": num_workers,
        "amp": bool(args.amp),
        "early_stopping_patience": int(args.early_stopping_patience),
        "early_stopping_min_delta": float(args.early_stopping_min_delta),
        "early_stopping_min_epochs": int(args.early_stopping_min_epochs),
        "model_output_suffix": str(getattr(args, "model_output_suffix", "")),
    }


def load_existing_training_signature(metrics_path: Path) -> Optional[Dict[str, Any]]:
    if not metrics_path.exists():
        return None
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    run_meta = payload.get("run_meta", {}) if isinstance(payload, dict) else {}
    split_meta = payload.get("split_meta", {}) if isinstance(payload, dict) else {}
    return {
        "split_label": str(split_meta.get("split_label", "")),
        "windows": dict(split_meta.get("windows", {})),
        "split_spec_path": run_meta.get("split_spec_path"),
        "include_macro": bool(run_meta.get("include_macro", False)),
        "macro_cols": _normalize_list(run_meta.get("macro_cols")),
        "feature_cols": _normalize_list(run_meta.get("feature_cols")),
        "horizon": _normalize_int(run_meta.get("horizon", split_meta.get("horizon"))),
        "time_steps": _normalize_int(run_meta.get("time_steps", split_meta.get("time_steps"))),
        "symbols_file_sha1": str(run_meta.get("symbols_file_sha1", "")),
        "seed": _normalize_int(run_meta.get("seed")),
        "ablation_mode": str(run_meta.get("ablation_mode", "none")),
        "ablation_seed": _normalize_int(run_meta.get("ablation_seed", 123)),
        "hidden_size": _normalize_int(run_meta.get("hidden_size")),
        "num_layers": _normalize_int(run_meta.get("num_layers")),
        "dropout": run_meta.get("dropout"),
        "lr": run_meta.get("lr"),
        "weight_decay": run_meta.get("weight_decay"),
        "batch_size": _normalize_int(run_meta.get("batch_size")),
        "epochs": _normalize_int(run_meta.get("epochs")),
        "num_workers": _normalize_int(run_meta.get("num_workers")),
        "amp": _normalize_bool(run_meta.get("amp")),
        "early_stopping_patience": _normalize_int(run_meta.get("early_stopping_patience")),
        "early_stopping_min_delta": run_meta.get("early_stopping_min_delta"),
        "early_stopping_min_epochs": _normalize_int(run_meta.get("early_stopping_min_epochs")),
        "model_output_suffix": str(run_meta.get("model_output_suffix", "")),
    }


def diff_signature(existing: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    diffs: Dict[str, Dict[str, Any]] = {}
    for k in sorted(set(existing.keys()) | set(current.keys())):
        if k in LEGACY_OPTIONAL_SIGNATURE_KEYS and existing.get(k) is None:
            # Backward compatibility: pre-hardening artifacts may not carry these keys.
            continue
        if existing.get(k) != current.get(k):
            diffs[k] = {"existing": existing.get(k), "current": current.get(k)}
    return diffs


def configure_determinism(seed: int, deterministic: bool) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        det_error = None
        try:
            torch.use_deterministic_algorithms(True)
        except Exception as exc:
            det_error = str(exc)
    else:
        det_error = None
        try:
            torch.use_deterministic_algorithms(False)
        except Exception as exc:
            det_error = str(exc)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = bool(cuda_available)

    return {
        "seed": int(seed),
        "deterministic_mode": bool(deterministic),
        "cuda_available": bool(cuda_available),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": bool(getattr(torch.backends.cudnn, "deterministic", False)),
        "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
        "deterministic_algorithms_enabled": bool(torch.are_deterministic_algorithms_enabled())
        if hasattr(torch, "are_deterministic_algorithms_enabled")
        else None,
        "deterministic_setup_error": det_error,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train factor LSTM with MC dropout.")
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--universe", type=str, required=True)
    p.add_argument("--symbols-file", type=str, required=True)
    p.add_argument("--horizon", type=int, default=21)
    p.add_argument("--time-steps", type=int, default=63)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument(
        "--ablation",
        type=str,
        default="none",
        choices=ABLATION_CHOICES,
        help="Feature ablation mode. Must match the sequence artifact mode.",
    )
    p.add_argument(
        "--ablation-seed",
        type=int,
        default=123,
        help="Ablation seed used by sequence generation (metadata parity only for non-shuffle modes here).",
    )
    p.add_argument(
        "--model-output-suffix",
        type=str,
        default="",
        help="Optional suffix appended to model output directory (used by control runner for per-seed isolation).",
    )
    p.add_argument(
        "--risk-model-mode",
        type=str,
        default="asset",
        choices=["asset", "factor"],
        help="Metadata-only risk model mode marker for downstream backtest parity/provenance.",
    )
    p.add_argument("--run-attribution", action="store_true", help="Force-run permutation attribution even when macro is not included.")
    p.add_argument("--attr-split", type=str, default="val", choices=["val", "test"], help="Requested split for attribution.")
    p.add_argument("--attr-repeats", type=int, default=5, help="Permutation repeats per feature for attribution.")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision (speed path).")
    p.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Enable early stopping when >0 (number of non-improving epochs tolerated).",
    )
    p.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-4,
        help="Minimum validation MSE improvement to reset early-stopping patience.",
    )
    p.add_argument(
        "--early-stopping-min-epochs",
        type=int,
        default=0,
        help="Do not evaluate early-stopping until this epoch is reached.",
    )
    p.add_argument("--split-spec", type=str, required=True)
    p.add_argument("--split-label", type=str, default=None)
    p.add_argument("--overwrite", action="store_true", help="Allow rewriting incompatible existing model artifacts.")
    p.add_argument("--non-deterministic", action="store_true", help="Opt out of strict deterministic training mode.")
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


def normalize_model_output_suffix(raw: str) -> str:
    suffix = str(raw or "").strip()
    if not suffix:
        return ""
    if "/" in suffix or "\\" in suffix:
        raise ValueError("--model-output-suffix must not contain path separators.")
    if ".." in suffix:
        raise ValueError("--model-output-suffix cannot contain '..'.")
    return suffix


def main() -> None:
    args = parse_args()
    epochs = _require_int(getattr(args, "epochs", None), "epochs")
    num_workers = _require_int(getattr(args, "num_workers", None), "num_workers")
    horizon = _require_int(getattr(args, "horizon", None), "horizon")
    time_steps = _require_int(getattr(args, "time_steps", None), "time_steps")
    ablation_seed = _require_int(getattr(args, "ablation_seed", None), "ablation_seed")
    seed = _require_int(getattr(args, "seed", None), "seed")
    model_output_suffix = normalize_model_output_suffix(str(getattr(args, "model_output_suffix", "")))
    max_age_days = _require_int(getattr(args, "download_manifest_max_age_days", None), "download_manifest_max_age_days")
    if epochs <= 0:
        raise ValueError("--epochs must be > 0.")
    if num_workers < 0:
        raise ValueError("--num-workers must be >= 0.")
    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()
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

    ablation_mode = str(args.ablation)
    seq_dir = sequence_output_dir(project_root, str(args.universe), horizon, time_steps, ablation_mode)
    split_meta = load_split_meta(seq_dir, args.split_spec, args.split_label, project_root=project_root)
    split_ablation_mode = str(split_meta.get("ablation_mode", "none"))
    split_ablation_seed = _require_int(split_meta.get("ablation_seed", ablation_seed), "split_meta.ablation_seed")
    if split_ablation_mode != ablation_mode:
        raise ValueError(
            f"Ablation mode mismatch: sequence split_meta has '{split_ablation_mode}' but trainer requested '{ablation_mode}'."
        )
    if split_ablation_seed != ablation_seed:
        raise ValueError(
            f"Ablation seed mismatch: sequence split_meta has {split_ablation_seed} but trainer requested {ablation_seed}."
        )
    split_label_for_output = str(split_meta.get("split_label", args.split_label or Path(args.split_spec).stem))
    out_dir = model_output_dir(
        project_root,
        str(args.universe),
        horizon,
        time_steps,
        ablation_mode,
        split_label_for_output,
    )
    if model_output_suffix:
        out_dir = Path(str(out_dir) + model_output_suffix)
    transform_meta = load_transform_meta(seq_dir)
    sm_sha = str(split_meta.get("symbols_file_sha1", ""))
    if sm_sha and sm_sha != str(symbols_manifest["symbols_file_sha1"]):
        raise ValueError(
            f"symbols_file_sha1 mismatch: split_meta={sm_sha} cli={symbols_manifest['symbols_file_sha1']}"
        )
    sm_transform_version = str(split_meta.get("transform_version", ""))
    if not sm_transform_version:
        raise ValueError("split_meta.json missing transform_version.")
    if sm_transform_version != str(transform_meta.get("transform_version", "")):
        raise ValueError(
            f"transform_version mismatch: split_meta={sm_transform_version} scaler={transform_meta.get('transform_version')}"
        )
    if bool(split_meta.get("train_only_fit", False)) != bool(transform_meta.get("train_only_fit", False)):
        raise ValueError("train_only_fit mismatch between split_meta.json and scaler.json.")

    factor_map_path = seq_dir / "factor_map.json"
    if not factor_map_path.exists():
        raise FileNotFoundError(f"Missing factor map: {factor_map_path}")
    fmap = json.loads(factor_map_path.read_text(encoding="utf-8"))
    factor_names = list(split_meta.get("factor_cols") or fmap.get("factors") or [])
    macro_cols = list(split_meta.get("macro_cols") or fmap.get("macro_cols") or [])
    feature_cols = list(split_meta.get("feature_cols") or fmap.get("feature_cols") or factor_names)
    include_macro = bool(split_meta.get("include_macro", bool(macro_cols)))
    macro_included = bool(split_meta.get("macro_included", include_macro and bool(macro_cols)))
    macro_lag_trading_days = split_meta.get("macro_lag_trading_days")
    macro_lag_source = split_meta.get("macro_lag_source")
    deterministic_mode = not bool(args.non_deterministic)

    model_path = out_dir / "lstm_mc_dropout.pt"
    train_metrics_path = out_dir / "train_metrics.json"
    existing_artifacts = [p for p in [model_path, train_metrics_path] if p.exists()]
    if existing_artifacts:
        existing_sig = load_existing_training_signature(train_metrics_path)
        if existing_sig is None:
            if not args.overwrite:
                found = ", ".join([p.name for p in existing_artifacts])
                raise RuntimeError(
                    "Model output path already contains incompatible artifacts.\n"
                    f"path={out_dir}\n"
                    f"found={found}\n"
                    "train_metrics.json missing or unreadable, cannot verify compatibility.\n"
                    "Use --overwrite for intentional replacement or remove old artifacts manually."
                )
        else:
            current_sig = current_training_signature(
                args=args,
                split_meta=split_meta,
                symbols_manifest=symbols_manifest,
                ablation_mode=ablation_mode,
                ablation_seed=ablation_seed,
                include_macro=include_macro,
                macro_cols=macro_cols,
                feature_cols=feature_cols,
                project_root=project_root,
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
                    "Model output path already contains incompatible artifacts.\n"
                    f"path={out_dir}\n"
                    "signature_diffs:\n"
                    + "\n".join(lines)
                    + "\nUse --overwrite for intentional replacement or remove old artifacts manually."
                )

    out_dir.mkdir(parents=True, exist_ok=True)

    ds_tr = NpyFactorDataset(seq_dir / "X_train.npy", seq_dir / "y_train.npy")
    ds_va = NpyFactorDataset(seq_dir / "X_val.npy", seq_dir / "y_val.npy")
    if len(ds_tr) == 0:
        raise RuntimeError("No factor training samples.")
    ensure_non_empty_validation_split(ds_va)

    x0 = np.load(seq_dir / "X_train.npy", mmap_mode="r")
    _, t, f = x0.shape
    y0 = np.load(seq_dir / "y_train.npy", mmap_mode="r")
    k = int(y0.shape[1])
    del x0, y0
    if feature_cols and len(feature_cols) != f:
        raise ValueError(
            f"feature_cols dimension mismatch: split_meta has {len(feature_cols)} columns but X_train has {f}."
        )
    if factor_names and len(factor_names) != k:
        raise ValueError(
            f"factor_cols dimension mismatch: split_meta has {len(factor_names)} factors but y_train has {k}."
        )
    if len(transform_meta.get("mean", [])) != f or len(transform_meta.get("std", [])) != f:
        raise ValueError(
            f"Scaler feature dimension mismatch: expected {f}, got mean={len(transform_meta.get('mean', []))} "
            f"std={len(transform_meta.get('std', []))}"
        )

    determinism_flags = configure_determinism(seed=seed, deterministic=deterministic_mode)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    if bool(args.amp) and device.type != "cuda":
        print("[warn] --amp requested but CUDA is unavailable; running without AMP.")
    g = torch.Generator()
    g.manual_seed(seed)

    dl_tr_kwargs: Dict[str, Any] = {
        "batch_size": int(args.batch_size),
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "generator": g,
        "collate_fn": _collate_batch_float32,
    }
    if num_workers > 0:
        dl_tr_kwargs["worker_init_fn"] = _seed_worker
        dl_tr_kwargs["persistent_workers"] = True
        dl_tr_kwargs["prefetch_factor"] = 2

    dl_va_kwargs: Dict[str, Any] = {
        "batch_size": int(args.batch_size),
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "collate_fn": _collate_batch_float32,
    }
    if num_workers > 0:
        dl_va_kwargs["worker_init_fn"] = _seed_worker
        dl_va_kwargs["persistent_workers"] = True
        dl_va_kwargs["prefetch_factor"] = 2

    dl_tr = DataLoader(ds_tr, **dl_tr_kwargs)
    dl_va = DataLoader(ds_va, **dl_va_kwargs)

    model = LSTMFactorRegressor(
        input_size=f,
        output_size=k,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=float(args.weight_decay))
    scaler = _make_grad_scaler(device=device, use_amp=use_amp)

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    early_stop_patience = max(0, int(args.early_stopping_patience))
    early_stop_min_delta = float(args.early_stopping_min_delta)
    early_stop_min_epochs = max(0, int(args.early_stopping_min_epochs))
    early_stop_metric = float("inf")
    early_stop_wait = 0
    early_stopped = False
    stopped_epoch: Optional[int] = None
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        run_loss = 0.0
        n = 0
        for xb, yb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with _autocast_context(device, use_amp):
                pred = model(xb)
                loss = torch.mean((pred - yb) ** 2)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            b = yb.shape[0]
            run_loss += float(loss.item()) * b
            n += b
        tr_mse = run_loss / max(1, n)
        va = evaluate(model, dl_va, device, use_amp=use_amp)
        history.append({"epoch": ep, "train_mse": tr_mse, "train_rmse": math.sqrt(tr_mse), "val_mse": va["mse"], "val_rmse": va["rmse"]})
        print(f"epoch {ep:02d} | train_rmse={math.sqrt(tr_mse):.6f} | val_rmse={va['rmse']:.6f}")
        if va["mse"] < best_val:
            best_val = va["mse"]
            best_state = {k_: v.detach().cpu() for k_, v in model.state_dict().items()}
            best_epoch = ep

        if early_stop_patience > 0 and ep >= early_stop_min_epochs:
            if va["mse"] < (early_stop_metric - early_stop_min_delta):
                early_stop_metric = float(va["mse"])
                early_stop_wait = 0
            else:
                early_stop_wait += 1
                if early_stop_wait >= early_stop_patience:
                    early_stopped = True
                    stopped_epoch = ep
                    print(
                        f"[early-stop] stopped at epoch {ep} "
                        f"(patience={early_stop_patience}, min_delta={early_stop_min_delta:g}, min_epochs={early_stop_min_epochs})."
                    )
                    break

    ckpt = {
        "state_dict": best_state if best_state is not None else model.state_dict(),
        "config": {
            "input_size": f,
            "output_size": k,
            "time_steps": t,
            "horizon": horizon,
            "hidden_size": int(args.hidden_size),
            "num_layers": int(args.num_layers),
            "dropout": float(args.dropout),
            "factor_names": factor_names,
            "feature_cols": feature_cols,
            "include_macro": include_macro,
            "macro_included": bool(macro_included),
            "macro_cols": macro_cols,
            "macro_lag_trading_days": macro_lag_trading_days,
            "macro_lag_source": macro_lag_source,
            "ablation_mode": ablation_mode,
            "ablation_seed": int(ablation_seed),
        },
    }
    torch.save(ckpt, model_path)

    attribution_path_rel: Optional[str] = None
    attribution_split_requested = str(args.attr_split)
    attribution_split_used: Optional[str] = None
    attribution_group_summary: Dict[str, float] = {}
    attribution_enabled = bool(macro_included or args.run_attribution)

    def _load_attr_split(split_name: str) -> Optional[tuple[np.ndarray, np.ndarray]]:
        x_path = seq_dir / f"X_{split_name}.npy"
        y_path = seq_dir / f"y_{split_name}.npy"
        if not x_path.exists() or not y_path.exists():
            return None
        x_arr = np.load(x_path)
        y_arr = np.load(y_path)
        if x_arr is None or y_arr is None:
            return None
        if int(x_arr.shape[0]) <= 0 or int(y_arr.shape[0]) <= 0:
            return None
        return np.asarray(x_arr, dtype=np.float32), np.asarray(y_arr, dtype=np.float32)

    if attribution_enabled:
        attr_payload = _load_attr_split(attribution_split_requested)
        if attr_payload is None:
            if attribution_split_requested == "val":
                fallback = _load_attr_split("test")
                if fallback is not None:
                    print("[warn] Attribution requested on val but val split unavailable/empty; falling back to test.")
                    attribution_split_used = "test"
                    attr_payload = fallback
            # Requested split missing and no fallback.
        else:
            attribution_split_used = attribution_split_requested

        if attr_payload is not None:
            if attribution_split_used is None:
                attribution_split_used = attribution_split_requested
            attr_model = LSTMFactorRegressor(
                input_size=f,
                output_size=k,
                hidden_size=args.hidden_size,
                num_layers=args.num_layers,
                dropout=args.dropout,
            ).to(device)
            attr_model.load_state_dict(ckpt["state_dict"])
            attr_x, attr_y = attr_payload
            imp_df, attribution_group_summary = compute_perm_importance(
                model=attr_model,
                x=attr_x,
                y=attr_y,
                feature_cols=feature_cols,
                factor_cols=factor_names,
                macro_cols=macro_cols,
                repeats=int(args.attr_repeats),
                seed=seed,
                device=device,
            )
            attribution_csv_path = out_dir / "attribution_perm_importance.csv"
            imp_df.to_csv(attribution_csv_path, index=False)
            attribution_path_rel = path_to_project_rel_or_fail(project_root, attribution_csv_path, "attribution_path")
        else:
            print("[warn] Attribution requested/enabled but requested split data is unavailable; skipping attribution output.")

    metrics = {
        "history": history,
        "split_meta": split_meta,
        "ablation_mode": ablation_mode,
        "ablation_seed": int(ablation_seed),
        "risk_model_mode": str(args.risk_model_mode),
        "macro_included": bool(macro_included),
        "factor_cols": factor_names,
        "macro_cols": macro_cols,
        "feature_cols": feature_cols,
        "macro_lag_trading_days": macro_lag_trading_days,
        "macro_lag_source": macro_lag_source,
        "deterministic_mode": bool(deterministic_mode),
        "amp": bool(use_amp),
        "determinism_flags": determinism_flags,
        "attribution_method": "perm_importance_v1" if attribution_path_rel else None,
        "attribution_path": attribution_path_rel,
        "attribution_split_requested": attribution_split_requested,
        "attribution_split_used": attribution_split_used,
        "attribution_repeats": int(args.attr_repeats),
        "attribution_group_summary": attribution_group_summary if attribution_path_rel else {},
        "early_stopping": {
            "enabled": bool(early_stopping_enabled(args)),
            "patience": int(early_stop_patience),
            "min_delta": float(early_stop_min_delta),
            "min_epochs": int(early_stop_min_epochs),
            "early_stopped": bool(early_stopped),
            "stopped_epoch": int(stopped_epoch) if stopped_epoch is not None else None,
            "best_epoch": int(best_epoch) if best_epoch > 0 else None,
        },
        "transform_meta": {
            "path_style": "project_relative_v1",
            "transform_version": transform_meta.get("transform_version"),
            "train_only_fit": bool(transform_meta.get("train_only_fit", False)),
            "scaler_path": path_to_project_rel_or_fail(project_root, seq_dir / "scaler.json", "scaler_path"),
            "include_macro": bool(transform_meta.get("include_macro", include_macro)),
            "factor_cols": transform_meta.get("factor_cols", factor_names),
            "macro_cols": transform_meta.get("macro_cols", macro_cols),
            "feature_cols": transform_meta.get("feature_cols", feature_cols),
            "macro_lag_trading_days": transform_meta.get("macro_lag_trading_days", macro_lag_trading_days),
            "mean": transform_meta.get("mean", []),
            "std": transform_meta.get("std", []),
        },
        "run_meta": {
            "path_style": "project_relative_v1",
            "phase_label": data_meta.get("phase_label"),
            "phase_epoch": data_meta.get("phase_epoch"),
            "universe": args.universe,
            "horizon": horizon,
            "time_steps": time_steps,
            "split_spec_path": path_to_project_rel_or_fail(project_root, resolve_maybe_relative(project_root, args.split_spec), "split_spec_path") if args.split_spec else None,
            "symbols_file_path": symbols_manifest["symbols_file_path"],
            "symbols_file_canonical_path": symbols_manifest.get("symbols_file_canonical_path"),
            "symbols_file_sha1": symbols_manifest["symbols_file_sha1"],
            "symbols_count": symbols_manifest["symbols_count"],
            "source_id": data_meta.get("source_id"),
            "data_version": data_meta.get("data_version"),
            "dataset_revision": data_meta.get("dataset_revision"),
            "hf_commit_hash": data_meta.get("hf_commit_hash"),
            "transform_version": transform_meta.get("transform_version"),
            "train_only_fit": bool(transform_meta.get("train_only_fit", False)),
            "include_macro": include_macro,
            "macro_included": bool(macro_included),
            "factor_cols": factor_names,
            "macro_cols": macro_cols,
            "feature_cols": feature_cols,
            "macro_lag_trading_days": macro_lag_trading_days,
            "macro_lag_source": macro_lag_source,
            "ablation_mode": ablation_mode,
            "ablation_seed": int(ablation_seed),
            "risk_model_mode": str(args.risk_model_mode),
            "panel_fingerprint_sha1": split_meta.get("panel_fingerprint_sha1"),
            "panel_fingerprint": split_meta.get("panel_fingerprint", {}),
            "download_manifest_path": download_meta.get("download_manifest_path"),
            "download_manifest_exists": bool(download_meta.get("download_manifest_exists")),
            "download_manifest_stale": bool(download_meta.get("download_manifest_stale")),
            "download_manifest_age_days": download_meta.get("download_manifest_age_days"),
            "download_manifest_download_time_utc": download_meta.get("download_time_utc"),
            "download_manifest_resolved_revision": download_meta.get("resolved_revision"),
            "download_manifest_source_id": download_meta.get("source_id"),
            "download_manifest_file_count": _normalize_int(download_meta.get("file_count")) or 0,
            "device": str(device),
            "seed": seed,
            "hidden_size": int(args.hidden_size),
            "num_layers": int(args.num_layers),
            "dropout": float(args.dropout),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "batch_size": int(args.batch_size),
            "epochs": epochs,
            "num_workers": num_workers,
            "amp": bool(use_amp),
            "early_stopping_patience": int(early_stop_patience),
            "early_stopping_min_delta": float(early_stop_min_delta),
            "early_stopping_min_epochs": int(early_stop_min_epochs),
            "model_output_suffix": model_output_suffix,
            "early_stopped": bool(early_stopped),
            "stopped_epoch": int(stopped_epoch) if stopped_epoch is not None else None,
            "best_epoch": int(best_epoch) if best_epoch > 0 else None,
            "deterministic_mode": bool(deterministic_mode),
            "determinism_flags": determinism_flags,
            "attribution_method": "perm_importance_v1" if attribution_path_rel else None,
            "attribution_path": attribution_path_rel,
            "attribution_split_requested": attribution_split_requested,
            "attribution_split_used": attribution_split_used,
            "attribution_repeats": int(args.attr_repeats),
            "attribution_group_summary": attribution_group_summary if attribution_path_rel else {},
        },
    }
    train_metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {train_metrics_path}")


if __name__ == "__main__":
    main()
