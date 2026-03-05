#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from universe_utils import path_to_project_rel_or_fail, resolve_maybe_relative


ALLOWED_ABLATION_FLAG_FORMS = {"ablation", "ablation-mode"}
SCENARIO_CHOICES = ["cost", "bl_strength", "both", "custom"]


@dataclass(frozen=True)
class GridPoint:
    scenario: str
    cost_bps: float
    tau: float
    delta: float
    cost_token: str
    tau_token: str
    delta_token: str

    @property
    def grid_point_id(self) -> str:
        return f"c{self.cost_token}_t{self.tau_token}_d{self.delta_token}"


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def stable_json_dumps(x: object) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _float_or_nan(raw: object) -> float:
    if raw is None:
        return float("nan")
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return float("nan")
    try:
        return float(raw)  # type: ignore[arg-type]
    except Exception:
        try:
            return float(str(raw).strip())
        except Exception:
            return float("nan")


def _risk_level_tag(confidence: float) -> str:
    pct = float(confidence) * 100.0
    rounded = round(pct)
    if abs(pct - rounded) < 1e-9:
        return str(int(rounded))
    return f"{pct:.4f}".rstrip("0").rstrip(".").replace(".", "p")


def _risk_portfolio_node(summary: Dict[str, object], portfolio: str) -> Dict[str, object]:
    rd = summary.get("risk_diagnostics", {}) if isinstance(summary, dict) else {}
    if not isinstance(rd, dict):
        return {}
    by_port = rd.get("by_portfolio", {})
    if not isinstance(by_port, dict):
        return {}
    basis = str(rd.get("basis", "net"))
    if basis == "both":
        by_basis = rd.get("by_portfolio_basis", {})
        if isinstance(by_basis, dict):
            p_basis = by_basis.get(portfolio, {})
            if isinstance(p_basis, dict) and "net" in p_basis:
                net_node = p_basis.get("net")
                if isinstance(net_node, dict):
                    return net_node
        node = by_port.get(portfolio, {})
        if not isinstance(node, dict):
            return {}
        legacy_net_node = node.get("net")
        if isinstance(legacy_net_node, dict):
            return legacy_net_node
        return node
    node = by_port.get(portfolio, {})
    return node if isinstance(node, dict) else {}


def _risk_value(summary: Dict[str, object], portfolio: str, metric: str, confidence: float) -> float:
    node = _risk_portfolio_node(summary, portfolio)
    raw = node.get(f"{metric}_{_risk_level_tag(confidence)}") if isinstance(node, dict) else None
    return _float_or_nan(raw)


def _risk_n(summary: Dict[str, object], portfolio: str) -> float:
    node = _risk_portfolio_node(summary, portfolio)
    raw = node.get("n") if isinstance(node, dict) else None
    return _float_or_nan(raw)


def parse_pipe_floats(raw: str, name: str) -> List[float]:
    parts = [p.strip() for p in str(raw).split("|") if p.strip()]
    if not parts:
        raise ValueError(f"{name} must contain at least one numeric value separated by '|'.")
    vals: List[float] = []
    for part in parts:
        v = float(part)
        if not math.isfinite(v):
            raise ValueError(f"{name} contains non-finite value: {part}")
        vals.append(v)
    return vals


def canonical_cost_token(v: float) -> str:
    rounded = round(float(v))
    if abs(float(v) - rounded) < 1e-9:
        return str(int(rounded))
    return f"{float(v):.4f}".rstrip("0").rstrip(".")


def canonical_tau_token(v: float) -> str:
    return f"{float(v):.2f}"


def canonical_delta_token(v: float) -> str:
    return f"{float(v):.1f}"


def canonical_free_token(v: float) -> str:
    s = f"{float(v):.12f}".rstrip("0").rstrip(".")
    return s if s else "0"


def parse_custom_grid(raw: str) -> Tuple[List[float], List[float], List[float]]:
    by_key: Dict[str, str] = {}
    for seg in [s.strip() for s in str(raw).split(";") if s.strip()]:
        if "=" not in seg:
            raise ValueError(f"Invalid --grid segment '{seg}'. Expected key=value.")
        k, v = seg.split("=", 1)
        by_key[k.strip()] = v.strip()

    required = ["cost_bps", "tau", "delta"]
    missing = [k for k in required if k not in by_key]
    if missing:
        raise ValueError(f"--grid missing required keys: {', '.join(missing)}")

    costs = parse_pipe_floats(by_key["cost_bps"], "--grid cost_bps")
    taus = parse_pipe_floats(by_key["tau"], "--grid tau")
    deltas = parse_pipe_floats(by_key["delta"], "--grid delta")
    return costs, taus, deltas


def build_points(args: argparse.Namespace) -> List[GridPoint]:
    points: List[GridPoint] = []

    def add_point(scenario: str, cost: float, tau: float, delta: float) -> None:
        if scenario == "custom":
            cost_token = canonical_free_token(float(cost))
            tau_token = canonical_free_token(float(tau))
            delta_token = canonical_free_token(float(delta))
        else:
            cost_token = canonical_cost_token(float(cost))
            tau_token = canonical_tau_token(float(tau))
            delta_token = canonical_delta_token(float(delta))
        points.append(
            GridPoint(
                scenario=scenario,
                cost_bps=float(cost),
                tau=float(tau),
                delta=float(delta),
                cost_token=cost_token,
                tau_token=tau_token,
                delta_token=delta_token,
            )
        )

    if args.scenario in {"cost", "both"}:
        for cost in parse_pipe_floats(args.cost_grid, "--cost-grid"):
            add_point("cost", cost, 0.05, 2.5)

    if args.scenario in {"bl_strength", "both"}:
        costs = parse_pipe_floats(args.strength_cost_grid, "--strength-cost-grid")
        taus = parse_pipe_floats(args.tau_grid, "--tau-grid")
        deltas = parse_pipe_floats(args.delta_grid, "--delta-grid")
        for cost in costs:
            for tau in taus:
                for delta in deltas:
                    add_point("bl_strength", cost, tau, delta)

    if args.scenario == "custom":
        costs, taus, deltas = parse_custom_grid(args.grid)
        for cost in costs:
            for tau in taus:
                for delta in deltas:
                    add_point("custom", cost, tau, delta)

    dedup: Dict[Tuple[str, str, str], GridPoint] = {}
    for p in points:
        dedup.setdefault((p.cost_token, p.tau_token, p.delta_token), p)

    out = list(dedup.values())
    out.sort(key=lambda p: (p.scenario, float(p.cost_bps), float(p.tau), float(p.delta)))
    return out

def load_json(path: Path, default: object) -> object:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_child_overrides(path: Optional[Path]) -> Dict[str, str]:
    if path is None:
        return {}
    payload = load_json(path, default={})
    if not isinstance(payload, dict):
        raise ValueError("--child-flag-override-json must contain a JSON object.")
    out: Dict[str, str] = {}
    for raw_k, raw_v in payload.items():
        key = str(raw_k)
        if Path(key).name != key:
            raise ValueError(
                f"Invalid child override key '{key}'. Keys must be basenames only "
                "(e.g., train_factor_lstm_mc_dropout.py)."
            )
        val = str(raw_v)
        if val not in ALLOWED_ABLATION_FLAG_FORMS:
            raise ValueError(
                f"Invalid child override value for {key}: {val}. "
                f"Allowed: {sorted(ALLOWED_ABLATION_FLAG_FORMS)}"
            )
        out[key] = val
    return out


def load_child_support_cache(path: Path) -> Dict[str, str]:
    payload = load_json(path, default={})
    if not isinstance(payload, dict):
        return {}
    flags = payload.get("flags") if isinstance(payload.get("flags"), dict) else payload
    if not isinstance(flags, dict):
        return {}
    out: Dict[str, str] = {}
    for k, v in flags.items():
        key = str(k)
        val = str(v)
        if Path(key).name == key and val in ALLOWED_ABLATION_FLAG_FORMS:
            out[key] = val
    return out


def save_child_support_cache(path: Path, flags: Dict[str, str]) -> None:
    write_json(path, {"schema_version": "v1", "flags": dict(sorted(flags.items()))})


def probe_child_ablation_mode_support(child_script: Path, project_root: Path) -> Optional[bool]:
    cmd = [sys.executable, str(child_script), "--help"]
    try:
        p = subprocess.run(cmd, check=False, capture_output=True, text=True, cwd=str(project_root))
    except Exception:
        return None
    help_text = (p.stdout or "") + "\n" + (p.stderr or "")
    return "--ablation-mode" in help_text


def resolve_child_flag_form(
    *,
    child_script: Path,
    overrides: Dict[str, str],
    cache: Dict[str, str],
    dry_run: bool,
    project_root: Path,
    would_probe: List[str],
) -> Tuple[str, str, Dict[str, str]]:
    base = child_script.name
    if base in overrides:
        return overrides[base], "override", cache
    if base in cache:
        return cache[base], "cache", cache
    if dry_run:
        would_probe.append(base)
        return "ablation", "dryrun-default", cache

    supports = probe_child_ablation_mode_support(child_script, project_root)
    if supports is True:
        cache[base] = "ablation-mode"
        return "ablation-mode", "probe", cache
    if supports is False:
        cache[base] = "ablation"
        return "ablation", "probe", cache
    return "ablation", "fallback", cache


def add_ablation_arg(cmd: List[str], flag_form: str, mode: str) -> None:
    if flag_form == "ablation-mode":
        cmd.extend(["--ablation-mode", mode])
    else:
        cmd.extend(["--ablation", mode])


def run_cmd(cmd: List[str], *, dry_run: bool, cwd: Path) -> None:
    print("[cmd] " + " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True, cwd=str(cwd))


def append_train_runtime_flags(
    cmd: List[str],
    *,
    force_train: bool,
    deterministic_mode: bool,
    train_amp: bool,
) -> None:
    if force_train:
        cmd.append("--overwrite")
    if not deterministic_mode:
        cmd.append("--non-deterministic")
    if train_amp:
        cmd.append("--amp")


def run_train_cmd_with_retry(
    *,
    base_cmd: List[str],
    dry_run: bool,
    cwd: Path,
    deterministic_mode: bool,
    train_amp: bool,
    force_train_effective: bool,
) -> None:
    cmd_first = list(base_cmd)
    append_train_runtime_flags(
        cmd_first,
        force_train=force_train_effective,
        deterministic_mode=deterministic_mode,
        train_amp=train_amp,
    )
    try:
        run_cmd(cmd_first, dry_run=dry_run, cwd=cwd)
    except subprocess.CalledProcessError:
        if dry_run or force_train_effective:
            raise
        print("[info] trainer failed without overwrite; retrying once with forced overwrite.")
        cmd_retry = list(base_cmd)
        append_train_runtime_flags(
            cmd_retry,
            force_train=True,
            deterministic_mode=deterministic_mode,
            train_amp=train_amp,
        )
        run_cmd(cmd_retry, dry_run=dry_run, cwd=cwd)


def sequence_output_dir(project_root: Path, universe: str, horizon: int, time_steps: int, ablation_mode: str) -> Path:
    base = project_root / "curated" / universe / "factor_sequences" / f"h{horizon}_ts{time_steps}"
    if ablation_mode == "none":
        return base
    return Path(str(base) + f"__ab_{ablation_mode}")


def model_output_dir(
    project_root: Path,
    universe: str,
    horizon: int,
    time_steps: int,
    ablation_mode: str,
    split_label: str = "split",
) -> Path:
    split_token = _sanitize_suffix_token(split_label, fallback="split")
    base = project_root / "models" / universe / split_token / f"factor_h{horizon}_ts{time_steps}"
    if ablation_mode == "none":
        return base
    return Path(str(base) + f"__ab_{ablation_mode}")


def model_output_suffix_for_seed(seed: int) -> str:
    return f"__seed_{int(seed)}"


def _sanitize_suffix_token(raw: str, *, fallback: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw).strip()).strip("._-")
    return token or fallback


def model_output_suffix_for_seed_with_split(
    seed: int,
    *,
    split_label: str = "split",
    split_spec_hash: str = "",
) -> str:
    label_token = _sanitize_suffix_token(split_label, fallback="split")
    hash_token = _sanitize_suffix_token(str(split_spec_hash)[:8], fallback="hash")
    return f"__sp_{label_token}_{hash_token}__seed_{int(seed)}"


def model_output_dir_for_seed(
    project_root: Path,
    universe: str,
    horizon: int,
    time_steps: int,
    ablation_mode: str,
    seed: int,
    *,
    split_label: str = "split",
    split_spec_hash: str = "",
) -> Path:
    if not str(split_spec_hash).strip() and str(split_label).strip() in {"", "split"}:
        suffix = model_output_suffix_for_seed(seed)
    else:
        suffix = model_output_suffix_for_seed_with_split(
            seed,
            split_label=split_label,
            split_spec_hash=split_spec_hash,
        )
    return Path(str(model_output_dir(project_root, universe, horizon, time_steps, ablation_mode, split_label)) + suffix)


def is_sequence_ready(seq_dir: Path) -> bool:
    required = [
        seq_dir / "split_meta.json",
        seq_dir / "factor_map.json",
        seq_dir / "X_train.npy",
        seq_dir / "y_train.npy",
        seq_dir / "X_val.npy",
        seq_dir / "y_val.npy",
    ]
    return all(p.exists() for p in required)


def sequence_matches_expected_split(seq_dir: Path, split_spec_path: Path, ablation_mode: str) -> Tuple[bool, str]:
    meta = load_json(seq_dir / "split_meta.json", default={})
    spec = load_json(split_spec_path, default={})
    if not isinstance(meta, dict):
        return False, "split_meta_invalid"
    if not isinstance(spec, dict):
        return False, "split_spec_invalid"

    meta_ablation = str(meta.get("ablation_mode", "none"))
    if meta_ablation != str(ablation_mode):
        return False, f"ablation_mode_mismatch(meta={meta_ablation}, expected={ablation_mode})"

    meta_label = meta.get("split_label")
    spec_label = spec.get("split_label")
    if str(meta_label) != str(spec_label):
        return False, f"split_label_mismatch(meta={meta_label}, spec={spec_label})"

    mw = meta.get("windows")
    sw = spec.get("windows")
    if not isinstance(mw, dict) or not isinstance(sw, dict):
        return False, "windows_missing_or_invalid"
    for k in ["train_start", "train_end", "val_start", "val_end", "test_start", "test_end"]:
        if str(mw.get(k)) != str(sw.get(k)):
            return False, f"window_mismatch({k}: meta={mw.get(k)} spec={sw.get(k)})"
    return True, "ok"


def train_signature(
    *,
    seed: int,
    ablation_mode: str,
    split_spec_path: Path,
    symbols_file_path: Path,
    split_spec_hash: str,
    symbols_hash: str,
    sequence_script_hash: str,
    train_script_hash: str,
    args: argparse.Namespace,
    deterministic_mode: bool,
) -> Dict[str, object]:
    return {
        "schema_version": "v1",
        "seed": int(seed),
        "ablation_mode": str(ablation_mode),
        "split_spec": {
            "basename": split_spec_path.name,
            "sha256": split_spec_hash,
        },
        "symbols_file": {
            "basename": symbols_file_path.name,
            "sha256": symbols_hash,
        },
        "scripts": {
            "sequence_factor_lstm_sha256": sequence_script_hash,
            "train_factor_lstm_mc_dropout_sha256": train_script_hash,
        },
        "train_hparams": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "dropout": float(args.dropout),
            "learning_rate": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "hidden_size": int(args.hidden_size),
            "num_layers": int(args.num_layers),
            "early_stopping_patience": int(args.early_stopping_patience),
            "early_stopping_min_delta": float(args.early_stopping_min_delta),
            "early_stopping_min_epochs": int(args.early_stopping_min_epochs),
            "train_amp": bool(args.train_amp),
            "train_non_deterministic": bool(not deterministic_mode),
        },
    }


def signature_key(sig: Dict[str, object]) -> str:
    return sha256_bytes(stable_json_dumps(sig).encode("utf-8"))


def load_train_cache(path: Path) -> Dict[str, object]:
    payload = load_json(path, default={"schema_version": "v1", "entries": {}})
    if not isinstance(payload, dict):
        return {"schema_version": "v1", "entries": {}}
    entries = payload.get("entries")
    if not isinstance(entries, dict):
        payload["entries"] = {}
    payload.setdefault("schema_version", "v1")
    return payload


def save_train_cache(path: Path, payload: Dict[str, object]) -> None:
    write_json(path, payload)


def ensure_cached_artifacts(
    *,
    run_root: Path,
    seed: int,
    sig_key: str,
    source_model: Path,
    source_metrics: Path,
) -> Dict[str, object]:
    if not source_model.exists():
        raise FileNotFoundError(f"Missing trained model after train command: {source_model}")
    if not source_metrics.exists():
        raise FileNotFoundError(f"Missing train metrics after train command: {source_metrics}")

    seed_dir = run_root / "cache" / f"train_seed_{int(seed)}"
    if seed_dir.exists():
        shutil.rmtree(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)

    model_dst = seed_dir / "lstm_mc_dropout.pt"
    metrics_dst = seed_dir / "train_metrics.json"
    shutil.copy2(source_model, model_dst)
    shutil.copy2(source_metrics, metrics_dst)
    model_hash = sha256_file(model_dst)

    return {
        "seed": int(seed),
        "signature_key": sig_key,
        "model_path": str(model_dst),
        "train_metrics_path": str(metrics_dst),
        "model_sha256": model_hash,
        "created_utc": utc_now_iso(),
    }


def read_summary(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_metrics_from_summary(summary: Dict[str, object]) -> Dict[str, float]:
    net = summary.get("net", {}) if isinstance(summary, dict) else {}
    net_bl = _float_or_nan(((net.get("bl", {}) or {}).get("ann_sharpe") if isinstance(net, dict) else None))
    net_mkt = _float_or_nan(((net.get("mkt", {}) or {}).get("ann_sharpe") if isinstance(net, dict) else None))
    avg_turnover_bl = _float_or_nan(summary.get("avg_turnover_bl"))
    bl_es_95 = _risk_value(summary, "bl", "es", 0.95)
    bl_es_99 = _risk_value(summary, "bl", "es", 0.99)
    mkt_es_95 = _risk_value(summary, "mkt", "es", 0.95)
    mkt_es_99 = _risk_value(summary, "mkt", "es", 0.99)
    return {
        "net_bl_ann_sharpe": net_bl,
        "net_mkt_ann_sharpe": net_mkt,
        "delta_bl_mkt": net_bl - net_mkt if math.isfinite(net_bl) and math.isfinite(net_mkt) else float("nan"),
        "avg_turnover_bl": avg_turnover_bl,
        "bl_es_95": bl_es_95,
        "bl_es_99": bl_es_99,
        "mkt_es_95": mkt_es_95,
        "mkt_es_99": mkt_es_99,
        "bl_risk_n": _risk_n(summary, "bl"),
        "mkt_risk_n": _risk_n(summary, "mkt"),
    }


def aggregate_rows(rows: List[Dict[str, object]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        return pd.DataFrame()

    group_cols = ["scenario", "grid_point_id", "split", "cost_bps", "tau", "delta"]
    metric_cols = [
        "net_bl_ann_sharpe",
        "net_mkt_ann_sharpe",
        "delta_bl_mkt",
        "avg_turnover_bl",
        "bl_es_95",
        "bl_es_99",
        "mkt_es_95",
        "mkt_es_99",
        "bl_risk_n",
        "mkt_risk_n",
    ]

    grouped = ok.groupby(group_cols, dropna=False)
    out_rows: List[Dict[str, object]] = []
    for keys, grp in grouped:
        row: Dict[str, object] = {k: v for k, v in zip(group_cols, keys)}
        row["n_success"] = int(grp.shape[0])
        for metric in metric_cols:
            series = pd.to_numeric(grp[metric], errors="coerce")
            row[f"{metric}_mean"] = float(series.mean()) if series.notna().any() else float("nan")
            row[f"{metric}_std"] = float(series.std(ddof=1)) if series.notna().sum() >= 2 else 0.0
        out_rows.append(row)

    out = pd.DataFrame(out_rows)
    out.sort_values(["split", "scenario", "cost_bps", "tau", "delta"], inplace=True)
    out.reset_index(drop=True, inplace=True)
    return out


def build_ranking(agg: pd.DataFrame, *, split_screen: str, warn_notes: List[str]) -> pd.DataFrame:
    if agg.empty:
        return pd.DataFrame()
    val = agg[agg["split"] == split_screen].copy()
    if val.empty:
        return pd.DataFrame()

    if val["bl_es_95_mean"].isna().any() or val["bl_es_99_mean"].isna().any():
        warn_notes.append("ranking_null_es_promoted_to_inf")

    val["_sharpe"] = pd.to_numeric(val["net_bl_ann_sharpe_mean"], errors="coerce").fillna(float("-inf"))
    val["_es95"] = pd.to_numeric(val["bl_es_95_mean"], errors="coerce").fillna(float("inf"))
    val["_es99"] = pd.to_numeric(val["bl_es_99_mean"], errors="coerce").fillna(float("inf"))
    val["_turn"] = pd.to_numeric(val["avg_turnover_bl_mean"], errors="coerce").fillna(float("inf"))
    val.sort_values(
        ["_sharpe", "_es95", "_es99", "_turn", "scenario", "grid_point_id"],
        ascending=[False, True, True, True, True, True],
        inplace=True,
        kind="mergesort",
    )
    val["rank"] = range(1, len(val) + 1)
    val.drop(columns=["_sharpe", "_es95", "_es99", "_turn"], inplace=True)
    return val


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run control sweeps with train-once-per-seed and backtest grid reuse.")
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--universe", type=str, required=True)
    p.add_argument("--symbols-file", type=str, required=True)
    p.add_argument("--split-spec", type=str, required=True)
    p.add_argument("--horizon", type=int, default=21)
    p.add_argument("--time-steps", type=int, default=63)
    p.add_argument("--ablation-mode", type=str, default="factors_plus_macro")
    p.add_argument("--ablation-seed", type=int, default=123)

    p.add_argument("--seed-base", type=int, default=123)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--split-screen", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--split-confirm", type=str, default="test", choices=["train", "val", "test"])

    p.add_argument("--scenario", type=str, default="both", choices=SCENARIO_CHOICES)
    p.add_argument("--cost-grid", type=str, default="0|5|10|25|50")
    p.add_argument("--tau-grid", type=str, default="0.01|0.05|0.10")
    p.add_argument("--delta-grid", type=str, default="1.5|2.5|4.0")
    p.add_argument("--strength-cost-grid", type=str, default="10|50")
    p.add_argument("--grid", type=str, default="")

    p.add_argument("--confirm-top-k", type=int, default=5)
    p.add_argument("--confirm-seed", type=int, default=None)
    p.add_argument("--confirm-use-screen-model", action="store_true")

    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--train-amp", action="store_true")
    p.add_argument("--train-non-deterministic", action="store_true")
    p.add_argument("--early-stopping-patience", type=int, default=0)
    p.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    p.add_argument("--early-stopping-min-epochs", type=int, default=0)

    p.add_argument("--mc-samples", type=int, default=200)
    p.add_argument("--lookback", type=int, default=252)
    p.add_argument("--sigma-shrinkage", type=str, default="oas", choices=["none", "oas", "ledoitwolf"])
    p.add_argument("--risk-model", type=str, default="asset", choices=["asset", "factor"])

    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--tag", type=str, default="ablation_controls")
    p.add_argument("--max-grid-points", type=int, default=100)
    p.add_argument("--max-runs", type=int, default=500)
    p.add_argument("--child-flag-override-json", type=str, default=None)
    p.add_argument("--force-sequence", action="store_true")
    p.add_argument("--force-train", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.scenario == "custom" and not str(args.grid).strip():
        raise ValueError("--scenario custom requires --grid.")
    if args.scenario != "custom" and str(args.grid).strip():
        raise ValueError("--grid is only allowed when --scenario custom.")
    if int(args.repeats) <= 0:
        raise ValueError("--repeats must be > 0")
    if int(args.confirm_top_k) <= 0:
        raise ValueError("--confirm-top-k must be > 0")

    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()
    results_root = resolve_maybe_relative(project_root, args.results_dir)
    split_spec_path = resolve_maybe_relative(project_root, args.split_spec)
    symbols_file_path = resolve_maybe_relative(project_root, args.symbols_file)

    date_tag = datetime.now().strftime("%Y-%m-%d")
    run_root = results_root / date_tag / str(args.tag)
    dated_tag = f"{date_tag}/{args.tag}"

    if run_root.exists() and any(run_root.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Run output already exists: {run_root}. Use --overwrite to replace.")
    if run_root.exists() and args.overwrite and not args.dry_run:
        shutil.rmtree(run_root)

    points = build_points(args)
    n_points = len(points)
    if n_points == 0:
        raise RuntimeError("No grid points resolved.")
    if n_points > int(args.max_grid_points):
        raise RuntimeError(f"Grid point count {n_points} exceeds --max-grid-points {args.max_grid_points}.")

    confirm_runs = int(args.confirm_top_k)
    total_runs = (n_points * int(args.repeats)) + confirm_runs
    if total_runs > int(args.max_runs):
        raise RuntimeError(
            f"Projected total runs {total_runs} exceeds --max-runs {args.max_runs}. "
            "Adjust grids/repeats/top-k or raise --max-runs intentionally."
        )
    if args.dry_run:
        print(f"[dry-run] n_points={n_points} repeats={args.repeats} confirm_runs={confirm_runs} total_runs={total_runs}")

    if not args.dry_run:
        run_root.mkdir(parents=True, exist_ok=True)

    child_scripts = {
        "sequence": project_root / "src" / "sequence_factor_lstm.py",
        "train": project_root / "src" / "train_factor_lstm_mc_dropout.py",
        "backtest": project_root / "src" / "backtest_bl_factor_monthly.py",
    }

    child_support_path = run_root / "child_flag_support.json"
    child_cache = load_child_support_cache(child_support_path)
    child_overrides = load_child_overrides(
        resolve_maybe_relative(project_root, args.child_flag_override_json) if args.child_flag_override_json else None
    )

    child_flag_forms: Dict[str, str] = {}
    child_flag_sources: Dict[str, str] = {}
    would_probe: List[str] = []
    for name, child in child_scripts.items():
        form, source, child_cache = resolve_child_flag_form(
            child_script=child,
            overrides=child_overrides,
            cache=child_cache,
            dry_run=bool(args.dry_run),
            project_root=project_root,
            would_probe=would_probe,
        )
        child_flag_forms[name] = form
        child_flag_sources[name] = source

    if args.dry_run and would_probe:
        print("[dry-run] would probe child --help support for: " + ", ".join(sorted(set(would_probe))))
    if not args.dry_run:
        save_child_support_cache(child_support_path, child_cache)

    split_spec_hash = sha256_file(split_spec_path)
    symbols_hash = sha256_file(symbols_file_path)
    sequence_script_hash = sha256_file(child_scripts["sequence"])
    train_script_hash = sha256_file(child_scripts["train"])
    split_spec_obj = load_json(split_spec_path, default={})
    split_label = split_spec_path.stem
    if isinstance(split_spec_obj, dict):
        raw_split_label = split_spec_obj.get("split_label")
        if raw_split_label is not None:
            split_label = str(raw_split_label)

    train_cache_path = run_root / "train_cache.json"
    train_cache = load_train_cache(train_cache_path)
    entries = train_cache.get("entries")
    if not isinstance(entries, dict):
        entries = {}
        train_cache["entries"] = entries

    seq_dir = sequence_output_dir(project_root, str(args.universe), int(args.horizon), int(args.time_steps), str(args.ablation_mode))
    sequence_state: Dict[str, object] = {
        "force_train_due_sequence_mismatch": False,
        "sequence_rebuild_reason": "",
    }

    def ensure_sequence() -> None:
        existing_ready = is_sequence_ready(seq_dir)
        need_build = bool(args.force_sequence) or (not existing_ready)
        rebuild_reason = ""
        if not need_build and existing_ready:
            matches, reason = sequence_matches_expected_split(
                seq_dir=seq_dir,
                split_spec_path=split_spec_path,
                ablation_mode=str(args.ablation_mode),
            )
            if not matches:
                need_build = True
                rebuild_reason = reason
        if not need_build:
            return
        if rebuild_reason:
            print(f"[info] sequence rebuild required: {rebuild_reason}")
            sequence_state["sequence_rebuild_reason"] = rebuild_reason
            sequence_state["force_train_due_sequence_mismatch"] = True
        cmd: List[str] = [
            sys.executable,
            str(child_scripts["sequence"]),
            "--project-root",
            str(project_root),
            "--universe",
            str(args.universe),
            "--symbols-file",
            str(args.symbols_file),
            "--horizon",
            str(args.horizon),
            "--time-steps",
            str(args.time_steps),
            "--split-spec",
            path_to_project_rel_or_fail(project_root, split_spec_path, "split_spec"),
            "--ablation-seed",
            str(args.ablation_seed),
        ]
        add_ablation_arg(cmd, child_flag_forms["sequence"], str(args.ablation_mode))
        if existing_ready or args.overwrite or args.force_sequence:
            cmd.append("--overwrite")
        run_cmd(cmd, dry_run=bool(args.dry_run), cwd=project_root)

    def get_or_train_model(seed: int, deterministic_mode: bool) -> Dict[str, object]:
        force_train_effective = bool(args.force_train) or bool(sequence_state.get("force_train_due_sequence_mismatch", False))
        sig = train_signature(
            seed=int(seed),
            ablation_mode=str(args.ablation_mode),
            split_spec_path=split_spec_path,
            symbols_file_path=symbols_file_path,
            split_spec_hash=split_spec_hash,
            symbols_hash=symbols_hash,
            sequence_script_hash=sequence_script_hash,
            train_script_hash=train_script_hash,
            args=args,
            deterministic_mode=deterministic_mode,
        )
        sig_key = signature_key(sig)
        cached = entries.get(sig_key)
        if cached and not force_train_effective and isinstance(cached, dict):
            model_path = Path(str(cached.get("model_path", "")))
            metrics_path = Path(str(cached.get("train_metrics_path", "")))
            model_hash = str(cached.get("model_sha256", ""))
            if model_path.exists() and metrics_path.exists() and model_hash and sha256_file(model_path) == model_hash:
                return dict(cached)

        cmd: List[str] = [
            sys.executable,
            str(child_scripts["train"]),
            "--project-root",
            str(project_root),
            "--universe",
            str(args.universe),
            "--symbols-file",
            str(args.symbols_file),
            "--horizon",
            str(args.horizon),
            "--time-steps",
            str(args.time_steps),
            "--split-spec",
            path_to_project_rel_or_fail(project_root, split_spec_path, "split_spec"),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--lr",
            str(args.lr),
            "--weight-decay",
            str(args.weight_decay),
            "--hidden-size",
            str(args.hidden_size),
            "--num-layers",
            str(args.num_layers),
            "--dropout",
            str(args.dropout),
            "--early-stopping-patience",
            str(args.early_stopping_patience),
            "--early-stopping-min-delta",
            str(args.early_stopping_min_delta),
            "--early-stopping-min-epochs",
            str(args.early_stopping_min_epochs),
            "--seed",
            str(seed),
            "--model-output-suffix",
            model_output_suffix_for_seed_with_split(
                seed,
                split_label=split_label,
                split_spec_hash=split_spec_hash,
            ),
            "--ablation-seed",
            str(args.ablation_seed),
            "--risk-model-mode",
            str(args.risk_model),
            "--num-workers",
            str(int(args.num_workers)),
        ]
        add_ablation_arg(cmd, child_flag_forms["train"], str(args.ablation_mode))
        run_train_cmd_with_retry(
            base_cmd=cmd,
            dry_run=bool(args.dry_run),
            cwd=project_root,
            deterministic_mode=bool(deterministic_mode),
            train_amp=bool(args.train_amp),
            force_train_effective=force_train_effective,
        )

        if args.dry_run:
            fake_model = run_root / "cache" / f"train_seed_{seed}" / "lstm_mc_dropout.pt"
            fake_metrics = run_root / "cache" / f"train_seed_{seed}" / "train_metrics.json"
            return {
                "seed": int(seed),
                "signature_key": sig_key,
                "model_path": str(fake_model),
                "train_metrics_path": str(fake_metrics),
                "model_sha256": "dry-run",
                "signature": sig,
            }

        src_dir = model_output_dir_for_seed(
            project_root,
            str(args.universe),
            int(args.horizon),
            int(args.time_steps),
            str(args.ablation_mode),
            seed,
            split_label=split_label,
            split_spec_hash=split_spec_hash,
        )
        model_src = src_dir / "lstm_mc_dropout.pt"
        metrics_src = src_dir / "train_metrics.json"
        cached_entry = ensure_cached_artifacts(
            run_root=run_root,
            seed=int(seed),
            sig_key=sig_key,
            source_model=model_src,
            source_metrics=metrics_src,
        )
        cached_entry["signature"] = sig
        entries[sig_key] = cached_entry
        train_cache["entries"] = entries
        save_train_cache(train_cache_path, train_cache)
        return cached_entry

    def run_one_backtest(point: GridPoint, *, seed: int, split: str, model_entry: Dict[str, object], phase: str) -> Dict[str, object]:
        run_tag = f"{dated_tag}/{phase}/{point.scenario}/{point.grid_point_id}/seed{int(seed)}"
        cmd: List[str] = [
            sys.executable,
            str(child_scripts["backtest"]),
            "--project-root",
            str(project_root),
            "--universe",
            str(args.universe),
            "--symbols-file",
            str(args.symbols_file),
            "--horizon",
            str(args.horizon),
            "--time-steps",
            str(args.time_steps),
            "--split",
            str(split),
            "--split-spec",
            path_to_project_rel_or_fail(project_root, split_spec_path, "split_spec"),
            "--mc-samples",
            str(args.mc_samples),
            "--lookback",
            str(args.lookback),
            "--sigma-shrinkage",
            str(args.sigma_shrinkage),
            "--risk-model",
            str(args.risk_model),
            "--tau",
            str(point.tau),
            "--delta",
            str(point.delta),
            "--cost-bps",
            str(point.cost_bps),
            "--seed",
            str(seed),
            "--run-tag",
            run_tag,
            "--results-dir",
            path_to_project_rel_or_fail(project_root, results_root, "results_dir"),
            "--risk-metrics-basis",
            "net",
            "--risk-metrics-levels",
            "0.95,0.99",
            "--risk-metrics-min-samples",
            "24",
            "--model-path",
            str(model_entry["model_path"]),
            "--train-metrics-path",
            str(model_entry["train_metrics_path"]),
        ]
        add_ablation_arg(cmd, child_flag_forms["backtest"], str(args.ablation_mode))
        run_cmd(cmd, dry_run=bool(args.dry_run), cwd=project_root)

        row: Dict[str, object] = {
            "runner_tag": str(args.tag),
            "scenario": point.scenario,
            "grid_point_id": point.grid_point_id,
            "split": split,
            "seed": int(seed),
            "cost_bps": float(point.cost_bps),
            "tau": float(point.tau),
            "delta": float(point.delta),
            "status": "ok",
            "error_type": "",
            "error_msg_short": "",
            "model_seed": int(model_entry.get("seed", seed)),
            "model_path": str(model_entry.get("model_path", "")),
            "model_sha256": str(model_entry.get("model_sha256", "")),
            "ablation_mode": str(args.ablation_mode),
            "ablation_flag_sequence": child_flag_forms["sequence"],
            "ablation_flag_train": child_flag_forms["train"],
            "ablation_flag_backtest": child_flag_forms["backtest"],
            "support_source_sequence": child_flag_sources["sequence"],
            "support_source_train": child_flag_sources["train"],
            "support_source_backtest": child_flag_sources["backtest"],
        }
        if args.dry_run:
            return row
        summary = read_summary(results_root / run_tag / "summary.json")
        row.update(extract_metrics_from_summary(summary))
        return row

    ensure_sequence()
    if bool(sequence_state.get("force_train_due_sequence_mismatch", False)) and not bool(args.force_train):
        reason = str(sequence_state.get("sequence_rebuild_reason", "split_mismatch"))
        print(f"[info] forcing trainer overwrite due sequence rebuild mismatch: {reason}")
    all_rows: List[Dict[str, object]] = []
    failed_seed_reasons: Dict[int, str] = {}

    for i in range(int(args.repeats)):
        seed_i = int(args.seed_base) + int(i)
        try:
            model_entry = get_or_train_model(seed_i, deterministic_mode=not bool(args.train_non_deterministic))
        except Exception as exc:
            failed_seed_reasons[seed_i] = f"{type(exc).__name__}: {str(exc)}"
            for point in points:
                all_rows.append(
                    {
                        "runner_tag": str(args.tag),
                        "scenario": point.scenario,
                        "grid_point_id": point.grid_point_id,
                        "split": str(args.split_screen),
                        "seed": seed_i,
                        "cost_bps": float(point.cost_bps),
                        "tau": float(point.tau),
                        "delta": float(point.delta),
                        "status": "fail",
                        "error_type": type(exc).__name__,
                        "error_msg_short": str(exc)[:500],
                        "model_seed": seed_i,
                        "model_path": "",
                        "model_sha256": "",
                        "ablation_mode": str(args.ablation_mode),
                    }
                )
            continue

        for point in points:
            try:
                all_rows.append(run_one_backtest(point, seed=seed_i, split=str(args.split_screen), model_entry=model_entry, phase="screen"))
            except Exception as exc:
                all_rows.append(
                    {
                        "runner_tag": str(args.tag),
                        "scenario": point.scenario,
                        "grid_point_id": point.grid_point_id,
                        "split": str(args.split_screen),
                        "seed": seed_i,
                        "cost_bps": float(point.cost_bps),
                        "tau": float(point.tau),
                        "delta": float(point.delta),
                        "status": "fail",
                        "error_type": type(exc).__name__,
                        "error_msg_short": str(exc)[:500],
                        "model_seed": int(model_entry.get("seed", seed_i)),
                        "model_path": str(model_entry.get("model_path", "")),
                        "model_sha256": str(model_entry.get("model_sha256", "")),
                        "ablation_mode": str(args.ablation_mode),
                    }
                )

    warn_notes: List[str] = []
    ranking_df = pd.DataFrame()
    if args.dry_run:
        print("[dry-run] no files written.")
    else:
        pd.DataFrame(all_rows).to_csv(run_root / "control_runs_long.csv", index=False)
        summary_df = aggregate_rows(all_rows)
        if summary_df.empty:
            pd.DataFrame(columns=["scenario", "grid_point_id", "split"]).to_csv(run_root / "control_summary.csv", index=False)
        else:
            summary_df.to_csv(run_root / "control_summary.csv", index=False)
        ranking_df = build_ranking(summary_df, split_screen=str(args.split_screen), warn_notes=warn_notes)
        if ranking_df.empty:
            pd.DataFrame(columns=["rank", "scenario", "grid_point_id"]).to_csv(run_root / "control_ranking.csv", index=False)
        else:
            ranking_df.to_csv(run_root / "control_ranking.csv", index=False)

    confirm_rows: List[Dict[str, object]] = []
    if not args.dry_run and not ranking_df.empty:
        topk = ranking_df.head(int(args.confirm_top_k)).copy()
        confirm_seed = int(args.seed_base) if args.confirm_seed is None else int(args.confirm_seed)
        if args.confirm_use_screen_model:
            confirm_model = get_or_train_model(confirm_seed, deterministic_mode=not bool(args.train_non_deterministic))
        else:
            confirm_model = get_or_train_model(confirm_seed, deterministic_mode=True)

        lookup = {p.grid_point_id: p for p in points}
        for _, r in topk.iterrows():
            point = lookup.get(str(r["grid_point_id"]))
            if point is None:
                continue
            try:
                row = run_one_backtest(
                    point,
                    seed=confirm_seed,
                    split=str(args.split_confirm),
                    model_entry=confirm_model,
                    phase="confirm",
                )
                confirm_rows.append(row)
                all_rows.append(row)
            except Exception as exc:
                fail_row = {
                    "runner_tag": str(args.tag),
                    "scenario": point.scenario,
                    "grid_point_id": point.grid_point_id,
                    "split": str(args.split_confirm),
                    "seed": confirm_seed,
                    "cost_bps": float(point.cost_bps),
                    "tau": float(point.tau),
                    "delta": float(point.delta),
                    "status": "fail",
                    "error_type": type(exc).__name__,
                    "error_msg_short": str(exc)[:500],
                    "model_seed": int(confirm_model.get("seed", confirm_seed)),
                    "model_path": str(confirm_model.get("model_path", "")),
                    "model_sha256": str(confirm_model.get("model_sha256", "")),
                    "ablation_mode": str(args.ablation_mode),
                }
                confirm_rows.append(fail_row)
                all_rows.append(fail_row)

        pd.DataFrame(confirm_rows).to_csv(run_root / "control_confirm_test_topk.csv", index=False)
        pd.DataFrame(all_rows).to_csv(run_root / "control_runs_long.csv", index=False)
        aggregate_rows(all_rows).to_csv(run_root / "control_summary.csv", index=False)

    runner_meta = {
        "schema_version": "v1",
        "created_utc": utc_now_iso(),
        "project_root": str(project_root),
        "results_root": str(results_root),
        "run_root": str(run_root),
        "tag": str(args.tag),
        "scenario": str(args.scenario),
        "ablation_mode": str(args.ablation_mode),
        "model_output_suffix_pattern": "__sp_<split_label>_<split_hash8>__seed_<seed>",
        "repeats": int(args.repeats),
        "confirm_top_k": int(args.confirm_top_k),
        "confirm_seed": int(args.seed_base) if args.confirm_seed is None else int(args.confirm_seed),
        "confirm_use_screen_model": bool(args.confirm_use_screen_model),
        "n_points": int(n_points),
        "confirm_runs": int(confirm_runs),
        "total_runs": int(total_runs),
        "warnings": warn_notes,
        "failed_seed_reasons": {str(k): v for k, v in failed_seed_reasons.items()},
        "child_flags": {
            "forms": child_flag_forms,
            "sources": child_flag_sources,
        },
    }
    if not args.dry_run:
        write_json(run_root / "runner_meta.json", runner_meta)
        print(f"[saved] {run_root / 'control_runs_long.csv'}")
        print(f"[saved] {run_root / 'control_summary.csv'}")
        print(f"[saved] {run_root / 'control_ranking.csv'}")
        if (run_root / "control_confirm_test_topk.csv").exists():
            print(f"[saved] {run_root / 'control_confirm_test_topk.csv'}")
    print(f"[done] grid_points={n_points} repeats={args.repeats} confirm_runs={confirm_runs} total_runs={total_runs}")


if __name__ == "__main__":
    main()
