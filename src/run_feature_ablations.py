#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from universe_utils import path_to_project_rel_or_fail, resolve_maybe_relative

ABLATION_MODES = [
    "factors_only",
    "factors_plus_macro",
    "macro_only",
    "factors_plus_shuffled_macro",
]


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def sequence_output_dir(project_root: Path, universe: str, horizon: int, time_steps: int, mode: str) -> Path:
    base = project_root / "curated" / universe / "factor_sequences" / f"h{horizon}_ts{time_steps}"
    if mode == "none":
        return base
    return Path(str(base) + f"__ab_{mode}")


def mode_run_dir(results_root: Path, tag: str, mode: str) -> Path:
    return results_root / str(tag) / str(mode)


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
        # Backward compatibility for older nested-by-basis shape under by_portfolio.
        net_node = node.get("net", None)
        if isinstance(net_node, dict):
            return net_node
        return node

    node = by_port.get(portfolio, {})
    return node if isinstance(node, dict) else {}


def _risk_levels_warning(summary: Dict[str, object], expected_levels: tuple[float, ...] = (0.95, 0.99)) -> str | None:
    rd = summary.get("risk_diagnostics", {}) if isinstance(summary, dict) else {}
    if not isinstance(rd, dict):
        return None
    raw_levels = rd.get("levels")
    if not isinstance(raw_levels, list):
        return None

    parsed_levels: List[float] = []
    for lvl in raw_levels:
        try:
            parsed_levels.append(float(lvl))
        except Exception:
            continue
    if not parsed_levels:
        return None

    actual = {round(float(v), 8) for v in parsed_levels}
    missing = [v for v in expected_levels if round(float(v), 8) not in actual]
    if not missing:
        return None

    levels_txt = ",".join(f"{v:g}" for v in parsed_levels)
    missing_txt = ",".join(f"{v:g}" for v in missing)
    return (
        f"risk_diagnostics.levels=[{levels_txt}] missing default levels [{missing_txt}]; "
        "95/99 columns may be NaN."
    )


def _to_float_or_nan(raw: object) -> float:
    if raw is None:
        return float("nan")
    if isinstance(raw, Real):
        return float(raw)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return float("nan")
    try:
        return float(str(raw).strip())
    except Exception:
        return float("nan")


def _risk_value_from_summary(summary: Dict[str, object], portfolio: str, metric: str, confidence: float) -> float:
    node = _risk_portfolio_node(summary, portfolio)
    tag = _risk_level_tag(confidence)
    raw = node.get(f"{metric}_{tag}") if isinstance(node, dict) else None
    return _to_float_or_nan(raw)


def _risk_n_from_summary(summary: Dict[str, object], portfolio: str) -> float:
    node = _risk_portfolio_node(summary, portfolio)
    raw = node.get("n") if isinstance(node, dict) else None
    return _to_float_or_nan(raw)


def _win_rate_from_summary_or_monthly(summary: Dict[str, object], monthly: pd.DataFrame | None, key: str, monthly_col: str) -> float:
    win_rates = summary.get("win_rates", {}) if isinstance(summary, dict) else {}
    if isinstance(win_rates, dict) and key in win_rates:
        resolved = _to_float_or_nan(win_rates.get(key))
        if pd.notna(resolved):
            return resolved
    if monthly is not None and monthly_col in monthly.columns and not monthly.empty:
        return float(pd.to_numeric(monthly[monthly_col], errors="coerce").mean())
    return float("nan")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run comparable 4-mode feature ablations (sequence -> train -> backtest).")
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--universe", type=str, required=True)
    p.add_argument("--symbols-file", type=str, required=True)
    p.add_argument("--horizon", type=int, default=21)
    p.add_argument("--time-steps", type=int, default=63)
    p.add_argument("--split-spec", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--factor-set", type=str, default="px5")
    p.add_argument("--macro-cols", type=str, default=None)
    p.add_argument("--ablation-seed", type=int, default=123)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--early-stopping-patience", type=int, default=0)
    p.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    p.add_argument("--early-stopping-min-epochs", type=int, default=0)
    p.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Pass through to trainer DataLoader. If omitted, trainer default is used.",
    )
    p.add_argument(
        "--train-non-deterministic",
        action="store_true",
        help="Pass --non-deterministic to trainer for speed exploration.",
    )
    p.add_argument(
        "--train-amp",
        action="store_true",
        help="Pass --amp to trainer for mixed-precision speed path on CUDA.",
    )
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--mc-samples", type=int, default=200)
    p.add_argument("--lookback", type=int, default=252)
    p.add_argument("--sigma-shrinkage", type=str, default="oas", choices=["none", "oas", "ledoitwolf"])
    p.add_argument("--risk-model", type=str, default="asset", choices=["asset", "factor"])
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--delta", type=float, default=2.5)
    p.add_argument("--cost-bps", type=float, default=50.0)
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--tag", type=str, default="ablation_feature_matrix")
    p.add_argument("--overwrite", action="store_true", help="Allow replacing existing per-mode outputs and summary matrix.")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def run_cmd(cmd: List[str], dry_run: bool, cwd: Path) -> None:
    print("[cmd] " + " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True, cwd=str(cwd))


def main() -> None:
    args = parse_args()
    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()
    split_spec_path = resolve_maybe_relative(project_root, args.split_spec)
    results_root = resolve_maybe_relative(project_root, args.results_dir)
    date_tag = datetime.now().strftime("%Y-%m-%d")
    dated_tag = f"{date_tag}/{args.tag}"
    matrix_root = results_root / date_tag / str(args.tag)
    out_csv = matrix_root / "ablation_summary.csv"
    if not args.dry_run:
        matrix_root.mkdir(parents=True, exist_ok=True)
    if out_csv.exists() and not args.overwrite:
        raise RuntimeError(
            f"Ablation summary already exists: {out_csv}\n"
            "Refusing to overwrite without --overwrite."
        )

    rows: List[Dict[str, object]] = []
    for mode in ABLATION_MODES:
        print(f"\n[mode] {mode}")
        run_dir = mode_run_dir(results_root, dated_tag, mode)
        run_dir_has_outputs = run_dir.exists() and any(run_dir.iterdir())
        if run_dir_has_outputs and not args.overwrite:
            raise RuntimeError(
                f"Ablation mode output already exists: {run_dir}\n"
                "Refusing to overwrite without --overwrite."
            )
        if run_dir_has_outputs and args.overwrite and not args.dry_run:
            try:
                shutil.rmtree(run_dir)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to clear existing ablation mode output before overwrite: {run_dir}. "
                    f"Reason: {exc}"
                ) from exc
            if run_dir.exists():
                raise RuntimeError(
                    f"Failed to clear existing ablation mode output before overwrite: {run_dir}. "
                    "Directory still exists after cleanup."
                )
        seq_cmd = [
            sys.executable,
            str(project_root / "src" / "sequence_factor_lstm.py"),
            "--project-root",
            str(project_root),
            "--universe",
            str(args.universe),
            "--symbols-file",
            str(args.symbols_file),
            "--factor-set",
            str(args.factor_set),
            "--horizon",
            str(args.horizon),
            "--time-steps",
            str(args.time_steps),
            "--split-spec",
            path_to_project_rel_or_fail(project_root, split_spec_path, "split_spec"),
            "--ablation",
            str(mode),
            "--ablation-seed",
            str(args.ablation_seed),
        ]
        if args.macro_cols:
            seq_cmd += ["--macro-cols", str(args.macro_cols)]
        if args.overwrite:
            seq_cmd += ["--overwrite"]
        run_cmd(seq_cmd, dry_run=bool(args.dry_run), cwd=project_root)

        train_cmd = [
            sys.executable,
            str(project_root / "src" / "train_factor_lstm_mc_dropout.py"),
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
            "--dropout",
            str(args.dropout),
            "--early-stopping-patience",
            str(args.early_stopping_patience),
            "--early-stopping-min-delta",
            str(args.early_stopping_min_delta),
            "--early-stopping-min-epochs",
            str(args.early_stopping_min_epochs),
            "--seed",
            str(args.seed),
            "--ablation",
            str(mode),
            "--ablation-seed",
            str(args.ablation_seed),
            "--risk-model-mode",
            str(args.risk_model),
        ]
        if args.overwrite:
            train_cmd += ["--overwrite"]
        if args.num_workers is not None:
            train_cmd += ["--num-workers", str(int(args.num_workers))]
        if args.train_non_deterministic:
            train_cmd += ["--non-deterministic"]
        if args.train_amp:
            train_cmd += ["--amp"]
        run_cmd(train_cmd, dry_run=bool(args.dry_run), cwd=project_root)

        run_tag = f"{dated_tag}/{mode}"
        backtest_cmd = [
            sys.executable,
            str(project_root / "src" / "backtest_bl_factor_monthly.py"),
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
            str(args.split),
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
            str(args.tau),
            "--delta",
            str(args.delta),
            "--cost-bps",
            str(args.cost_bps),
            "--seed",
            str(args.seed),
            "--ablation",
            str(mode),
            "--run-tag",
            str(run_tag),
            "--results-dir",
            path_to_project_rel_or_fail(project_root, results_root, "results_dir"),
        ]
        run_cmd(backtest_cmd, dry_run=bool(args.dry_run), cwd=project_root)

        if args.dry_run:
            continue

        seq_dir = sequence_output_dir(project_root, str(args.universe), int(args.horizon), int(args.time_steps), mode)
        split_meta = json.loads((seq_dir / "split_meta.json").read_text(encoding="utf-8"))
        run_dir = results_root / run_tag
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        monthly_path = run_dir / "monthly.csv"
        bl_max_w = float("nan")
        monthly: pd.DataFrame | None = None
        if monthly_path.exists():
            monthly = pd.read_csv(monthly_path)
            if "bl_max_w" in monthly.columns and not monthly.empty:
                bl_max_w = float(monthly["bl_max_w"].max())

        net_bl = float(summary["net"]["bl"]["ann_sharpe"])
        net_mkt = float(summary["net"]["mkt"]["ann_sharpe"])
        win_rate_bl_abs = _win_rate_from_summary_or_monthly(summary, monthly, "bl_net_abs", "bl_win_abs")
        win_rate_bl_vs_mkt = _win_rate_from_summary_or_monthly(summary, monthly, "bl_net_vs_mkt", "bl_win_vs_mkt")
        win_rate_bl_vs_ew = _win_rate_from_summary_or_monthly(summary, monthly, "bl_net_vs_ew", "bl_win_vs_ew")
        attr_group = summary.get("attribution_group_summary", {}) or {}
        telemetry = summary.get("telemetry", {}) or {}
        cfg = summary.get("config", {}) or {}
        risk_warn = _risk_levels_warning(summary)
        if risk_warn:
            print(f"[warn] {mode}: {risk_warn}")
        bl_var_95 = _risk_value_from_summary(summary, "bl", "var", 0.95)
        bl_es_95 = _risk_value_from_summary(summary, "bl", "es", 0.95)
        bl_var_99 = _risk_value_from_summary(summary, "bl", "var", 0.99)
        bl_es_99 = _risk_value_from_summary(summary, "bl", "es", 0.99)
        mkt_var_95 = _risk_value_from_summary(summary, "mkt", "var", 0.95)
        mkt_es_95 = _risk_value_from_summary(summary, "mkt", "es", 0.95)
        mkt_var_99 = _risk_value_from_summary(summary, "mkt", "var", 0.99)
        mkt_es_99 = _risk_value_from_summary(summary, "mkt", "es", 0.99)

        rows.append(
            {
                "ablation_mode": mode,
                "ablation_seed": int(args.ablation_seed),
                "feature_dim": int(split_meta.get("feature_dim", 0)),
                "macro_included": bool(split_meta.get("macro_included", split_meta.get("include_macro", False))),
                "risk_model": str(cfg.get("risk_model_requested", args.risk_model)),
                "risk_model_factor_dates": int(telemetry.get("risk_model_factor_dates", 0)),
                "risk_model_asset_dates": int(telemetry.get("risk_model_asset_dates", 0)),
                "risk_model_fallback_count": int(telemetry.get("risk_model_fallback_count", 0)),
                "net_bl_ann_sharpe": net_bl,
                "net_mkt_ann_sharpe": net_mkt,
                "delta_bl_mkt": net_bl - net_mkt,
                "win_rate_bl_abs": win_rate_bl_abs,
                "win_rate_bl_vs_mkt": win_rate_bl_vs_mkt,
                "win_rate_bl_vs_ew": win_rate_bl_vs_ew,
                "avg_turnover_bl": float(summary.get("avg_turnover_bl", float("nan"))),
                "bl_max_w": bl_max_w,
                "n_rebalances": int(summary.get("n_rebalances", 0)),
                "bl_var_95": bl_var_95,
                "bl_es_95": bl_es_95,
                "bl_var_99": bl_var_99,
                "bl_es_99": bl_es_99,
                "mkt_var_95": mkt_var_95,
                "mkt_es_95": mkt_es_95,
                "mkt_var_99": mkt_var_99,
                "mkt_es_99": mkt_es_99,
                "bl_risk_n": _risk_n_from_summary(summary, "bl"),
                "mkt_risk_n": _risk_n_from_summary(summary, "mkt"),
                "ew_risk_n": _risk_n_from_summary(summary, "ew"),
                "vw_risk_n": _risk_n_from_summary(summary, "vw"),
                "delta_es_95_bl_minus_mkt": (bl_es_95 - mkt_es_95) if pd.notna(bl_es_95) and pd.notna(mkt_es_95) else float("nan"),
                "delta_es_99_bl_minus_mkt": (bl_es_99 - mkt_es_99) if pd.notna(bl_es_99) and pd.notna(mkt_es_99) else float("nan"),
                "macro_share": attr_group.get("macro_share"),
            }
        )

    if args.dry_run:
        print("\n[dry-run] no files written.")
        return
    if not rows:
        raise RuntimeError("No ablation rows collected.")

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved ablation matrix: {out_csv}")


if __name__ == "__main__":
    main()
