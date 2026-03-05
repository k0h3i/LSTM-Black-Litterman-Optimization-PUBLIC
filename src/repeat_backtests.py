import argparse
import csv
import json
import statistics as stats
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from split_spec_utils import default_run_tag_from_spec, load_split_spec
from universe_utils import path_to_project_rel, resolve_maybe_relative


@dataclass(frozen=True)
class Pair:
    omega_scale: float
    smooth_lambda: float


def parse_pairs(pairs: List[str]) -> List[Pair]:
    out: List[Pair] = []
    for s in pairs:
        s = s.strip()
        if ":" in s:
            a, b = s.split(":", 1)
        elif "," in s:
            a, b = s.split(",", 1)
        else:
            raise ValueError(f"Bad --pairs entry '{s}'. Use 'omega:lambda' or 'omega,lambda'.")
        out.append(Pair(float(a), float(b)))
    return out


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def supports_flag(script_path: Path, flag: str) -> bool:
    cmd = [sys.executable, str(script_path), "-h"]
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    help_text = (p.stdout or "") + "\n" + (p.stderr or "")
    return flag in help_text


def safe_read_json(path: Path, retries: int = 30, sleep_s: float = 0.25) -> Dict:
    for _ in range(retries):
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        time.sleep(sleep_s)
    raise FileNotFoundError(f"Expected output not found: {path}")


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": float("nan"), "stdev": float("nan"), "median": float("nan"),
                "min": float("nan"), "max": float("nan")}
    mean = stats.fmean(values)
    stdev = stats.stdev(values) if len(values) >= 2 else 0.0
    median = stats.median(values)
    return {"mean": mean, "stdev": stdev, "median": median, "min": min(values), "max": max(values)}


def extract_split_spec_from_extra(extra: List[str], project_root: Path) -> Dict | None:
    split_spec_path = None
    split_label = None
    i = 0
    while i < len(extra):
        tok = extra[i]
        if tok.startswith("--split-spec="):
            split_spec_path = tok.split("=", 1)[1]
        elif tok == "--split-spec" and i + 1 < len(extra):
            split_spec_path = extra[i + 1]
            i += 1
        elif tok.startswith("--split-label="):
            split_label = tok.split("=", 1)[1]
        elif tok == "--split-label" and i + 1 < len(extra):
            split_label = extra[i + 1]
            i += 1
        i += 1

    if split_spec_path is None:
        return None
    spec = load_split_spec(resolve_maybe_relative(project_root, split_spec_path))
    if split_label is not None:
        spec["split_label"] = split_label
    return spec


def main() -> None:
    ap = argparse.ArgumentParser(description="Repeat BL backtests over (omega_scale, smooth_lambda) pairs and costs.")

    ap.add_argument("--backtest", type=str, default="src/backtest_bl_factor_monthly.py",
                    help="Path to backtest script.")
    ap.add_argument("--pairs", nargs="+", required=True,
                    help="Pairs like '3:0.25' '8:0.35'.")
    ap.add_argument("--costs", nargs="+", type=float, default=[10.0],
                    help="Cost bps list (e.g., 10 25 50 100).")
    ap.add_argument("--repeats", type=int, default=10,
                    help="Repeats per (pair,cost).")
    ap.add_argument("--seed0", type=int, default=1,
                    help="Starting seed (seed = seed0 + rep_index-1).")
    ap.add_argument("--deterministic", action="store_true",
                    help="If supported by the backtest, pass --deterministic for more GPU determinism.")
    ap.add_argument("--results-dir", type=str, default="results",
                    help="Results directory used by the backtest.")
    ap.add_argument("--tag", type=str, default="repeats",
                    help="Tag prefix for output folder under results/.")

    # Backtest args mirror
    ap.add_argument("--universe", type=str, required=True)
    ap.add_argument("--symbols-file", type=str, required=True, help="Required symbols file passed through to backtest.")
    ap.add_argument("--horizon", type=int, default=21)
    ap.add_argument("--time-steps", type=int, default=126)
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--mc-samples", type=int, default=200)
    ap.add_argument("--lookback", type=int, default=252)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=2.5)
    ap.add_argument("--long-only", action="store_true", default=True)

    args, extra = ap.parse_known_args()

    project_root = infer_project_root_from_this_file()
    backtest_path = resolve_maybe_relative(project_root, args.backtest)
    results_dir = resolve_maybe_relative(project_root, args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Legacy fallback outputs (older backtest behavior).
    outbase = f"backtest_bl_h{args.horizon}_ts{args.time_steps}_monthly"
    legacy_summary_path = results_dir / f"{outbase}_summary.json"
    legacy_csv_path = results_dir / f"{outbase}.csv"

    pair_list = parse_pairs(args.pairs)
    supports_seed = supports_flag(backtest_path, "--seed")
    supports_det = supports_flag(backtest_path, "--deterministic")
    supports_run_tag = supports_flag(backtest_path, "--run-tag")
    split_spec = extract_split_spec_from_extra(extra, project_root=project_root)

    out_dir = results_dir / f"{args.tag}_{args.time_steps}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] backtest: {backtest_path}")
    print(f"[info] supports --seed: {supports_seed}")
    print(f"[info] supports --deterministic: {supports_det}")
    print(f"[info] supports --run-tag: {supports_run_tag}")
    if extra:
        print(f"[info] passthrough args: {' '.join(extra)}")
    print(f"[info] writing outputs to: {out_dir}")
    print("")

    per_run_rows: List[Dict] = []
    run_idx = 0

    # Use *paired* seeds across pairs and costs for cleaner comparisons:
    # For each rep r, use seed = seed0 + (r-1) for every pair and every cost.
    for pair in pair_list:
        for cost in args.costs:
            for r in range(1, args.repeats + 1):
                run_idx += 1
                seed = args.seed0 + (r - 1)
                stem = f"os{pair.omega_scale}_lam{pair.smooth_lambda}_cost{cost}_rep{r}_seed{seed}"
                if split_spec is not None:
                    spec_tag = default_run_tag_from_spec(split_spec, seed=seed)
                    run_tag = f"{args.tag}_{args.time_steps}/{spec_tag}__os{pair.omega_scale}_lam{pair.smooth_lambda}_cost{cost}_rep{r}"
                else:
                    run_tag = f"{args.tag}_{args.time_steps}/{stem}"
                run_dir = results_dir / run_tag

                cmd = [
                    sys.executable, str(backtest_path),
                    "--universe", args.universe,
                    "--symbols-file", args.symbols_file,
                    "--horizon", str(args.horizon),
                    "--time-steps", str(args.time_steps),
                    "--split", args.split,
                    "--mc-samples", str(args.mc_samples),
                    "--lookback", str(args.lookback),
                    "--tau", str(args.tau),
                    "--delta", str(args.delta),
                    "--cost-bps", str(cost),
                    "--omega-scale", str(pair.omega_scale),
                    "--smooth-lambda", str(pair.smooth_lambda),
                ]
                if supports_run_tag:
                    cmd += ["--run-tag", run_tag]
                if args.long_only:
                    cmd.append("--long-only")
                if supports_seed:
                    cmd += ["--seed", str(seed)]
                if args.deterministic and supports_det:
                    cmd.append("--deterministic")
                cmd += extra

                print(f"[run {run_idx}] os={pair.omega_scale} lam={pair.smooth_lambda} cost={cost} rep={r}/{args.repeats}"
                      + (f" seed={seed}" if supports_seed else ""))

                subprocess.run(cmd, check=True)

                resolved_layout = "legacy"
                resolved_summary_path = legacy_summary_path
                resolved_monthly_path = legacy_csv_path
                summ: Dict

                if supports_run_tag:
                    run_summary_path = run_dir / "summary.json"
                    run_monthly_path = run_dir / "monthly.csv"
                    try:
                        summ = safe_read_json(run_summary_path, retries=12, sleep_s=0.25)
                        resolved_layout = "run_dir"
                        resolved_summary_path = run_summary_path
                        resolved_monthly_path = run_monthly_path if run_monthly_path.exists() else legacy_csv_path
                    except FileNotFoundError:
                        summ = safe_read_json(legacy_summary_path)
                else:
                    summ = safe_read_json(legacy_summary_path)

                cfg = summ.get("config", {})

                rec = {
                    "path_style": "project_relative_v1",
                    "omega_scale": pair.omega_scale,
                    "smooth_lambda": pair.smooth_lambda,
                    "cost_bps": cost,
                    "rep": r,
                    "seed": seed if supports_seed else "",
                    "run_tag": run_tag,
                    "resolved_layout": resolved_layout,
                    "resolved_summary_path": path_to_project_rel(project_root, resolved_summary_path),
                    "resolved_monthly_path": path_to_project_rel(project_root, resolved_monthly_path),
                    "sigma_shrinkage": cfg.get("sigma_shrinkage", ""),
                    "omega_calibration": cfg.get("omega_calibration", ""),
                    "omega_error_window": cfg.get("omega_error_window", ""),
                    "omega_corr_shrink_gamma": cfg.get("omega_corr_shrink_gamma", ""),
                    "history_scope": cfg.get("history_scope", ""),
                    "deprecation_policy_status": cfg.get("deprecation_policy_status", ""),
                    "symbols_file_path": cfg.get("symbols_file_path", ""),
                    "symbols_file_canonical_path": cfg.get("symbols_file_canonical_path", ""),
                    "symbols_file_sha1": cfg.get("symbols_file_sha1", ""),
                    "symbols_count": cfg.get("symbols_count", ""),
                    "phase_label": cfg.get("phase_label", ""),
                    "phase_epoch": cfg.get("phase_epoch", ""),
                    "source_id": cfg.get("source_id", ""),
                    "data_version": cfg.get("data_version", ""),
                    "dataset_revision": cfg.get("dataset_revision", ""),
                    "hf_commit_hash": cfg.get("hf_commit_hash", ""),
                    "download_manifest_path": cfg.get("download_manifest_path", ""),
                    "download_manifest_exists": cfg.get("download_manifest_exists", ""),
                    "download_manifest_stale": cfg.get("download_manifest_stale", ""),
                    "download_manifest_age_days": cfg.get("download_manifest_age_days", ""),
                    "download_manifest_download_time_utc": cfg.get("download_manifest_download_time_utc", ""),
                    "download_manifest_resolved_revision": cfg.get("download_manifest_resolved_revision", ""),
                    "download_manifest_source_id": cfg.get("download_manifest_source_id", ""),
                    "download_manifest_file_count": cfg.get("download_manifest_file_count", ""),
                    "return_mode": cfg.get("return_mode", ""),
                    "uses_split_adjusted_returns": cfg.get("uses_split_adjusted_returns", ""),
                    "uses_dividend_adjusted_returns": cfg.get("uses_dividend_adjusted_returns", ""),
                    "risk_free_mode": cfg.get("risk_free_mode", ""),
                    "risk_free_source": cfg.get("risk_free_source", ""),
                    "risk_free_daycount": cfg.get("risk_free_daycount", ""),
                    "cash_max_weight": cfg.get("cash_max_weight", ""),
                    "avg_turnover_bl": summ.get("avg_turnover_bl", float("nan")),
                    "net_bl_ann_sharpe": summ["net"]["bl"]["ann_sharpe"],
                    "net_bl_cum_return_simple": summ["net"]["bl"]["cum_return_simple"],
                    "net_mkt_ann_sharpe": summ["net"]["mkt"]["ann_sharpe"],
                    "net_mkt_cum_return_simple": summ["net"]["mkt"]["cum_return_simple"],
                }
                per_run_rows.append(rec)

                print("")

    if not per_run_rows:
        raise RuntimeError("No runs executed. Check arguments.")

    # Write per-run metrics
    per_run_csv = out_dir / "per_run_metrics.csv"
    with per_run_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_run_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_run_rows)

    # Aggregate
    groups: Dict[Tuple[float, float, float], List[Dict]] = {}
    for row in per_run_rows:
        key = (float(row["omega_scale"]), float(row["smooth_lambda"]), float(row["cost_bps"]))
        groups.setdefault(key, []).append(row)

    agg_rows: List[Dict] = []
    for (os_, lam_, cost_), rows in groups.items():
        sharpe_vals = [float(x["net_bl_ann_sharpe"]) for x in rows]
        cum_vals = [float(x["net_bl_cum_return_simple"]) for x in rows]
        to_vals = [float(x["avg_turnover_bl"]) for x in rows]

        s_sh = summarize(sharpe_vals)
        s_cu = summarize(cum_vals)
        s_to = summarize(to_vals)
        first = rows[0]

        agg_rows.append({
            "path_style": "project_relative_v1",
            "omega_scale": os_,
            "smooth_lambda": lam_,
            "cost_bps": cost_,
            "sigma_shrinkage": first.get("sigma_shrinkage", ""),
            "omega_calibration": first.get("omega_calibration", ""),
            "omega_error_window": first.get("omega_error_window", ""),
            "omega_corr_shrink_gamma": first.get("omega_corr_shrink_gamma", ""),
            "history_scope": first.get("history_scope", ""),
            "deprecation_policy_status": first.get("deprecation_policy_status", ""),
            "symbols_file_path": first.get("symbols_file_path", ""),
            "symbols_file_canonical_path": first.get("symbols_file_canonical_path", ""),
            "symbols_file_sha1": first.get("symbols_file_sha1", ""),
            "symbols_count": first.get("symbols_count", ""),
            "phase_label": first.get("phase_label", ""),
            "phase_epoch": first.get("phase_epoch", ""),
            "source_id": first.get("source_id", ""),
            "data_version": first.get("data_version", ""),
            "dataset_revision": first.get("dataset_revision", ""),
            "hf_commit_hash": first.get("hf_commit_hash", ""),
            "download_manifest_path": first.get("download_manifest_path", ""),
            "download_manifest_exists": first.get("download_manifest_exists", ""),
            "download_manifest_stale": first.get("download_manifest_stale", ""),
            "download_manifest_age_days": first.get("download_manifest_age_days", ""),
            "download_manifest_download_time_utc": first.get("download_manifest_download_time_utc", ""),
            "download_manifest_resolved_revision": first.get("download_manifest_resolved_revision", ""),
            "download_manifest_source_id": first.get("download_manifest_source_id", ""),
            "download_manifest_file_count": first.get("download_manifest_file_count", ""),
            "return_mode": first.get("return_mode", ""),
            "uses_split_adjusted_returns": first.get("uses_split_adjusted_returns", ""),
            "uses_dividend_adjusted_returns": first.get("uses_dividend_adjusted_returns", ""),
            "risk_free_mode": first.get("risk_free_mode", ""),
            "risk_free_source": first.get("risk_free_source", ""),
            "risk_free_daycount": first.get("risk_free_daycount", ""),
            "cash_max_weight": first.get("cash_max_weight", ""),
            "n": len(rows),
            "turnover_mean": s_to["mean"],
            "turnover_stdev": s_to["stdev"],
            "sharpe_mean": s_sh["mean"],
            "sharpe_stdev": s_sh["stdev"],
            "sharpe_median": s_sh["median"],
            "cum_mean": s_cu["mean"],
            "cum_stdev": s_cu["stdev"],
            "cum_median": s_cu["median"],
            "sharpe_min": s_sh["min"],
            "sharpe_max": s_sh["max"],
        })

    agg_rows.sort(key=lambda d: (d["cost_bps"], -d["sharpe_mean"]))

    agg_csv = out_dir / "aggregate_metrics.csv"
    with agg_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        writer.writeheader()
        writer.writerows(agg_rows)

    print("=== TOP (by cost then mean net Sharpe) ===")
    for row in agg_rows[:10]:
        print(f"cost={row['cost_bps']:>5} os={row['omega_scale']:<4} lam={row['smooth_lambda']:<5} "
              f"Sharpe={row['sharpe_mean']:.3f}+/-{row['sharpe_stdev']:.3f} "
              f"Turnover={row['turnover_mean']:.3f}+/-{row['turnover_stdev']:.3f} "
              f"Cum={row['cum_mean']:.3f}")

    print("")
    print(f"[saved] {per_run_csv}")
    print(f"[saved] {agg_csv}")
    print(f"[folder] {out_dir}")


if __name__ == "__main__":
    main()

