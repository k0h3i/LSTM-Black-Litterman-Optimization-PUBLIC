import argparse
import json
import math
import statistics as stats
from pathlib import Path
from typing import Any, Dict, List, Tuple
from universe_utils import path_to_project_rel, resolve_maybe_relative


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def load_json(p: Path) -> Dict[str, Any]:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def mean_sd(x: List[float]) -> Tuple[float, float]:
    if not x:
        return (float("nan"), float("nan"))
    if len(x) == 1:
        return (float(x[0]), 0.0)
    return (stats.fmean(x), stats.stdev(x))


def fmt_ms(x: List[float], nd: int = 3) -> str:
    m, s = mean_sd(x)
    if math.isnan(m):
        return "NA"
    if len(x) <= 1:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def fmt_num(x: List[float], nd: int = 3) -> str:
    if not x:
        return "NA"
    if len(x) == 1:
        return f"{x[0]:.{nd}f}"
    return fmt_ms(x, nd)


def match_config(cfg: Dict[str, Any], args: argparse.Namespace) -> bool:
    # Only filter on fields the user specifies (non-None)
    checks = [
        ("universe", args.universe),
        ("horizon", args.horizon),
        ("time_steps", args.time_steps),
        ("split", args.split),
        ("mc_samples", args.mc_samples),
        ("lookback", args.lookback),
        ("tau", args.tau),
        ("delta", args.delta),
        ("omega_scale", args.omega_scale),
        ("smooth_lambda", args.smooth_lambda),
        ("omega_calibration", args.omega_calibration),
        ("omega_error_window", args.omega_error_window),
        ("omega_corr_shrink_gamma", args.omega_corr_shrink_gamma),
        ("long_only", args.long_only),
    ]
    for k, v in checks:
        if v is None:
            continue
        if k not in cfg:
            return False
        # handle float comparisons loosely
        if isinstance(v, float):
            if abs(float(cfg[k]) - float(v)) > 1e-12:
                return False
        else:
            if cfg[k] != v:
                return False
    return True


def collect_summaries(grid_dir: Path) -> List[Tuple[Path, Dict[str, Any], Dict[str, Any]]]:
    # Support both legacy flat files and new run-dir layout.
    candidates = {}
    for p in grid_dir.glob("*_summary.json"):
        candidates[str(p.resolve())] = p
    for p in grid_dir.glob("**/summary.json"):
        candidates[str(p.resolve())] = p

    out = []
    for p in sorted(candidates.values(), key=lambda x: str(x)):
        name = p.name.lower()
        if name in {"omega_calibration_summary.json", "config_snapshot.json"}:
            continue
        if not (name == "summary.json" or name.endswith("_summary.json")):
            continue
        try:
            s = load_json(p)
            cfg = s.get("config", {})
            cfg_snapshot = p.parent / "config_snapshot.json"
            if cfg_snapshot.exists():
                try:
                    cfg_obj = load_json(cfg_snapshot)
                    cfg = cfg_obj.get("config", cfg_obj) if isinstance(cfg_obj, dict) else cfg
                except Exception:
                    pass
            out.append((p, s, cfg))
        except Exception:
            continue
    return out


def group_by_cost(summaries: List[Tuple[Path, Dict[str, Any], Dict[str, Any]]]) -> Dict[float, List[Dict[str, Any]]]:
    groups: Dict[float, List[Dict[str, Any]]] = {}
    for _, s, _ in summaries:
        cost = float(s["config"]["cost_bps"])
        groups.setdefault(cost, []).append(s)
    return dict(sorted(groups.items(), key=lambda kv: kv[0]))


def cohort_key_from_cfg(cfg: Dict[str, Any]) -> Tuple[Any, ...] | None:
    windows = cfg.get("split_windows")
    if not isinstance(windows, dict):
        return None
    ordered = tuple((k, windows.get(k)) for k in ["train_start", "train_end", "val_start", "val_end", "test_start", "test_end"])
    return (cfg.get("protocol_tag"), cfg.get("split_label"), ordered)


def extract_metrics(runs: List[Dict[str, Any]], strat: str, space: str) -> Dict[str, List[float]]:
    """
    space in {"gross","net"}
    strat in {"bl","mkt","ew"}
    returns lists across runs for keys used in headline tables
    """
    keys = ["ann_sharpe", "cum_return_simple"]
    out = {k: [] for k in keys}
    # turnover is top-level avg_turnover_{strat}
    for s in runs:
        out["ann_sharpe"].append(float(s[space][strat]["ann_sharpe"]))
        out["cum_return_simple"].append(float(s[space][strat]["cum_return_simple"]))
    return out


def extract_turnover(runs: List[Dict[str, Any]], strat: str) -> List[float]:
    k = f"avg_turnover_{strat}"
    vals = []
    for s in runs:
        if k in s:
            vals.append(float(s[k]))
    return vals


def get_n_rebalances(runs: List[Dict[str, Any]]) -> str:
    vals = [int(r.get("n_rebalances", -1)) for r in runs if "n_rebalances" in r]
    if not vals:
        return "NA"
    if len(set(vals)) == 1:
        return str(vals[0])
    return f"{min(vals)}–{max(vals)}"


def make_table_a(runs: List[Dict[str, Any]]) -> str:
    # Table A: strategies rows
    nreb = get_n_rebalances(runs)
    lines = []
    lines.append(f"**Table A — Main results (n_rebalances={nreb}, n_runs={len(runs)})**\n")
    lines.append("| Strategy | Gross ann Sharpe | Net ann Sharpe | Gross cum return | Net cum return | Avg turnover |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    for label, strat in [("BL", "bl"), ("MKT", "mkt"), ("EW", "ew")]:
        g = extract_metrics(runs, strat=strat, space="gross")
        n = extract_metrics(runs, strat=strat, space="net")
        to = extract_turnover(runs, strat=strat)

        lines.append(
            f"| {label} | {fmt_ms(g['ann_sharpe'], 3)} | {fmt_ms(n['ann_sharpe'], 3)}"
            f" | {fmt_ms(g['cum_return_simple'], 3)} | {fmt_ms(n['cum_return_simple'], 3)} | {fmt_ms(to, 3)} |"
        )
    return "\n".join(lines) + "\n"


def make_table_b(groups: Dict[float, List[Dict[str, Any]]]) -> str:
    # Table B: BL cost sensitivity
    lines = []
    lines.append("**Table B — BL cost sensitivity**\n")
    lines.append("| cost_bps | n_runs | Net ann Sharpe (BL) | Net cum return (BL) | Avg turnover (BL) |")
    lines.append("|---:|---:|---:|---:|---:|")

    for cost, runs in groups.items():
        n = extract_metrics(runs, strat="bl", space="net")
        to = extract_turnover(runs, strat="bl")
        lines.append(
            f"| {cost:.0f} | {len(runs)} | {fmt_ms(n['ann_sharpe'], 3)} | {fmt_ms(n['cum_return_simple'], 3)} | {fmt_ms(to, 3)} |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Build headline tables from *_summary.json files.")
    ap.add_argument("--grid-dir", type=str, required=True, help="Folder containing *_summary.json files.")
    ap.add_argument("--out-md", type=str, default=None, help="Write markdown to this path (optional).")
    ap.add_argument("--strategy-table-cost", type=float, default=None,
                    help="Cost level to use for Table A. If omitted, uses the lowest cost found.")

    # Optional config filters (only applied if provided)
    ap.add_argument("--universe", type=str, default=None)
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--time-steps", type=int, default=None)
    ap.add_argument("--split", type=str, default=None)
    ap.add_argument("--mc-samples", type=int, default=None)
    ap.add_argument("--lookback", type=int, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--delta", type=float, default=None)
    ap.add_argument("--omega-scale", type=float, default=None)
    ap.add_argument("--smooth-lambda", type=float, default=None)
    ap.add_argument("--omega-calibration", type=str, default=None)
    ap.add_argument("--omega-error-window", type=int, default=None)
    ap.add_argument("--omega-corr-shrink-gamma", type=float, default=None)
    ap.add_argument("--long-only", choices=["true", "false"], default=None)
    ap.add_argument("--allow-mixed-cohorts", action="store_true", help="Disable default exact cohort matching on split boundaries.")

    args = ap.parse_args()
    if args.long_only is not None:
        args.long_only = (args.long_only == "true")

    project_root = infer_project_root_from_this_file()
    grid_dir = resolve_maybe_relative(project_root, args.grid_dir)
    all_summaries = collect_summaries(grid_dir)

    # Filter by config
    filtered: List[Tuple[Path, Dict[str, Any], Dict[str, Any]]] = []
    for p, s, cfg in all_summaries:
        if match_config(cfg, args):
            filtered.append((p, s, cfg))

    if not filtered:
        raise SystemExit("No summaries matched your filters. Check --grid-dir and filter args.")

    if not args.allow_mixed_cohorts:
        first_key = None
        for _, _, cfg in filtered:
            k = cohort_key_from_cfg(cfg)
            if k is not None:
                first_key = k
                break
        if first_key is not None:
            filtered = [(p, s, cfg) for (p, s, cfg) in filtered if cohort_key_from_cfg(cfg) == first_key]
            if not filtered:
                raise SystemExit("All runs were excluded by default exact cohort matching.")

    groups = group_by_cost(filtered)

    # Choose cost for Table A
    if args.strategy_table_cost is None:
        cost_a = next(iter(groups.keys()))
    else:
        cost_a = float(args.strategy_table_cost)
        if cost_a not in groups:
            found = ", ".join(str(int(c)) for c in groups.keys())
            raise SystemExit(f"Cost {cost_a} not found. Costs available: {found}")

    runs_a = groups[cost_a]

    md = []
    md.append("# Headline Tables\n")
    md.append("## Filters used\n")
    md.append("```")
    md.append(f"grid_dir = {path_to_project_rel(project_root, grid_dir)}")
    # show only filters that are set
    for k, v in vars(args).items():
        if k in ("grid_dir", "out_md", "strategy_table_cost"):
            continue
        if v is not None:
            md.append(f"{k} = {v}")
    md.append("```")
    md.append("")

    md.append(make_table_a(runs_a))
    md.append(make_table_b(groups))

    output = "\n".join(md)

    if args.out_md:
        outp = resolve_maybe_relative(project_root, args.out_md)
        outp.write_text(output, encoding="utf-8")
        print(f"[saved] {outp}")
    else:
        print(output)


if __name__ == "__main__":
    main()
