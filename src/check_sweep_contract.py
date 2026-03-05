import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from universe_utils import path_to_project_rel, resolve_maybe_relative


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_float(x: str) -> float:
    return float(str(x).strip())


def to_int(x: str) -> int:
    return int(float(str(x).strip()))


def to_int_like(x: object, field_name: str) -> int:
    if x is None:
        raise ValueError(f"Missing integer-like value for {field_name}")
    try:
        return int(float(str(x).strip()))
    except Exception as exc:
        raise ValueError(f"Invalid integer-like value for {field_name}: {x!r}") from exc


def parse_plus_minus(cell: str) -> Tuple[float, float]:
    txt = str(cell).replace("Â", "").replace("+/-", "±").strip()
    if "±" not in txt:
        raise ValueError(f"Expected '+/-' style cell, got: {cell}")
    a, b = txt.split("±", 1)
    return float(a.strip()), float(b.strip())


def parse_table_b(headline_md: Path) -> Dict[float, Dict[str, float]]:
    rows: Dict[float, Dict[str, float]] = {}
    lines = headline_md.read_text(encoding="utf-8", errors="ignore").splitlines()
    in_table_b = False
    for line in lines:
        if "Table B" in line:
            in_table_b = True
            continue
        if not in_table_b:
            continue
        if not line.strip().startswith("|"):
            if rows:
                break
            continue

        cells = [c.strip() for c in line.strip().split("|")[1:-1]]
        if not cells or cells[0] == "cost_bps":
            continue
        # Separator line like |---:|---:|...
        if re.fullmatch(r"[-:]+", cells[0] or ""):
            continue
        if len(cells) < 5:
            continue

        cost = float(cells[0])
        n_runs = to_int_like(cells[1], "table_b.n")
        sharpe_mean, sharpe_stdev = parse_plus_minus(cells[2])
        cum_mean, cum_stdev = parse_plus_minus(cells[3])
        turnover_mean, turnover_stdev = parse_plus_minus(cells[4])
        rows[cost] = {
            "n": float(n_runs),
            "sharpe_mean": sharpe_mean,
            "sharpe_stdev": sharpe_stdev,
            "cum_mean": cum_mean,
            "cum_stdev": cum_stdev,
            "turnover_mean": turnover_mean,
            "turnover_stdev": turnover_stdev,
        }
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Check sweep contract: run-dir integrity, leakage assertion keys, cohort consistency, optional headline consistency."
    )
    ap.add_argument("--sweep-dir", type=str, required=True, help="Folder with aggregate_metrics.csv and per_run_metrics.csv")
    ap.add_argument("--expected-costs", type=int, default=None)
    ap.add_argument("--expected-repeats", type=int, default=None)
    ap.add_argument("--expected-pairs", type=int, default=None)
    ap.add_argument("--expect-layout", choices=["any", "run_dir", "legacy"], default="run_dir")
    ap.add_argument("--allow-nonzero-leakage", action="store_true")
    ap.add_argument("--headline-md", type=str, default=None, help="Optional headline markdown to compare against aggregate metrics Table B.")
    ap.add_argument("--headline-tol", type=float, default=0.005, help="Absolute tolerance for headline-vs-aggregate numeric checks.")
    ap.add_argument("--out-json", type=str, default=None, help="Optional path for machine-readable report JSON.")
    args = ap.parse_args()

    project_root = infer_project_root_from_this_file()
    sweep_dir = resolve_maybe_relative(project_root, args.sweep_dir)
    per_run_csv = sweep_dir / "per_run_metrics.csv"
    agg_csv = sweep_dir / "aggregate_metrics.csv"
    if not per_run_csv.exists():
        raise FileNotFoundError(f"Missing {per_run_csv}")
    if not agg_csv.exists():
        raise FileNotFoundError(f"Missing {agg_csv}")

    per_run_rows = read_csv_rows(per_run_csv)
    agg_rows = read_csv_rows(agg_csv)
    if not per_run_rows:
        raise RuntimeError(f"No rows in {per_run_csv}")
    if not agg_rows:
        raise RuntimeError(f"No rows in {agg_csv}")

    errors: List[str] = []
    warnings: List[str] = []

    # Integrity: expected run counts
    actual_runs = len(per_run_rows)
    unique_costs = sorted({to_float(r["cost_bps"]) for r in per_run_rows})
    unique_reps = sorted({to_int(r["rep"]) for r in per_run_rows if r.get("rep", "") != ""})
    unique_pairs = sorted({(to_float(r["omega_scale"]), to_float(r["smooth_lambda"])) for r in per_run_rows})

    if args.expected_costs is not None and len(unique_costs) != args.expected_costs:
        errors.append(f"Expected {args.expected_costs} unique costs, found {len(unique_costs)}: {unique_costs}")
    if args.expected_repeats is not None and len(unique_reps) != args.expected_repeats:
        errors.append(f"Expected {args.expected_repeats} unique repeats, found {len(unique_reps)}: {unique_reps}")
    if args.expected_pairs is not None and len(unique_pairs) != args.expected_pairs:
        errors.append(f"Expected {args.expected_pairs} unique (omega_scale,smooth_lambda) pairs, found {len(unique_pairs)}: {unique_pairs}")
    if args.expected_costs and args.expected_repeats and args.expected_pairs:
        expected_runs = args.expected_costs * args.expected_repeats * args.expected_pairs
        if actual_runs != expected_runs:
            errors.append(f"Expected run count {expected_runs}, found {actual_runs}")

    # Integrity: run layout
    layout_counts: Dict[str, int] = {}
    for r in per_run_rows:
        layout = r.get("resolved_layout", "")
        layout_counts[layout] = layout_counts.get(layout, 0) + 1
    if args.expect_layout != "any":
        bad = [k for k in layout_counts.keys() if k != args.expect_layout]
        if bad:
            errors.append(f"Found layouts {bad}, expected only '{args.expect_layout}'. Full counts: {layout_counts}")

    # Leakage contract from nested keys in omega_calibration_summary.json
    total_fail = 0
    total_pass = 0
    missing_omega_summary = 0
    missing_nested_keys = 0
    per_run_leak: List[Dict[str, object]] = []

    # Cohort consistency from config snapshots
    cohort_values: Dict[str, set] = {
        "split_label": set(),
        "protocol_tag": set(),
        "split_windows": set(),
        "omega_calibration": set(),
        "omega_error_window": set(),
        "omega_corr_shrink_gamma": set(),
    }

    for row in per_run_rows:
        summary_path_raw = row.get("resolved_summary_path", "").strip()
        if not summary_path_raw:
            errors.append("Row missing resolved_summary_path")
            continue
        summary_path = resolve_maybe_relative(project_root, summary_path_raw)
        run_dir = summary_path.parent

        omega_summary = run_dir / "omega_calibration_summary.json"
        if not omega_summary.exists():
            missing_omega_summary += 1
            errors.append(f"Missing omega calibration summary: {omega_summary}")
            continue

        try:
            obj = json.loads(omega_summary.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Failed to parse JSON {omega_summary}: {exc}")
            continue

        leak = obj.get("leakage_assertion", {})
        pass_count = leak.get("pass_count")
        fail_count = leak.get("fail_count")
        if pass_count is None or fail_count is None:
            missing_nested_keys += 1
            errors.append(f"Missing nested leakage_assertion.pass_count/fail_count in {omega_summary}")
            continue

        try:
            p = to_int_like(pass_count, "leakage_assertion.pass_count")
            f = to_int_like(fail_count, "leakage_assertion.fail_count")
        except ValueError as exc:
            missing_nested_keys += 1
            errors.append(f"Invalid nested leakage_assertion counts in {omega_summary}: {exc}")
            continue
        total_pass += p
        total_fail += f
        per_run_leak.append({"run_dir": path_to_project_rel(project_root, run_dir), "pass_count": p, "fail_count": f})

        cfg_path = run_dir / "config_snapshot.json"
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8")).get("config", {})
            except Exception as exc:
                warnings.append(f"Failed to parse config snapshot {cfg_path}: {exc}")
                cfg = {}
            cohort_values["split_label"].add(str(cfg.get("split_label", "")))
            cohort_values["protocol_tag"].add(str(cfg.get("protocol_tag", "")))
            cohort_values["split_windows"].add(json.dumps(cfg.get("split_windows", {}), sort_keys=True))
            cohort_values["omega_calibration"].add(str(cfg.get("omega_calibration", row.get("omega_calibration", ""))))
            cohort_values["omega_error_window"].add(str(cfg.get("omega_error_window", row.get("omega_error_window", ""))))
            cohort_values["omega_corr_shrink_gamma"].add(str(cfg.get("omega_corr_shrink_gamma", row.get("omega_corr_shrink_gamma", ""))))
        else:
            warnings.append(f"Missing config snapshot: {cfg_path}")

    if not args.allow_nonzero_leakage and total_fail != 0:
        errors.append(f"Non-zero leakage fail total: {total_fail}")

    # Cohort consistency checks
    for key, vals in cohort_values.items():
        vals_no_empty = {v for v in vals if v != ""}
        if len(vals_no_empty) > 1:
            errors.append(f"Inconsistent cohort key '{key}': {sorted(vals_no_empty)}")

    # Optional headline consistency check (Table B vs aggregate_metrics.csv)
    headline_checks: Dict[str, object] = {"enabled": False}
    if args.headline_md is not None:
        headline_path = resolve_maybe_relative(project_root, args.headline_md)
        if not headline_path.exists():
            errors.append(f"headline markdown not found: {headline_path}")
        else:
            headline_checks["enabled"] = True
            table_b = parse_table_b(headline_path)
            if not table_b:
                errors.append(f"Could not parse Table B from {headline_path}")
            else:
                agg_by_cost = {float(r["cost_bps"]): r for r in agg_rows}
                mismatches: List[str] = []
                for cost, h in table_b.items():
                    if cost not in agg_by_cost:
                        mismatches.append(f"Table B cost {cost} not present in aggregate_metrics.csv")
                        continue
                    a = agg_by_cost[cost]
                    checks = [
                        ("n", float(a["n"]), h["n"]),
                        ("sharpe_mean", float(a["sharpe_mean"]), h["sharpe_mean"]),
                        ("sharpe_stdev", float(a["sharpe_stdev"]), h["sharpe_stdev"]),
                        ("cum_mean", float(a["cum_mean"]), h["cum_mean"]),
                        ("cum_stdev", float(a["cum_stdev"]), h["cum_stdev"]),
                        ("turnover_mean", float(a["turnover_mean"]), h["turnover_mean"]),
                        ("turnover_stdev", float(a["turnover_stdev"]), h["turnover_stdev"]),
                    ]
                    for name, a_val, h_val in checks:
                        if abs(a_val - h_val) > args.headline_tol:
                            mismatches.append(
                                f"cost {cost} {name} mismatch: aggregate={a_val} headline={h_val} tol={args.headline_tol}"
                            )
                if mismatches:
                    errors.extend(mismatches)
                headline_checks["rows_parsed"] = len(table_b)
                headline_checks["headline_path"] = path_to_project_rel(project_root, headline_path)

    report = {
        "sweep_dir": path_to_project_rel(project_root, sweep_dir),
        "counts": {
            "actual_runs": actual_runs,
            "unique_costs": unique_costs,
            "unique_repeats": unique_reps,
            "unique_pairs": unique_pairs,
            "layout_counts": layout_counts,
        },
        "leakage": {
            "total_pass": total_pass,
            "total_fail": total_fail,
            "missing_omega_summary": missing_omega_summary,
            "missing_nested_keys": missing_nested_keys,
            "per_run": per_run_leak,
        },
        "cohort_values": {k: sorted(v) for k, v in cohort_values.items()},
        "headline_checks": headline_checks,
        "warnings": warnings,
        "errors": errors,
        "ok": len(errors) == 0,
    }

    out_json = resolve_maybe_relative(project_root, args.out_json) if args.out_json else (sweep_dir / "contract_check.json")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[contract] sweep: {sweep_dir}")
    print(f"[contract] runs: {actual_runs}  layouts: {layout_counts}")
    print(f"[contract] leakage total_fail: {total_fail}  total_pass: {total_pass}")
    if warnings:
        print(f"[contract] warnings: {len(warnings)}")
        for w in warnings:
            print(f"  - {w}")
    print(f"[contract] report: {out_json}")

    if errors:
        print(f"[contract] errors: {len(errors)}")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print("[contract] OK")


if __name__ == "__main__":
    main()
