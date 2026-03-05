"""
Bootstrap confidence intervals and hypothesis tests for Sharpe ratio differences.

Reads per-period net log returns from final_lock monthly.csv files and computes:
  - Per-fold Sharpe ratios (BL vs Market)
  - Bootstrap 95% CI for the Sharpe difference (BL - MKT) per fold
  - Bootstrap p-value (H0: Sharpe_BL <= Sharpe_MKT)
  - Pooled cross-fold bootstrap test

Usage:
    python src/bootstrap_sharpe.py
    python src/bootstrap_sharpe.py --results-date 2026-02-28
    python src/bootstrap_sharpe.py --block-size 15
    python src/bootstrap_sharpe.py --run-sensitivity --sensitivity-block-sizes 5 10 15 21

Output:
    Prints results table and saves to results/<latest-date>/bootstrap_sharpe_significance/
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import math
import re
import argparse

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = REPO_ROOT / "results"


def resolve_latest_dated_results_dir(results_root: Path) -> Path:
    """Resolve the latest YYYY-MM-DD results directory under results/."""
    if not results_root.exists():
        raise FileNotFoundError(f"Results root not found: {results_root}")
    dated_dirs = [
        p for p in results_root.iterdir()
        if p.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}$", p.name)
    ]
    if not dated_dirs:
        raise FileNotFoundError(f"No dated results directories found under {results_root}")
    return sorted(dated_dirs, key=lambda p: p.name)[-1]


def resolve_results_dir(results_root: Path, results_date: str) -> Path:
    """Resolve runtime results directory from --results-date."""
    if str(results_date).lower() == "latest":
        return resolve_latest_dated_results_dir(results_root)
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", str(results_date)):
        raise ValueError("--results-date must be 'latest' or YYYY-MM-DD.")
    p = results_root / str(results_date)
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"Requested results date directory not found: {p}")
    return p

# Selected reference configuration
CONFIG = "c10_t0.1_d1.5"
CONFIG_DIR = "final_lock_k{fold}_c10_t010_d15"
CONFIRM_SEED = 123          # confirm (test) split only has seed 123
FOLDS = ["01", "02", "03", "04", "05"]

N_BOOTSTRAP = 10_000
RANDOM_SEED = 42
ANNUALIZATION = np.sqrt(252 / 21)  # 21-day rebalance periods -> annualized
CI_LEVEL = 0.95
BOOTSTRAP_METHOD = "moving_block"  # one of: {"iid", "moving_block"}
BLOCK_SIZE = 21  # bootstrap block length in observations; here 21 daily rows (~1 trading month), not 21 rebalances
DEFAULT_SENSITIVITY_BLOCK_SIZES = [5, 10, 15, 21]


def load_returns(results_dir: Path, fold: str, seed: int, split: str = "confirm") -> pd.DataFrame:
    """Load monthly.csv for a given fold/seed/split."""
    dir_name = CONFIG_DIR.format(fold=fold)
    path = results_dir / dir_name / split / "custom" / CONFIG / f"seed{seed}" / "monthly.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def sharpe_from_returns(returns: np.ndarray) -> float:
    """Compute annualized Sharpe ratio from period log returns."""
    if len(returns) == 0 or np.std(returns, ddof=1) == 0:
        return 0.0
    return (np.mean(returns) / np.std(returns, ddof=1)) * ANNUALIZATION


def sample_indices(n: int, rng: np.random.Generator, method: str, block_size: int) -> np.ndarray:
    """Sample bootstrap indices under iid or moving-block resampling."""
    if method == "iid":
        return rng.integers(0, n, size=n)
    if method != "moving_block":
        raise ValueError(f"Unknown bootstrap method: {method}")

    b = max(1, min(int(block_size), n))
    n_blocks = int(math.ceil(n / b))
    start_hi = n - b + 1
    starts = rng.integers(0, start_hi, size=n_blocks)
    idx = np.concatenate([np.arange(s, s + b, dtype=np.int64) for s in starts], axis=0)
    return idx[:n]


def bootstrap_sharpe_diff(bl_rets: np.ndarray, mkt_rets: np.ndarray,
                          n_boot: int = N_BOOTSTRAP,
                          rng: np.random.Generator = None,
                          method: str = BOOTSTRAP_METHOD,
                          block_size: int = BLOCK_SIZE) -> dict:
    """
    Bootstrap the Sharpe ratio difference (BL - MKT).

    Returns dict with:
      - observed_diff: point estimate
      - ci_lower, ci_upper: 95% percentile CI
      - p_value: proportion of bootstrap samples where diff <= 0
      - boot_diffs: array of bootstrapped differences
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    bl_rets = np.asarray(bl_rets, dtype=np.float64).reshape(-1)
    mkt_rets = np.asarray(mkt_rets, dtype=np.float64).reshape(-1)
    if bl_rets.shape != mkt_rets.shape:
        raise ValueError("BL and MKT return arrays must have the same length.")
    valid = np.isfinite(bl_rets) & np.isfinite(mkt_rets)
    bl_rets = bl_rets[valid]
    mkt_rets = mkt_rets[valid]

    n = len(bl_rets)
    if n < 2:
        raise ValueError(f"Need at least 2 valid observations for bootstrap (got n={n}).")
    observed_bl = sharpe_from_returns(bl_rets)
    observed_mkt = sharpe_from_returns(mkt_rets)
    observed_diff = observed_bl - observed_mkt

    boot_diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = sample_indices(n=n, rng=rng, method=method, block_size=block_size)
        boot_bl = sharpe_from_returns(bl_rets[idx])
        boot_mkt = sharpe_from_returns(mkt_rets[idx])
        boot_diffs[i] = boot_bl - boot_mkt

    alpha = 1 - CI_LEVEL
    ci_lower = np.percentile(boot_diffs, 100 * alpha / 2)
    ci_upper = np.percentile(boot_diffs, 100 * (1 - alpha / 2))
    p_value = np.mean(boot_diffs <= 0)

    return {
        "observed_bl_sharpe": observed_bl,
        "observed_mkt_sharpe": observed_mkt,
        "observed_diff": observed_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "boot_diffs": boot_diffs,
    }


def build_unique_date_pool(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Build pooled BL/MKT return series with unique calendar dates.

    Overlapping folds can contain repeated dates. For pooled inference, we keep
    one observation per date using a deterministic precedence rule:
    keep the row from the latest fold (highest fold index) on that date.
    """
    if not frames:
        return pd.DataFrame(columns=["date", "bl_net_logret", "mkt_net_logret", "fold_rank"])

    pooled = pd.concat(frames, ignore_index=True)
    pooled = pooled[["date", "bl_net_logret", "mkt_net_logret", "fold_rank"]].copy()
    pooled["date"] = pd.to_datetime(pooled["date"], errors="coerce").dt.normalize()
    pooled["bl_net_logret"] = pd.to_numeric(pooled["bl_net_logret"], errors="coerce")
    pooled["mkt_net_logret"] = pd.to_numeric(pooled["mkt_net_logret"], errors="coerce")
    pooled["fold_rank"] = pd.to_numeric(pooled["fold_rank"], errors="coerce")
    pooled = pooled.dropna(subset=["date", "bl_net_logret", "mkt_net_logret", "fold_rank"])

    pooled = pooled.sort_values(["date", "fold_rank"])
    unique = pooled.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    return unique


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    ap = argparse.ArgumentParser(
        description="Bootstrap significance testing for BL vs Market Sharpe differences."
    )
    ap.add_argument(
        "--results-date",
        default="latest",
        help="Results date folder under results/ to read and write (latest or YYYY-MM-DD).",
    )
    ap.add_argument(
        "--bootstrap-method",
        choices=["iid", "moving_block"],
        default=BOOTSTRAP_METHOD,
        help="Bootstrap resampling method (default: moving_block).",
    )
    ap.add_argument(
        "--block-size",
        type=int,
        default=BLOCK_SIZE,
        help="Block length in observations (daily rows) for moving-block bootstrap (default: 21).",
    )
    ap.add_argument(
        "--n-bootstrap",
        type=int,
        default=N_BOOTSTRAP,
        help="Number of bootstrap iterations (default: 10000).",
    )
    ap.add_argument(
        "--random-seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for bootstrap resampling (default: 42).",
    )
    ap.add_argument(
        "--run-sensitivity",
        action="store_true",
        help="Run a block-size sensitivity sweep instead of a single run.",
    )
    ap.add_argument(
        "--sensitivity-block-sizes",
        type=int,
        nargs="+",
        default=DEFAULT_SENSITIVITY_BLOCK_SIZES,
        help="Block sizes to use when --run-sensitivity is set (default: 5 10 15 21).",
    )
    return ap.parse_args()


def run_bootstrap_analysis(
    *,
    results_dir: Path,
    method: str,
    block_size: int,
    n_bootstrap: int,
    random_seed: int,
    emit_output: bool = True,
) -> dict:
    """Run one bootstrap analysis and return printable lines plus JSON-serializable results."""
    rng = np.random.default_rng(random_seed)
    results = []
    pooled_frames = []
    lines = []

    def emit(line: str = "") -> None:
        if emit_output:
            print(line)
        lines.append(line)

    emit("=" * 90)
    emit("Bootstrap Sharpe Ratio Difference Test (BL - Market)")
    emit(f"Results source: {results_dir}")
    emit(f"Config: {CONFIG} | Seed: {CONFIRM_SEED} (confirm/test) | Folds: k{'/k'.join(FOLDS)}")
    emit(f"Bootstrap iterations: {n_bootstrap:,} | CI level: {CI_LEVEL:.0%}")
    if method == "moving_block":
        emit(f"Bootstrap method: moving_block | block_size={block_size} observations (daily rows)")
    else:
        emit(f"Bootstrap method: {method}")
    emit("=" * 90)
    emit()

    # Per-fold analysis using confirm (test) data, seed 123.
    for fold in FOLDS:
        df = load_returns(results_dir=results_dir, fold=fold, seed=CONFIRM_SEED, split="confirm")
        fold_df = df[["date", "bl_net_logret", "mkt_net_logret"]].copy()
        fold_df["bl_net_logret"] = pd.to_numeric(fold_df["bl_net_logret"], errors="coerce")
        fold_df["mkt_net_logret"] = pd.to_numeric(fold_df["mkt_net_logret"], errors="coerce")
        fold_df = fold_df.dropna(subset=["date", "bl_net_logret", "mkt_net_logret"]).copy()
        # Moving-block bootstrap assumes temporal ordering.
        fold_df = fold_df.sort_values("date").reset_index(drop=True)
        fold_df["fold_rank"] = int(fold)
        bl_rets = fold_df["bl_net_logret"].to_numpy()
        mkt_rets = fold_df["mkt_net_logret"].to_numpy()

        res = bootstrap_sharpe_diff(
            bl_rets,
            mkt_rets,
            n_boot=n_bootstrap,
            rng=rng,
            method=method,
            block_size=block_size,
        )
        res["fold"] = f"k{fold}"
        res["n_periods"] = len(bl_rets)
        results.append(res)
        pooled_frames.append(fold_df)

    # Pooled cross-fold test on unique dates (dedupe overlapping fold windows).
    pooled_unique = build_unique_date_pool(pooled_frames)
    pooled_bl = pooled_unique["bl_net_logret"].to_numpy()
    pooled_mkt = pooled_unique["mkt_net_logret"].to_numpy()
    pooled_res = bootstrap_sharpe_diff(
        pooled_bl,
        pooled_mkt,
        n_boot=n_bootstrap,
        rng=rng,
        method=method,
        block_size=block_size,
    )
    pooled_res["fold"] = "Pooled"
    pooled_res["n_periods"] = int(len(pooled_bl))
    pooled_res["n_raw_rows"] = int(sum(len(f) for f in pooled_frames))
    pooled_res["pooling_method"] = "unique_date_latest_fold"
    results.append(pooled_res)

    # Print results table.
    header = f"{'Fold':<8} {'N':>5} {'BL Sharpe':>10} {'MKT Sharpe':>11} {'D.Sharpe':>9} {'95% CI':>20} {'p-value':>10}"
    sep = "-" * len(header)
    emit(header)
    emit(sep)
    for r in results:
        ci_str = f"[{r['ci_lower']:+.4f}, {r['ci_upper']:+.4f}]"
        p_str = f"{r['p_value']:.4f}" if r["p_value"] > 0 else "<0.0001"
        line = f"{r['fold']:<8} {r['n_periods']:>5} {r['observed_bl_sharpe']:>10.4f} {r['observed_mkt_sharpe']:>11.4f} {r['observed_diff']:>+9.4f} {ci_str:>20} {p_str:>10}"
        emit(line)
        if r["fold"] == f"k{FOLDS[-1]}":
            emit(sep)
    emit()

    # Summary.
    fold_results = [r for r in results if r["fold"] != "Pooled"]
    all_positive = all(r["ci_lower"] > 0 for r in fold_results)
    sig_folds = sum(1 for r in fold_results if r["p_value"] < 0.05)
    summary_lines = [
        "Summary:",
        f"  Folds with p < 0.05: {sig_folds}/{len(fold_results)}",
        f"  All fold CIs exclude zero: {all_positive}",
        f"  Pooled raw rows before dedupe: {pooled_res['n_raw_rows']}",
        f"  Pooled unique dates used: {pooled_res['n_periods']}",
        f"  Pooled method: {pooled_res['pooling_method']}",
        f"  Bootstrap method: {method}",
        f"  Block size: {block_size} observations (daily rows)" if method == "moving_block" else "  Block size: n/a",
        f"  Pooled Sharpe difference: {pooled_res['observed_diff']:+.4f}",
        f"  Pooled 95% CI: [{pooled_res['ci_lower']:+.4f}, {pooled_res['ci_upper']:+.4f}]",
        f"  Pooled p-value: {pooled_res['p_value']:.4f}" if pooled_res["p_value"] > 0 else "  Pooled p-value: <0.0001",
    ]
    for s in summary_lines:
        emit(s)

    json_results = []
    for r in results:
        jr = {k: v for k, v in r.items() if k != "boot_diffs"}
        jr["ci_level"] = CI_LEVEL
        jr["n_bootstrap"] = n_bootstrap
        jr["bootstrap_method"] = method
        jr["block_size"] = block_size if method == "moving_block" else None
        jr["random_seed"] = random_seed
        json_results.append(jr)

    return {
        "lines": lines,
        "json_results": json_results,
        "pooled_result": pooled_res,
        "sig_folds": sig_folds,
    }


def save_run_outputs(out_dir: Path, payload: dict, suffix: str = "") -> tuple[Path, Path]:
    """Save one run's text and JSON outputs; optional suffix allows multi-run output files."""
    stem = "bootstrap_results" if not suffix else f"bootstrap_results_{suffix}"
    output_path = out_dir / f"{stem}.txt"
    json_path = out_dir / f"{stem}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(payload["lines"]) + "\n")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload["json_results"], f, indent=2)
    return output_path, json_path


def main():
    args = parse_args()
    results_dir = resolve_results_dir(RESULTS_ROOT, args.results_date)
    if args.n_bootstrap <= 0:
        raise ValueError("--n-bootstrap must be a positive integer.")
    if args.block_size <= 0:
        raise ValueError("--block-size must be a positive integer.")

    out_dir = results_dir / "bootstrap_sharpe_significance"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.run_sensitivity:
        payload = run_bootstrap_analysis(
            results_dir=results_dir,
            method=args.bootstrap_method,
            block_size=args.block_size,
            n_bootstrap=args.n_bootstrap,
            random_seed=args.random_seed,
            emit_output=True,
        )
        output_path, json_path = save_run_outputs(out_dir, payload)
        print(f"\nResults saved to {output_path}")
        print(f"JSON saved to {json_path}")
        return

    if args.bootstrap_method != "moving_block":
        raise ValueError("--run-sensitivity requires --bootstrap-method moving_block.")
    block_sizes = []
    for b in args.sensitivity_block_sizes:
        if b <= 0:
            raise ValueError("--sensitivity-block-sizes must all be positive integers.")
        if b not in block_sizes:
            block_sizes.append(int(b))

    sensitivity_rows = []
    for b in block_sizes:
        payload = run_bootstrap_analysis(
            results_dir=results_dir,
            method=args.bootstrap_method,
            block_size=b,
            n_bootstrap=args.n_bootstrap,
            random_seed=args.random_seed,
            emit_output=True,
        )
        suffix = f"b{b}"
        output_path, json_path = save_run_outputs(out_dir, payload, suffix=suffix)
        pooled = payload["pooled_result"]
        sensitivity_rows.append(
            {
                "block_size": b,
                "pooled_diff": float(pooled["observed_diff"]),
                "pooled_ci_lower": float(pooled["ci_lower"]),
                "pooled_ci_upper": float(pooled["ci_upper"]),
                "pooled_p_value": float(pooled["p_value"]),
                "significant_folds_5pct": int(payload["sig_folds"]),
            }
        )
        print(f"\nSaved run for block_size={b}: {output_path.name}, {json_path.name}\n")

    header = f"{'Block':>5} {'Pooled D.Sharpe':>16} {'95% CI':>20} {'p-value':>10} {'Sig folds':>10}"
    sep = "-" * len(header)
    summary_lines = [
        "Sensitivity Summary (moving-block):",
        header,
        sep,
    ]
    for row in sensitivity_rows:
        ci = f"[{row['pooled_ci_lower']:+.4f}, {row['pooled_ci_upper']:+.4f}]"
        p_str = f"{row['pooled_p_value']:.4f}" if row["pooled_p_value"] > 0 else "<0.0001"
        summary_lines.append(
            f"{row['block_size']:>5} {row['pooled_diff']:>+16.4f} {ci:>20} {p_str:>10} {row['significant_folds_5pct']:>6}/{len(FOLDS):<3}"
        )
    print("\n" + "\n".join(summary_lines))

    sensitivity_txt = out_dir / "bootstrap_sensitivity_summary.txt"
    sensitivity_json = out_dir / "bootstrap_sensitivity_summary.json"
    with open(sensitivity_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")
    with open(sensitivity_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "bootstrap_method": args.bootstrap_method,
                "n_bootstrap": args.n_bootstrap,
                "random_seed": args.random_seed,
                "block_sizes": block_sizes,
                "rows": sensitivity_rows,
            },
            f,
            indent=2,
        )
    print(f"\nSensitivity summary saved to {sensitivity_txt}")
    print(f"Sensitivity JSON saved to {sensitivity_json}")


if __name__ == "__main__":
    main()
