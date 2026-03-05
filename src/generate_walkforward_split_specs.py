#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

from split_spec_utils import (
    load_trading_index_from_panel,
    validate_windows,
    SplitWindows,
    to_iso_date,
)
from universe_utils import path_to_project_rel_or_fail, resolve_maybe_relative


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_panel_path(project_root: Path, universe: str, panel_name: str | None) -> Path:
    curated_dir = project_root / "curated" / universe
    if panel_name:
        p = curated_dir / f"{panel_name}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Panel not found: {p}")
        return p
    p1 = curated_dir / "panel_with_macro.parquet"
    if p1.exists():
        return p1
    p2 = curated_dir / "panel_base.parquet"
    if p2.exists():
        return p2
    raise FileNotFoundError(f"No panel found in {curated_dir}.")


def positive_int(value: str) -> int:
    v = int(value)
    if v <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return v


def ensure_output_paths_available(paths: list[Path], overwrite: bool) -> None:
    if overwrite:
        return
    existing = [p for p in paths if p.exists()]
    if not existing:
        return
    msg = "\n".join([f"  - {p}" for p in existing])
    raise FileExistsError(
        "Split-spec output path(s) already exist and overwrite is disabled.\n"
        f"{msg}\n"
        "Use --overwrite to replace existing split specs."
    )


def parse_ratio_triplet(value: str) -> Tuple[int, int, int]:
    parts = [x.strip() for x in str(value).split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("ratio must contain exactly three comma-separated integers (for example: 70,15,15).")
    try:
        vals = tuple(int(x) for x in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ratio entries must be integers.") from exc
    if any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError("ratio entries must be positive.")
    if sum(vals) != 100:
        raise argparse.ArgumentTypeError("ratio entries must sum to 100.")
    return vals


def add_shared_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--project-root", type=str, default=None)
    ap.add_argument("--universe", type=str, required=True, help="Universe folder under curated/ (for example: equity, etf).")
    ap.add_argument("--panel", type=str, default=None, help="Panel name without .parquet. Defaults to panel_with_macro/panel_base.")
    ap.add_argument(
        "--split-label-prefix",
        type=str,
        default=None,
        help="Optional label prefix. Default: wf_ratio.",
    )
    ap.add_argument("--out-dir", type=str, default="configs/splits")
    ap.add_argument("--overwrite", action="store_true", help="Allow replacing existing split spec files.")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Generate walk-forward split-spec JSON files. "
            "Mode is required: use 'ratio_anchor'."
        )
    )
    sub = ap.add_subparsers(dest="split_mode", required=True, metavar="MODE")

    ratio = sub.add_parser(
        "ratio_anchor",
        help="Time-ratio anchored split generation (wf_ratio_*).",
    )
    add_shared_args(ratio)
    ratio.add_argument("--split-ratio", type=parse_ratio_triplet, default=(70, 15, 15), help="Train/val/test ratio as A,B,C that sums to 100.")
    ratio.add_argument("--largeN-threshold", type=positive_int, default=50000)
    ratio.add_argument("--largeN-split-ratio", type=parse_ratio_triplet, default=(80, 10, 10), help="Train/val/test ratio used when eligible sample count >= --largeN-threshold.")
    ratio.add_argument("--min-val-count", type=positive_int, default=1)
    ratio.add_argument("--min-test-count", type=positive_int, default=1)
    ratio.add_argument("--horizon", type=positive_int, default=21)
    ratio.add_argument("--time-steps", type=positive_int, default=63)
    ratio.add_argument("--max-folds", type=positive_int, default=5)

    return ap


def split_label_prefix_for_mode(args: argparse.Namespace) -> str:
    if args.split_label_prefix:
        return str(args.split_label_prefix)
    return "wf_ratio"


def _ratio_for_eligible(
    *,
    eligible_count: int,
    split_ratio: Tuple[int, int, int],
    large_threshold: int,
    large_ratio: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    if int(eligible_count) >= int(large_threshold):
        return large_ratio
    return split_ratio


def _counts_from_ratio(
    *,
    eligible_count: int,
    ratio: Tuple[int, int, int],
    min_val_count: int,
    min_test_count: int,
) -> Tuple[int, int, int]:
    tr_r, va_r, te_r = ratio
    train_n = int(round(int(eligible_count) * tr_r / 100.0))
    val_n = int(round(int(eligible_count) * va_r / 100.0))
    test_n = int(eligible_count) - train_n - val_n
    if min(train_n, val_n, test_n) <= 0:
        raise ValueError(
            "Ratio-derived counts are non-positive. "
            f"eligible_count={eligible_count} ratio={list(ratio)} "
            f"counts(tr/va/te)={train_n}/{val_n}/{test_n}"
        )
    if int(val_n) < int(min_val_count) or int(test_n) < int(min_test_count):
        raise ValueError(
            "Ratio-derived counts violate minimum constraints. "
            f"eligible_count={eligible_count} ratio={list(ratio)} "
            f"counts(tr/va/te)={train_n}/{val_n}/{test_n} "
            f"min_val_count={min_val_count} min_test_count={min_test_count}. "
            "Lower min counts or adjust ratio/history."
        )
    return train_n, val_n, test_n


def run_ratio_anchor(args: argparse.Namespace, project_root: Path) -> None:
    out_dir = resolve_maybe_relative(project_root, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_path = resolve_panel_path(project_root, args.universe, args.panel)
    trading_index = load_trading_index_from_panel(panel_path)
    split_label_prefix = split_label_prefix_for_mode(args)

    reserve = int(args.horizon) + int(args.time_steps)
    n_dates = int(len(trading_index))
    if n_dates <= reserve + 3:
        raise RuntimeError(
            "Insufficient panel history for ratio split generation. "
            f"n_dates={n_dates} reserve={reserve}"
        )

    folds: list[SplitWindows] = []
    fold_meta: list[dict] = []
    end_idx = n_dates - 1
    for _ in range(int(args.max_folds)):
        eligible_count = int(end_idx + 1 - reserve)
        if eligible_count <= 2:
            break
        ratio = _ratio_for_eligible(
            eligible_count=eligible_count,
            split_ratio=args.split_ratio,
            large_threshold=int(args.largeN_threshold),
            large_ratio=args.largeN_split_ratio,
        )
        try:
            train_n, val_n, test_n = _counts_from_ratio(
                eligible_count=eligible_count,
                ratio=ratio,
                min_val_count=int(args.min_val_count),
                min_test_count=int(args.min_test_count),
            )
        except ValueError as exc:
            if folds:
                break
            raise RuntimeError(str(exc)) from exc
        if train_n <= 0:
            break

        tr_start_idx = reserve
        tr_end_idx = tr_start_idx + train_n - 1
        va_start_idx = tr_end_idx + 1
        va_end_idx = va_start_idx + val_n - 1
        te_start_idx = va_end_idx + 1
        te_end_idx = reserve + eligible_count - 1

        if te_end_idx > end_idx:
            te_end_idx = end_idx
        if te_start_idx > te_end_idx:
            break

        w = SplitWindows(
            train_start=trading_index[tr_start_idx],
            train_end=trading_index[tr_end_idx],
            val_start=trading_index[va_start_idx],
            val_end=trading_index[va_end_idx],
            test_start=trading_index[te_start_idx],
            test_end=trading_index[te_end_idx],
        )
        validate_windows(w)
        folds.append(w)
        fold_meta.append(
            {
                "eligible_count": int(eligible_count),
                "train_count": int(train_n),
                "val_count": int(val_n),
                "test_count": int(test_n),
                "ratio_used": [int(ratio[0]), int(ratio[1]), int(ratio[2])],
                "ratio_realized": [
                    float(train_n / eligible_count),
                    float(val_n / eligible_count),
                    float(test_n / eligible_count),
                ],
            }
        )

        step_days = max(1, min(int(test_n), 252))
        end_idx = end_idx - step_days
        if end_idx <= reserve:
            break

    if not folds:
        raise RuntimeError("No ratio-anchor folds generated. Check ratio/min-count/horizon/time-step settings.")

    folds = list(reversed(folds))
    fold_meta = list(reversed(fold_meta))

    manifest_path = out_dir / f"{split_label_prefix}_manifest.json"
    planned_paths = [out_dir / f"{split_label_prefix}_k{i:02d}.json" for i in range(1, len(folds) + 1)]
    planned_paths.append(manifest_path)
    ensure_output_paths_available(planned_paths, overwrite=bool(args.overwrite))

    manifest = []
    for i, (w, meta_row) in enumerate(zip(folds, fold_meta), start=1):
        split_label = f"{split_label_prefix}_k{i:02d}"
        spec = {
            "spec_version": "1.0",
            "calendar": "panel_index",
            "protocol_tag": "walkforward_ratio_anchor",
            "split_label": split_label,
            "windows": w.as_iso_dict(),
        }
        fn = out_dir / f"{split_label}.json"
        fn.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        manifest.append(
            {
                "path_style": "project_relative_v1",
                "fold": i,
                "split_label": split_label,
                "train_start": to_iso_date(w.train_start),
                "train_end": to_iso_date(w.train_end),
                "val_start": to_iso_date(w.val_start),
                "val_end": to_iso_date(w.val_end),
                "test_start": to_iso_date(w.test_start),
                "test_end": to_iso_date(w.test_end),
                "eligible_count": int(meta_row["eligible_count"]),
                "train_count": int(meta_row["train_count"]),
                "val_count": int(meta_row["val_count"]),
                "test_count": int(meta_row["test_count"]),
                "ratio_used": list(meta_row["ratio_used"]),
                "ratio_realized": list(meta_row["ratio_realized"]),
                "spec_path": path_to_project_rel_or_fail(project_root, fn, "spec_path"),
            }
        )

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Panel: {panel_path}")
    print(f"Generated folds: {len(folds)}")
    print(f"Manifest: {manifest_path}")
    for row in manifest:
        print(
            f"[{row['fold']:02d}] {row['split_label']} | "
            f"TR {row['train_start']}..{row['train_end']} | "
            f"VA {row['val_start']}..{row['val_end']} | "
            f"TE {row['test_start']}..{row['test_end']} | "
            f"counts(tr/va/te)={row['train_count']}/{row['val_count']}/{row['test_count']} "
            f"ratio_target={row['ratio_used']} ratio_realized={[round(float(x), 4) for x in row['ratio_realized']]}"
        )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()

    if args.split_mode == "ratio_anchor":
        run_ratio_anchor(args=args, project_root=project_root)
        return
    parser.error(f"Unsupported split mode: {args.split_mode}")


if __name__ == "__main__":
    main()
