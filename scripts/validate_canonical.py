#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
try:
    import pyarrow.parquet as pq  # type: ignore
except Exception:  # pragma: no cover
    pq = None

from data_layout_utils import (
    CANONICAL_MANIFEST_FILENAME,
    CORE_REQUIRED_FILES,
    CORE_RECOMMENDED_FILES,
    HASH_ALGO,
    OPTIONAL_CANONICAL_TABLES,
    load_manifest,
    verify_manifest_files,
)


UNIQUE_KEY_ORDER: List[Tuple[str, str]] = [
    ("permno", "report_date"),
    ("symbol", "report_date"),
    ("permno", "date"),
    ("symbol", "date"),
]

REQUIRED_COLUMNS_BY_FILE: Dict[str, List[Sequence[str]]] = {
    "stock_prices.parquet": [["symbol"], ["report_date", "date"], ["close"], ["volume"]],
    "stock_profile.parquet": [["symbol"]],
    "stock_shares_outstanding.parquet": [["symbol"], ["report_date", "date"], ["shares_outstanding"]],
    "stock_split_events.parquet": [["symbol"], ["report_date", "date", "ex_date"]],
    "stock_dividend_events.parquet": [["symbol"], ["report_date", "date", "ex_date"]],
    "daily_treasury_yield.parquet": [
        ["report_date", "date"],
        ["bc3_month", "bc6_month", "bc1_year", "bc2_year", "bc5_year", "bc10_year", "bc30_year"],
    ],
    "exchange_rate.parquet": [["symbol"], ["report_date", "date"], ["open"], ["close"], ["high"], ["low"]],
    "stock_sec_filing.parquet": [
        ["symbol", "ticker"],
        ["report_date", "date", "filing_date", "filed_at", "accepted_date", "accepted_date_time"],
        ["form", "form_type", "filing_type", "type"],
    ],
}


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate canonical data/* against strict manifest/hash/schema checks.")
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--manifest-path", type=str, default=f"data/{CANONICAL_MANIFEST_FILENAME}")
    return p.parse_args()


def _check_required_cols(table_name: str, columns: Iterable[str]) -> List[str]:
    cols = set(str(c) for c in columns)
    errs: List[str] = []
    req_sets = REQUIRED_COLUMNS_BY_FILE.get(table_name, [])
    for req in req_sets:
        found = any(c in cols for c in req)
        if not found:
            errs.append(f"{table_name} missing required columns group: one of {list(req)}")
    return errs


def _list_table_columns(path: Path) -> List[str]:
    # Prefer parquet metadata so we don't load full tables.
    if pq is not None:
        try:
            pf = pq.ParquetFile(str(path))
            return [str(f.name) for f in pf.schema_arrow]
        except Exception:
            pass
    # Fallback to pandas load if parquet metadata path is unavailable.
    try:
        return [str(c) for c in pd.read_parquet(path).columns]
    except Exception:
        return []


def _pick_unique_key(columns: Iterable[str]) -> Optional[Tuple[str, str]]:
    cols = set(str(c) for c in columns)
    for a, b in UNIQUE_KEY_ORDER:
        if a in cols and b in cols:
            return a, b
    return None


def _check_uniqueness(path: Path, key_cols: Tuple[str, str]) -> Optional[str]:
    a, b = key_cols
    df = pd.read_parquet(path, columns=[a, b]).copy()
    if b in {"report_date", "date", "ex_date"}:
        df[b] = pd.to_datetime(df[b], errors="coerce").dt.normalize()
    dup = df.duplicated(subset=[a, b], keep=False)
    n_dup = int(dup.sum())
    if n_dup > 0:
        return f"{path.name} uniqueness violation on ({a}, {b}): {n_dup} duplicate rows."
    return None


def main() -> None:
    args = parse_args()
    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()
    manifest_path = (project_root / args.manifest_path).resolve() if not Path(args.manifest_path).is_absolute() else Path(args.manifest_path).resolve()
    data_dir = project_root / "data"

    payload = load_manifest(manifest_path, enforce_hash_algo=True)
    if str(payload.get("hash_algo")) != HASH_ALGO:
        raise ValueError(f"Unsupported hash algorithm in manifest: {payload.get('hash_algo')}")

    errs: List[str] = []
    warns: List[str] = []

    f_map = {str(e.get("path")): e for e in payload.get("files", []) if isinstance(e, dict)}

    for req in CORE_REQUIRED_FILES:
        if req == "download_manifest.json":
            continue
        if req not in f_map:
            errs.append(f"Missing required canonical manifest entry: {req}")
    for rec in CORE_RECOMMENDED_FILES:
        if rec not in f_map:
            warns.append(f"Recommended table missing from manifest: {rec}")

    errs.extend(verify_manifest_files(payload, data_dir))

    for entry in payload.get("files", []):
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("path", ""))
        path = data_dir / name
        if not path.exists() or path.suffix.lower() != ".parquet":
            continue

        # Validate schema constraints for known tables.
        if name in REQUIRED_COLUMNS_BY_FILE:
            try:
                cols = _list_table_columns(path)
            except Exception as exc:
                errs.append(f"{name} column introspection failed: {exc}")
                continue
            errs.extend(_check_required_cols(name, cols))

            key = _pick_unique_key(cols)
            if key is None:
                warns.append(f"{name}: no recognized key columns for uniqueness check.")
            else:
                print(f"[validate] {name} uniqueness key: ({key[0]}, {key[1]})")
                msg = _check_uniqueness(path, key)
                if msg:
                    if name in OPTIONAL_CANONICAL_TABLES:
                        warns.append(f"{msg} (optional table; non-blocking)")
                    else:
                        errs.append(msg)

    # Optional tables are validate-if-present only.
    for opt in OPTIONAL_CANONICAL_TABLES:
        if opt not in f_map:
            continue
        if not (data_dir / opt).exists():
            errs.append(f"Optional manifest-listed table missing on disk: {opt}")

    if warns:
        for w in warns:
            print(f"[warn] {w}")

    if errs:
        raise SystemExit(
            "Canonical validation failed:\n" + "\n".join(f"- {e}" for e in errs)
        )

    print(f"Canonical validation passed: {manifest_path}")
    print(f"source={payload.get('source')} bundle_id={payload.get('bundle_id')} hash_algo={payload.get('hash_algo')} files={len(payload.get('files', []))}")


if __name__ == "__main__":
    main()
