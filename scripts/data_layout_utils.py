#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import pyarrow.parquet as pq  # type: ignore
except Exception:  # pragma: no cover
    pq = None


HASH_ALGO = "sha256"
MANIFEST_SCHEMA_VERSION = "v1"
BUNDLE_MANIFEST_FILENAME = "bundle_manifest.json"
CANONICAL_MANIFEST_FILENAME = "download_manifest.json"
SUCCESS_SENTINEL = "SUCCESS"
LATEST_POINTER = "LATEST"

MANAGED_CANONICAL_FILES = [
    "stock_prices.parquet",
    "stock_shares_outstanding.parquet",
    "stock_profile.parquet",
    "stock_split_events.parquet",
    "stock_dividend_events.parquet",
    "daily_treasury_yield.parquet",
    "exchange_rate.parquet",
    "stock_sec_filing.parquet",
    "company_tickers.json",
    "download_manifest.json",
]
MANAGED_CANONICAL_PARQUETS = [x for x in MANAGED_CANONICAL_FILES if x.endswith(".parquet")]

CORE_REQUIRED_FILES = [
    "stock_prices.parquet",
    "stock_profile.parquet",
    "download_manifest.json",
]
CORE_RECOMMENDED_FILES = [
    "stock_shares_outstanding.parquet",
]
OPTIONAL_CANONICAL_TABLES = [
    "stock_split_events.parquet",
    "stock_dividend_events.parquet",
    "daily_treasury_yield.parquet",
    "exchange_rate.parquet",
    "stock_sec_filing.parquet",
    "company_tickers.json",
]

DATE_COL_BY_FILE: Dict[str, List[str]] = {
    "stock_prices.parquet": ["report_date", "date"],
    "stock_profile.parquet": ["report_date", "date"],
    "stock_shares_outstanding.parquet": ["report_date", "date"],
    "stock_statement.parquet": ["public_date", "report_date", "datadate", "date"],
    "stock_split_events.parquet": ["report_date", "date", "ex_date"],
    "stock_dividend_events.parquet": ["report_date", "date", "ex_date"],
    "daily_treasury_yield.parquet": ["report_date", "date"],
    "exchange_rate.parquet": ["report_date", "date"],
    "stock_sec_filing.parquet": [
        "filing_date",
        "accepted_date_time",
        "accepted_date",
        "filed_at",
        "report_date",
        "date",
    ],
}


def utc_now_z() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Target already exists and is immutable by policy: {path}")
    ensure_dir(path)


def is_basename_path(value: str) -> bool:
    s = str(value or "").strip()
    if not s:
        return False
    if "/" in s or "\\" in s:
        return False
    p = Path(s)
    if p.is_absolute():
        return False
    if s in {".", ".."}:
        return False
    return p.name == s


def validate_basename_path(value: str, field: str = "path") -> str:
    s = str(value or "").strip()
    if not is_basename_path(s):
        raise ValueError(f"Invalid {field} '{value}'. files[].path must be basename-only.")
    return s


def hash_file(path: Path, algo: str = HASH_ALGO) -> str:
    if algo != HASH_ALGO:
        raise ValueError(f"Unsupported hash algorithm: {algo}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    ensure_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(payload)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    os.replace(str(tmp), str(path))


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False))


def write_latest_pointer(root_dir: Path, bundle_id: str) -> None:
    ensure_dir(root_dir)
    atomic_write_text(root_dir / LATEST_POINTER, str(bundle_id).strip() + "\n")


def read_latest_pointer(root_dir: Path) -> Optional[str]:
    p = root_dir / LATEST_POINTER
    if not p.exists():
        return None
    txt = p.read_text(encoding="utf-8", errors="ignore").strip()
    return txt or None


def generate_bundle_id(prefix: str, parent_dir: Path, explicit: Optional[str] = None) -> str:
    ensure_dir(parent_dir)
    if explicit:
        bid = str(explicit).strip()
        if not bid:
            raise ValueError("Bundle id cannot be blank.")
        return bid
    base = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    bid = f"{prefix}_{base}"
    if not (parent_dir / bid).exists():
        return bid
    i = 1
    while True:
        cand = f"{bid}_{i:02d}"
        if not (parent_dir / cand).exists():
            return cand
        i += 1


def copy_files_to_bundle(files: Iterable[Path], bundle_dir: Path) -> List[Path]:
    ensure_dir(bundle_dir)
    copied: List[Path] = []
    for src in files:
        if not src.exists() or not src.is_file():
            continue
        name = src.name
        validate_basename_path(name)
        dst = bundle_dir / name
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def _coerce_date_bounds(
    path: Path,
    candidates: Sequence[str],
    available_cols: Optional[Sequence[str]] = None,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    if not candidates:
        return None, None, None

    cols: List[str] = [str(c) for c in (available_cols or [])]
    if not cols:
        if pq is not None:
            try:
                pf = pq.ParquetFile(str(path))
                cols = [str(f.name) for f in pf.schema_arrow]
            except Exception:
                cols = []
        if not cols:
            try:
                cols = [str(c) for c in pd.read_parquet(path).columns]
            except Exception:
                cols = []

    colset = set(cols)
    found = next((c for c in candidates if c in colset), None)
    if found is None:
        return None, None, f"date column not found among {list(candidates)}"
    try:
        s = pd.read_parquet(path, columns=[found])[found]
        s = pd.to_datetime(s, errors="coerce").dropna()
        if s.empty:
            return None, None, None
        return pd.Timestamp(s.min()).strftime("%Y-%m-%d"), pd.Timestamp(s.max()).strftime("%Y-%m-%d"), None
    except Exception as exc:
        return None, None, f"date bounds extraction failed on '{found}': {exc}"


def _parquet_schema(path: Path) -> Tuple[Optional[int], Optional[int], List[str], Dict[str, str], Optional[str]]:
    if pq is not None:
        try:
            pf = pq.ParquetFile(str(path))
            schema = pf.schema_arrow
            cols = [f.name for f in schema]
            dtypes = {f.name: str(f.type) for f in schema}
            return int(pf.metadata.num_rows), len(cols), cols, dtypes, None
        except Exception as exc:
            return None, None, [], {}, f"pyarrow schema read failed: {exc}"
    try:
        df = pd.read_parquet(path)
        cols = list(df.columns)
        dtypes = {c: str(df[c].dtype) for c in cols}
        return int(df.shape[0]), int(df.shape[1]), cols, dtypes, None
    except Exception as exc:
        return None, None, [], {}, f"pandas schema read failed: {exc}"


def build_manifest_file_entry(path: Path, date_cols: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    basename = validate_basename_path(path.name, field="files[].path")
    rows, cols_n, cols, dtypes, schema_warning = _parquet_schema(path) if basename.endswith(".parquet") else (
        None,
        None,
        [],
        {},
        None,
    )
    min_date = None
    max_date = None
    stats_warning = None
    if basename.endswith(".parquet"):
        cand = list(date_cols or DATE_COL_BY_FILE.get(basename, []))
        min_date, max_date, stats_warning = _coerce_date_bounds(path, cand, available_cols=cols)
    out: Dict[str, Any] = {
        "path": basename,
        "sha256": hash_file(path, algo=HASH_ALGO),
        "size_bytes": int(path.stat().st_size),
        "rows": rows,
        "cols": cols_n,
        "min_date": min_date,
        "max_date": max_date,
        "columns": cols,
        "dtypes": dtypes,
    }
    if schema_warning:
        out["schema_warning"] = schema_warning
    if stats_warning:
        out["stats_warning"] = stats_warning
    return out


def build_manifest(source: str, bundle_id: str, files: Iterable[Path], created_utc: Optional[str] = None) -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    for p in sorted(files, key=lambda x: x.name.lower()):
        if not p.exists() or not p.is_file():
            continue
        entries.append(build_manifest_file_entry(p))
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "hash_algo": HASH_ALGO,
        "source": str(source),
        "bundle_id": str(bundle_id),
        "created_utc": created_utc or utc_now_z(),
        "files": entries,
    }


def write_bundle_manifest(bundle_dir: Path, manifest: Dict[str, Any]) -> Path:
    path = bundle_dir / BUNDLE_MANIFEST_FILENAME
    write_json_atomic(path, manifest)
    return path


def write_success_sentinel(bundle_dir: Path) -> Path:
    p = bundle_dir / SUCCESS_SENTINEL
    atomic_write_text(p, "")
    return p


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_manifest_schema(manifest: Dict[str, Any], enforce_hash_algo: bool = True) -> None:
    if not isinstance(manifest, dict):
        raise ValueError("Manifest payload must be an object.")
    if str(manifest.get("schema_version")) != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported manifest schema_version: {manifest.get('schema_version')}")
    algo = str(manifest.get("hash_algo"))
    if enforce_hash_algo and algo != HASH_ALGO:
        raise ValueError(f"Unsupported hash_algo '{algo}'. Expected '{HASH_ALGO}'.")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError("Manifest files must be a list.")
    for i, e in enumerate(files):
        if not isinstance(e, dict):
            raise ValueError(f"Manifest files[{i}] must be object.")
        path = validate_basename_path(str(e.get("path", "")), field=f"files[{i}].path")
        if "sha256" not in e:
            raise ValueError(f"Manifest files[{i}] missing sha256 for {path}.")


def load_manifest(path: Path, enforce_hash_algo: bool = True) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    payload = load_json(path)
    validate_manifest_schema(payload, enforce_hash_algo=enforce_hash_algo)
    return payload


def verify_manifest_files(manifest: Dict[str, Any], root_dir: Path) -> List[str]:
    errs: List[str] = []
    for e in manifest.get("files", []):
        p = root_dir / str(e["path"])
        if not p.exists():
            errs.append(f"missing file: {p}")
            continue
        got = hash_file(p, algo=HASH_ALGO)
        exp = str(e.get("sha256", ""))
        if got != exp:
            errs.append(f"hash mismatch: {p} expected={exp} got={got}")
    return errs


def canonical_exists(data_dir: Path) -> bool:
    for name in MANAGED_CANONICAL_PARQUETS:
        if (data_dir / name).exists():
            return True
    return False


def canonical_managed_paths(data_dir: Path) -> List[Path]:
    return [data_dir / x for x in MANAGED_CANONICAL_FILES]
