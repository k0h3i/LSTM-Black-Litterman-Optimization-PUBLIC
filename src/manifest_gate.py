#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


MANIFEST_SCHEMA_VERSION = "v1"
HASH_ALGO = "sha256"
CORE_REQUIRED_FILES = [
    "stock_prices.parquet",
    "stock_profile.parquet",
    "download_manifest.json",
]
CORE_RECOMMENDED_FILES = [
    "stock_shares_outstanding.parquet",
]


def _is_basename_only(s: str) -> bool:
    t = str(s or "").strip()
    if not t:
        return False
    if "/" in t or "\\" in t:
        return False
    p = Path(t)
    if p.is_absolute():
        return False
    if t in {".", ".."}:
        return False
    return p.name == t


def _parse_utc(value: object) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("download_manifest.json must be a JSON object.")
    if str(payload.get("schema_version")) != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema_version='{payload.get('schema_version')}'. "
            f"Expected '{MANIFEST_SCHEMA_VERSION}'."
        )
    if str(payload.get("hash_algo")) != HASH_ALGO:
        raise ValueError(
            f"Unsupported hash_algo='{payload.get('hash_algo')}'. Expected '{HASH_ALGO}'."
        )
    files = payload.get("files")
    if not isinstance(files, list):
        raise ValueError("Manifest field 'files' must be a list.")
    for i, e in enumerate(files):
        if not isinstance(e, dict):
            raise ValueError(f"Manifest files[{i}] must be an object.")
        raw_path = str(e.get("path", ""))
        if not _is_basename_only(raw_path):
            raise ValueError(
                f"Manifest files[{i}].path must be basename-only. Got '{raw_path}'."
            )
        if "sha256" not in e:
            raise ValueError(f"Manifest files[{i}] missing sha256.")
    return payload


def _manifest_file_map(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for e in payload.get("files", []):
        out[str(e["path"])] = e
    return out


def _verify_hashes(payload: Dict[str, Any], data_dir: Path) -> List[str]:
    errs: List[str] = []
    for e in payload.get("files", []):
        fpath = data_dir / str(e["path"])
        if not fpath.exists():
            errs.append(f"Missing manifest-listed file: {fpath}")
            continue
        got = _sha256(fpath)
        exp = str(e.get("sha256", ""))
        if got != exp:
            errs.append(
                f"Hash mismatch for {fpath.name}: expected={exp} got={got}"
            )
    return errs


def gate_canonical(
    manifest_path: Path,
    allow_missing_manifest: bool = False,
    require_fresh: bool = False,
    max_age_days: Optional[int] = 30,
    required_files: Optional[Iterable[str]] = None,
    recommended_files: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Validate canonical manifest + file hashes.
    Returns (download_meta_like_dict, warnings).
    Raises ValueError on blocking errors.
    """
    req = list(required_files or CORE_REQUIRED_FILES)
    rec = list(recommended_files or CORE_RECOMMENDED_FILES)
    data_dir = manifest_path.parent

    meta: Dict[str, Any] = {
        "path_style": "project_relative_v1",
        "download_manifest_path": str(manifest_path),
        "download_manifest_exists": bool(manifest_path.exists()),
        "download_manifest_stale": False,
        "download_manifest_age_days": None,
        "download_manifest_warning": "",
        "download_time_utc": None,
        "resolved_revision": None,
        "source_id": None,
        "file_count": 0,
        "manifest_schema_version": None,
        "hash_algo": None,
    }
    warnings: List[str] = []
    blocking: List[str] = []

    if not manifest_path.exists():
        msg = (
            f"Canonical manifest missing: {manifest_path}. "
            "Materialize canonical first (scripts/materialize_canonical.py)."
        )
        if allow_missing_manifest:
            warnings.append(msg)
            meta["download_manifest_warning"] = msg
            meta["download_manifest_stale"] = True
            return meta, warnings
        raise ValueError(msg)

    try:
        payload = _load_manifest(manifest_path)
    except Exception as exc:
        raise ValueError(
            f"Invalid canonical manifest at {manifest_path}: {exc}"
        ) from exc

    f_map = _manifest_file_map(payload)
    meta["manifest_schema_version"] = payload.get("schema_version")
    meta["hash_algo"] = payload.get("hash_algo")
    meta["download_time_utc"] = payload.get("created_utc")
    meta["resolved_revision"] = payload.get("bundle_id")
    meta["source_id"] = payload.get("source")
    meta["file_count"] = int(len(payload.get("files", [])))

    for name in req:
        if name == "download_manifest.json":
            continue
        if name not in f_map:
            blocking.append(f"Missing required manifest entry: {name}")

    for name in rec:
        if name not in f_map:
            warnings.append(f"Recommended table missing from manifest: {name}")

    blocking.extend(_verify_hashes(payload, data_dir))

    created_dt = _parse_utc(payload.get("created_utc"))
    if created_dt is None:
        blocking.append("Manifest created_utc missing or invalid.")
    else:
        if max_age_days is not None and int(max_age_days) > 0:
            age_days = (datetime.now(timezone.utc) - created_dt).total_seconds() / 86400.0
            meta["download_manifest_age_days"] = float(age_days)
            stale = age_days > float(max_age_days)
            meta["download_manifest_stale"] = bool(stale)
            if stale:
                stale_msg = (
                    f"Canonical manifest is stale ({age_days:.1f} days > {int(max_age_days)} day threshold)."
                )
                if require_fresh:
                    blocking.append(stale_msg)
                else:
                    warnings.append(stale_msg)

    if blocking:
        joined = "\n".join(f"- {x}" for x in blocking)
        raise ValueError(
            "Canonical gate failed. Resolve the following issues:\n"
            f"{joined}\n"
            "Re-materialize canonical and re-run."
        )

    if warnings:
        meta["download_manifest_warning"] = "; ".join(warnings)
    return meta, warnings
