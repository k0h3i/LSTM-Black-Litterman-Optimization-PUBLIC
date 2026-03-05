#!/usr/bin/env python3
from __future__ import annotations

import json
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Set

import pandas as pd

from split_spec_utils import file_sha1

PHASE_LABEL = "phase1_equity_factor_reset"
PHASE_EPOCH = "2026-phase1-reset"
DEFAULT_SOURCE_ID = "defeatbeta/yahoo-finance-data"


def _normalize_path_string(p: Path) -> str:
    return p.as_posix()


def path_to_project_rel(project_root: Path, p: Path) -> str:
    root = project_root.expanduser().resolve()
    pp = p.expanduser()
    if not pp.is_absolute():
        pp = root / pp
    pp = pp.resolve()
    try:
        return _normalize_path_string(pp.relative_to(root))
    except Exception:
        return _normalize_path_string(pp)


def path_to_project_rel_or_fail(project_root: Path, p: Path, field_name: str) -> str:
    root = project_root.expanduser().resolve()
    pp = p.expanduser()
    if not pp.is_absolute():
        pp = root / pp
    pp = pp.resolve()
    try:
        return _normalize_path_string(pp.relative_to(root))
    except Exception as exc:
        raise ValueError(
            f"{field_name} must be under project root for project-relative serialization. "
            f"project_root={root} value={pp}"
        ) from exc


def resolve_maybe_relative(project_root: Path, s: str) -> Path:
    p = Path(str(s).strip())
    if not p.is_absolute():
        p = project_root / p
    return p.expanduser().resolve()


def resolve_path_relative_to_project(project_root: Path, maybe_path: str) -> Path:
    return resolve_maybe_relative(project_root, maybe_path)


def normalize_symbol_list(symbols: Iterable[str]) -> List[str]:
    out: List[str] = []
    for s in symbols:
        if not isinstance(s, str):
            continue
        t = s.strip().upper()
        if t:
            out.append(t)
    seen = set()
    uniq: List[str] = []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def read_symbols_file(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    blob = " ".join(lines)
    tokens = re.split(r"[,\s]+", blob)
    syms = normalize_symbol_list(tokens)
    if not syms:
        raise ValueError(f"No symbols parsed from symbols file: {path}")
    return syms


def resolve_symbols_file(project_root: Path, symbols_file_arg: str) -> Path:
    p = resolve_path_relative_to_project(project_root, symbols_file_arg)
    if not p.exists():
        raise FileNotFoundError(f"--symbols-file not found: {p}")
    return p


def resolve_canonical_symbols_file(symbols_file_path: Path) -> Path:
    """Resolve canonical symbols manifest path."""
    return symbols_file_path.expanduser().resolve()


def load_symbols_manifest(project_root: Path, symbols_file_arg: str) -> Dict:
    p_requested = resolve_symbols_file(project_root, symbols_file_arg)
    p_canonical = resolve_canonical_symbols_file(p_requested)
    syms_requested = read_symbols_file(p_requested)
    syms = read_symbols_file(p_canonical)
    req_sha1 = file_sha1(p_requested)
    can_sha1 = file_sha1(p_canonical)
    p_requested_rel = path_to_project_rel_or_fail(project_root, p_requested, "symbols_file_requested_path")
    p_canonical_rel = path_to_project_rel_or_fail(project_root, p_canonical, "symbols_file_canonical_path")
    return {
        "path_style": "project_relative_v1",
        "symbols_file_path": p_requested_rel,
        "symbols_file_requested_path": p_requested_rel,
        "symbols_file_requested_sha1": req_sha1,
        "symbols_file_requested_count": int(len(syms_requested)),
        "symbols_file_canonical_path": p_canonical_rel,
        "symbols_file_sha1": can_sha1,
        "symbols_count": int(len(syms)),
        "symbols_file_alias_mismatch": bool(req_sha1 != can_sha1),
        "symbols": syms,
    }


def load_data_version(project_root: Path) -> Dict:
    spec_path = project_root / "spec.json"
    update_time = None
    source_id = DEFAULT_SOURCE_ID
    dataset_revision = None
    hf_commit_hash = None
    if spec_path.exists():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            update_time = spec.get("update_time")
            source_id = (
                spec.get("source_id")
                or spec.get("repo_id")
                or spec.get("dataset_id")
                or DEFAULT_SOURCE_ID
            )
            dataset_revision = (
                spec.get("dataset_revision")
                or spec.get("revision")
                or spec.get("hf_commit_hash")
                or spec.get("commit_hash")
            )
            hf_commit_hash = spec.get("hf_commit_hash") or spec.get("commit_hash")
        except Exception:
            update_time = None
            source_id = DEFAULT_SOURCE_ID
            dataset_revision = None
            hf_commit_hash = None
    return {
        "phase_label": PHASE_LABEL,
        "phase_epoch": PHASE_EPOCH,
        "path_style": "project_relative_v1",
        "source_id": source_id,
        "data_version": update_time,
        "dataset_revision": dataset_revision,
        "spec_path": path_to_project_rel(project_root, spec_path),
        "hf_commit_hash": hf_commit_hash,
    }


def _parse_utc_datetime(value: object) -> datetime | None:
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


def load_download_manifest(project_root: Path, max_age_days: int = 30) -> Dict:
    path = project_root / "data" / "download_manifest.json"
    meta = {
        "path_style": "project_relative_v1",
        "download_manifest_path": path_to_project_rel(project_root, path),
        "download_manifest_exists": False,
        "download_manifest_stale": False,
        "download_manifest_age_days": None,
        "download_manifest_warning": "download_manifest.json not found; run python scripts\\download_data.py",
        "download_time_utc": None,
        "resolved_revision": None,
        "source_id": DEFAULT_SOURCE_ID,
        "schema_version": None,
        "hash_algo": None,
        "blocking_errors": [],
        "warnings": [],
        "file_count": 0,
    }
    if not path.exists():
        meta["blocking_errors"] = ["download manifest missing"]
        return meta
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        meta["download_manifest_exists"] = True
        meta["blocking_errors"] = [f"download_manifest.json unreadable: {exc}"]
        meta["download_manifest_warning"] = meta["blocking_errors"][0]
        return meta

    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(payload, dict):
        errors.append("download manifest payload must be a JSON object")
        payload = {}
    schema_version = str(payload.get("schema_version", ""))
    hash_algo = str(payload.get("hash_algo", ""))
    files = payload.get("files")
    if schema_version != "v1":
        errors.append(f"unsupported manifest schema_version='{schema_version}' (expected 'v1')")
    if hash_algo != "sha256":
        errors.append(f"unsupported manifest hash_algo='{hash_algo}' (expected 'sha256')")
    if not isinstance(files, list):
        errors.append("manifest field 'files' must be a list")
        files = []

    meta.update(
        {
            "download_manifest_exists": True,
            "download_time_utc": payload.get("created_utc"),
            "resolved_revision": payload.get("bundle_id"),
            "source_id": payload.get("source") or DEFAULT_SOURCE_ID,
            "schema_version": schema_version,
            "hash_algo": hash_algo,
            "file_count": int(len(files)),
        }
    )

    for i, entry in enumerate(files):
        if not isinstance(entry, dict):
            errors.append(f"files[{i}] is not an object")
            continue
        raw_name = str(entry.get("path", ""))
        if not raw_name or "/" in raw_name or "\\" in raw_name or Path(raw_name).name != raw_name:
            errors.append(f"invalid files[{i}].path='{raw_name}' (must be basename-only)")
            continue
        fp = project_root / "data" / raw_name
        if not fp.exists():
            errors.append(f"missing manifest-listed file: {fp}")
            continue
        expected = str(entry.get("sha256", ""))
        if not expected:
            errors.append(f"missing sha256 for files[{i}]='{raw_name}'")
            continue
        got = _sha256_file(fp)
        if got != expected:
            errors.append(f"hash mismatch for {raw_name}: expected={expected} got={got}")

    for req in ["stock_prices.parquet", "stock_profile.parquet"]:
        if req not in [str(e.get("path")) for e in files if isinstance(e, dict)]:
            errors.append(f"missing required manifest entry: {req}")
    if "stock_shares_outstanding.parquet" not in [str(e.get("path")) for e in files if isinstance(e, dict)]:
        warnings.append("recommended table missing from manifest: stock_shares_outstanding.parquet")

    dt = _parse_utc_datetime(meta["download_time_utc"])
    if dt is None:
        errors.append("manifest created_utc missing/invalid")
    else:
        if max_age_days is not None and int(max_age_days) > 0:
            age_days = (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0
            stale = age_days > float(max_age_days)
            meta["download_manifest_age_days"] = float(age_days)
            meta["download_manifest_stale"] = bool(stale)
            if stale:
                warnings.append(
                    f"download_manifest.json is stale ({age_days:.1f} days old > {max_age_days} day threshold)."
                )

    meta["blocking_errors"] = errors
    meta["warnings"] = warnings
    if errors or warnings:
        meta["download_manifest_warning"] = "; ".join(errors + warnings)
    else:
        meta["download_manifest_warning"] = ""
    return meta


def download_manifest_issues(download_meta: Dict) -> List[str]:
    issues: List[str] = []
    for e in download_meta.get("blocking_errors", []) or []:
        issues.append(str(e))
    if bool(download_meta.get("download_manifest_stale")):
        issues.append(str(download_meta.get("download_manifest_warning") or "download manifest stale"))
    return issues


def panel_coverage_fingerprint(df: pd.DataFrame, symbol_col: str = "symbol", date_col: str = "date") -> Dict[str, object]:
    if symbol_col not in df.columns or date_col not in df.columns:
        raise ValueError(f"panel_coverage_fingerprint requires columns '{symbol_col}' and '{date_col}'.")

    z = df[[symbol_col, date_col]].copy()
    z[symbol_col] = z[symbol_col].astype(str).str.upper().str.strip()
    z[date_col] = pd.to_datetime(z[date_col], errors="coerce").dt.normalize()
    z = z[(z[symbol_col] != "") & z[date_col].notna()].drop_duplicates([symbol_col, date_col]).sort_values([symbol_col, date_col])
    if z.empty:
        return {
            "coverage_sha1": "",
            "date_min": None,
            "date_max": None,
            "n_symbols": 0,
            "n_dates": 0,
            "n_symbol_date_pairs": 0,
        }

    h = hashlib.sha1()
    for sym, dt in z[[symbol_col, date_col]].itertuples(index=False, name=None):
        h.update(f"{sym}|{pd.Timestamp(dt).strftime('%Y-%m-%d')}\n".encode("utf-8"))

    return {
        "coverage_sha1": h.hexdigest(),
        "date_min": pd.Timestamp(z[date_col].min()).strftime("%Y-%m-%d"),
        "date_max": pd.Timestamp(z[date_col].max()).strftime("%Y-%m-%d"),
        "n_symbols": int(z[symbol_col].nunique()),
        "n_dates": int(z[date_col].nunique()),
        "n_symbol_date_pairs": int(z.shape[0]),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_deprecation_policy(project_root: Path) -> Dict:
    policy_path = project_root / "configs" / "deprecation_policy.json"
    policy = {
        "etf_backtest_status": "active",
        "replacement_entrypoint": "src/backtest_bl_factor_monthly.py",
        "migration_note_path": None,
        "policy_path": path_to_project_rel(project_root, policy_path),
    }
    if policy_path.exists():
        try:
            user_policy = json.loads(policy_path.read_text(encoding="utf-8"))
            if isinstance(user_policy, dict):
                policy.update(user_policy)
        except Exception:
            pass

    status = str(policy.get("etf_backtest_status", "active")).strip().lower()
    if status not in {"active", "deprecated", "retired"}:
        status = "active"
    policy["etf_backtest_status"] = status
    policy["path_style"] = "project_relative_v1"
    policy["policy_path"] = path_to_project_rel(project_root, policy_path)
    return policy


def symbols_set_from_manifest(manifest: Dict) -> Set[str]:
    vals = manifest.get("symbols", [])
    return set(normalize_symbol_list(vals))
