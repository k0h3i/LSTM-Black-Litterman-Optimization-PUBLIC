#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from data_layout_utils import (
    BUNDLE_MANIFEST_FILENAME,
    CANONICAL_MANIFEST_FILENAME,
    CORE_REQUIRED_FILES,
    HASH_ALGO,
    LATEST_POINTER,
    MANAGED_CANONICAL_FILES,
    SUCCESS_SENTINEL,
    build_manifest,
    canonical_exists,
    ensure_clean_dir,
    ensure_dir,
    load_manifest,
    verify_manifest_files,
    read_latest_pointer,
    write_json_atomic,
)


SOURCE_DIR_NAME = {"huggingface": "huggingface", "wrds": "wrds"}


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def _timestamp_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _resolve_bundle_id(raw_source_dir: Path, bundle_id: Optional[str], latest: bool) -> str:
    if latest:
        v = read_latest_pointer(raw_source_dir)
        if not v:
            raise FileNotFoundError(f"{LATEST_POINTER} pointer missing/empty in {raw_source_dir}")
        return v
    if not bundle_id:
        raise ValueError("Provide --bundle-id or --latest.")
    return str(bundle_id).strip()


def _verify_raw_bundle(bundle_dir: Path, verify_hashes: bool) -> Dict:
    manifest_path = bundle_dir / BUNDLE_MANIFEST_FILENAME
    manifest = load_manifest(manifest_path, enforce_hash_algo=True)
    if verify_hashes:
        if not (bundle_dir / SUCCESS_SENTINEL).exists():
            raise FileNotFoundError(
                f"Bundle incomplete: missing {SUCCESS_SENTINEL} in {bundle_dir}. "
                "Raw bundle must be completed before materialization."
            )
        errs = verify_manifest_files(manifest, bundle_dir)
        if errs:
            raise ValueError("Raw bundle verification failed:\n" + "\n".join(f"- {e}" for e in errs))
    return manifest


def _select_bundle_files_from_manifest(bundle_dir: Path, bundle_manifest: Dict) -> List[str]:
    listed = [str(e.get("path")) for e in bundle_manifest.get("files", []) if isinstance(e, dict)]
    managed = set(MANAGED_CANONICAL_FILES) - {CANONICAL_MANIFEST_FILENAME}
    core_required = [name for name in CORE_REQUIRED_FILES if name != CANONICAL_MANIFEST_FILENAME]
    out: List[str] = []
    for name in listed:
        if not name:
            continue
        if name in {BUNDLE_MANIFEST_FILENAME, SUCCESS_SENTINEL, CANONICAL_MANIFEST_FILENAME}:
            continue
        if name not in managed:
            # Materialization hard-boundary: only managed canonical files are promoted.
            continue
        src = bundle_dir / name
        if src.exists() and src.is_file():
            out.append(name)
    out = sorted(set(out), key=lambda x: x.lower())
    if not out:
        raise ValueError("No materializable files found in selected raw bundle manifest.")

    missing_core = [name for name in core_required if name not in out]
    if missing_core:
        raise ValueError(
            "Selected raw bundle is missing required core canonical files: "
            f"{missing_core}"
        )
    return out


def materialize_bundle(
    project_root: Path,
    source: str,
    bundle_id: str,
    replace: bool,
    verify: bool,
    keep_backup: bool,
) -> Tuple[Path, Dict]:
    data_dir = project_root / "data"
    ensure_dir(data_dir)
    raw_source_dir = data_dir / "raw" / SOURCE_DIR_NAME[source]
    bundle_dir = raw_source_dir / bundle_id
    if not bundle_dir.exists():
        raise FileNotFoundError(f"Raw bundle not found: {bundle_dir}")

    raw_manifest = _verify_raw_bundle(bundle_dir, verify_hashes=verify)
    bundle_files = _select_bundle_files_from_manifest(bundle_dir, raw_manifest)

    exists = canonical_exists(data_dir)
    if exists and not replace:
        raise RuntimeError(
            "Canonical managed files already exist under data/. "
            "Use --replace for intentional replacement."
        )
    # Prevent silent overwrite of any selected file when replace is not explicitly set.
    collisions = [name for name in bundle_files if (data_dir / name).exists()]
    if collisions and not replace:
        show = ", ".join(collisions[:8]) + (" ..." if len(collisions) > 8 else "")
        raise RuntimeError(
            "Canonical target already contains one or more files from selected bundle: "
            f"{show}. Use --replace for intentional replacement."
        )

    ts = _timestamp_tag()
    tmp_dir = data_dir / f".tmp_materialize_{ts}"
    ensure_clean_dir(tmp_dir)
    backup_dir: Optional[Path] = None
    backup_names = sorted(set(MANAGED_CANONICAL_FILES + bundle_files), key=lambda x: x.lower())
    promoted: List[str] = []

    try:
        # Stage selected bundle files in temp.
        staged_paths: List[Path] = []
        for name in bundle_files:
            src = bundle_dir / name
            dst = tmp_dir / name
            shutil.copy2(src, dst)
            staged_paths.append(dst)

        # Build canonical manifest in temp.
        canonical_manifest = build_manifest(source=source, bundle_id=bundle_id, files=staged_paths)
        tmp_manifest = tmp_dir / CANONICAL_MANIFEST_FILENAME
        write_json_atomic(tmp_manifest, canonical_manifest)

        # Move currently-existing selected files (and managed core files) to backup for replace flows.
        any_existing_for_backup = any((data_dir / name).exists() for name in backup_names)
        if replace and any_existing_for_backup:
            backup_dir = data_dir / f".bak_{ts}"
            ensure_clean_dir(backup_dir)
            for name in backup_names:
                src = data_dir / name
                if src.exists():
                    os.replace(str(src), str(backup_dir / name))

        # Promote selected bundle files.
        for name in bundle_files:
            src = tmp_dir / name
            dst = data_dir / name
            os.replace(str(src), str(dst))
            promoted.append(name)

        # Commit marker LAST.
        os.replace(str(tmp_manifest), str(data_dir / CANONICAL_MANIFEST_FILENAME))
        promoted.append(CANONICAL_MANIFEST_FILENAME)

        shutil.rmtree(tmp_dir, ignore_errors=True)
        if backup_dir is not None and not keep_backup:
            shutil.rmtree(backup_dir, ignore_errors=True)
        return data_dir / CANONICAL_MANIFEST_FILENAME, canonical_manifest

    except Exception:
        # Best-effort rollback.
        if backup_dir is not None and backup_dir.exists():
            for name in backup_names:
                cur = data_dir / name
                bak = backup_dir / name
                if bak.exists():
                    if cur.exists():
                        try:
                            cur.unlink()
                        except Exception:
                            pass
                    os.replace(str(bak), str(cur))
                else:
                    if cur.exists():
                        try:
                            cur.unlink()
                        except Exception:
                            pass
        else:
            # First-time materialization path (no backup): remove any files that were promoted
            # before the failure so canonical state remains unchanged on error.
            for name in promoted:
                cur = data_dir / name
                if cur.exists():
                    try:
                        cur.unlink()
                    except Exception:
                        pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Materialize canonical data/* from a raw source bundle.")
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--source", type=str, required=True, choices=["huggingface", "wrds"])
    p.add_argument("--bundle-id", type=str, default=None)
    p.add_argument("--latest", action="store_true")
    p.add_argument("--replace", action="store_true", help="Required to overwrite existing canonical managed files.")
    p.add_argument("--verify", action="store_true", help="Require bundle_manifest hash check and SUCCESS sentinel.")
    p.add_argument("--keep-backup", action="store_true", help="Keep data/.bak_<ts> after successful promotion.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()
    raw_source_dir = project_root / "data" / "raw" / SOURCE_DIR_NAME[str(args.source)]
    bundle_id = _resolve_bundle_id(raw_source_dir, args.bundle_id, bool(args.latest))
    manifest_path, manifest = materialize_bundle(
        project_root=project_root,
        source=str(args.source),
        bundle_id=bundle_id,
        replace=bool(args.replace),
        verify=bool(args.verify),
        keep_backup=bool(args.keep_backup),
    )
    print(f"Canonical materialized: {manifest_path}")
    print(f"source={manifest.get('source')} bundle_id={manifest.get('bundle_id')} files={len(manifest.get('files', []))} hash_algo={manifest.get('hash_algo', HASH_ALGO)}")


if __name__ == "__main__":
    main()
