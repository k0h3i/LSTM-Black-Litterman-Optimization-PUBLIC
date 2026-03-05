#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi, snapshot_download

from data_layout_utils import (
    BUNDLE_MANIFEST_FILENAME,
    LATEST_POINTER,
    SUCCESS_SENTINEL,
    build_manifest,
    canonical_exists,
    ensure_clean_dir,
    ensure_dir,
    generate_bundle_id,
    write_bundle_manifest,
    write_latest_pointer,
    write_success_sentinel,
)
from materialize_canonical import materialize_bundle

REPO_ID = "defeatbeta/yahoo-finance-data"
REPO_TYPE = "dataset"
ALLOW_PATTERNS = ["data/*", "data/**"]


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download HuggingFace dataset into immutable raw snapshot bundles.")
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--source", type=str, default="huggingface", choices=["huggingface"])
    p.add_argument("--snapshot-id", type=str, default=None, help="Optional explicit snapshot id (snapshot_<ts>).")
    p.add_argument("--no-materialize", action="store_true", help="Only create raw bundle; do not materialize canonical.")
    p.add_argument("--replace-canonical", action="store_true", help="Allow canonical replacement during auto-materialize.")
    p.add_argument("--keep-backup", action="store_true", help="Keep canonical backup when replacing during auto-materialize.")
    return p.parse_args()


def resolve_revision(repo_id: str, token: Optional[str]) -> Optional[str]:
    try:
        info = HfApi(token=token).dataset_info(repo_id=repo_id, token=token)
        return str(getattr(info, "sha", "") or "") or None
    except Exception:
        return None


def _copy_snapshot_data_to_bundle(snapshot_root: Path, bundle_dir: Path) -> list[Path]:
    src_data = snapshot_root / "data"
    if not src_data.exists():
        raise FileNotFoundError(f"HF snapshot missing expected 'data/' directory: {snapshot_root}")
    copied: list[Path] = []
    basename_sources: dict[str, Path] = {}
    for p in sorted(src_data.rglob("*")):
        if not p.is_file():
            continue
        basename = p.name
        basename_key = basename.casefold()
        first_src = basename_sources.get(basename_key)
        if first_src is not None and first_src != p:
            first_rel = first_src.relative_to(src_data)
            second_rel = p.relative_to(src_data)
            raise ValueError(
                "HF snapshot contains duplicate basenames under data/**. "
                f"Cannot flatten deterministically: {basename} "
                f"(from '{first_rel}' and '{second_rel}')"
            )
        basename_sources[basename_key] = p
        dst = bundle_dir / p.name
        shutil.copy2(p, dst)
        copied.append(dst)
    if not copied:
        raise ValueError(f"No files copied from HF snapshot data dir: {src_data}")
    return copied


def main() -> None:
    args = parse_args()
    if args.source != "huggingface":
        raise ValueError("Only --source huggingface is supported in scripts/download_data.py.")

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("Warning: HF_TOKEN not found in environment. Downloading anonymously...")

    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()
    data_dir = project_root / "data"
    raw_root = data_dir / "raw" / "huggingface"
    ensure_dir(raw_root)

    if not args.no_materialize and canonical_exists(data_dir) and not bool(args.replace_canonical):
        raise RuntimeError(
            "Canonical managed files already exist under data/. "
            "Use --replace-canonical for intentional replacement, or pass --no-materialize "
            "to only create a raw bundle."
        )

    bundle_id = generate_bundle_id("snapshot", raw_root, explicit=args.snapshot_id)
    bundle_dir = raw_root / bundle_id
    ensure_clean_dir(bundle_dir)

    resolved_revision = resolve_revision(REPO_ID, hf_token)
    local_snapshot_path = snapshot_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        allow_patterns=ALLOW_PATTERNS,
        token=hf_token,
    )
    copied_files = _copy_snapshot_data_to_bundle(Path(local_snapshot_path), bundle_dir)
    manifest = build_manifest(source="huggingface", bundle_id=bundle_id, files=copied_files)
    manifest["source_id"] = REPO_ID
    manifest["repo_type"] = REPO_TYPE
    manifest["allow_patterns"] = list(ALLOW_PATTERNS)
    manifest["resolved_revision"] = resolved_revision
    manifest["local_snapshot_path"] = str(local_snapshot_path)

    write_bundle_manifest(bundle_dir, manifest)
    write_success_sentinel(bundle_dir)
    write_latest_pointer(raw_root, bundle_id)

    print(f"HF snapshot bundle created: {bundle_dir}")
    print(f"Wrote {BUNDLE_MANIFEST_FILENAME}, {SUCCESS_SENTINEL}, and updated {LATEST_POINTER}.")

    if not args.no_materialize:
        out_manifest, out_payload = materialize_bundle(
            project_root=project_root,
            source="huggingface",
            bundle_id=bundle_id,
            replace=bool(args.replace_canonical),
            verify=True,
            keep_backup=bool(args.keep_backup),
        )
        print(f"Canonical materialized: {out_manifest}")
        print(
            f"source={out_payload.get('source')} bundle_id={out_payload.get('bundle_id')} "
            f"files={len(out_payload.get('files', []))}"
        )


if __name__ == "__main__":
    main()
