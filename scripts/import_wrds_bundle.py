#!/usr/bin/env python3
from __future__ import annotations

import argparse
import getpass
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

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


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_path_arg(project_root: Path, raw_path: str) -> Path:
    p = Path(raw_path).expanduser()
    if not p.is_absolute():
        p = project_root / p
    return p.resolve()


SQL_FILE_SPECS: List[Tuple[str, str, bool]] = [
    ("stock_prices.parquet", "stock_prices.sql", True),
    ("stock_profile.parquet", "stock_profile.sql", True),
    ("stock_shares_outstanding.parquet", "stock_shares_outstanding.sql", True),
    ("stock_statement.parquet", "stock_statement.sql", False),
    ("stock_split_events.parquet", "stock_split_events.sql", False),
    ("stock_dividend_events.parquet", "stock_dividend_events.sql", False),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Import WRDS data into immutable local raw run directory. "
            "Supports local bundle import and optional online WRDS extraction."
        )
    )
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--bundle", type=str, default=None, help="Path to exported WRDS bundle directory.")
    p.add_argument("--online", action="store_true", help="Attempt WRDS online extraction using SQL files.")
    p.add_argument("--wrds-username", type=str, default=os.environ.get("WRDS_USERNAME"))
    p.add_argument(
        "--prompt-password",
        action="store_true",
        help="Securely prompt for WRDS password if WRDS_PASSWORD is not already set in env.",
    )
    p.add_argument(
        "--wrds-sql-dir",
        type=str,
        default="scripts/wrds_sql",
        help="Directory containing WRDS SQL files (stock_prices.sql, stock_profile.sql, ...).",
    )
    p.add_argument("--run-id", type=str, default=None, help="Optional explicit run id (default run_<timestamp>).")
    p.add_argument("--materialize", action="store_true", help="Materialize imported run as canonical data/*.")
    p.add_argument("--replace-canonical", action="store_true", help="Allow replacing existing canonical managed files.")
    p.add_argument("--verify", action="store_true", help="Verify raw bundle hashes/SUCCESS during materialization.")
    p.add_argument("--keep-backup", action="store_true", help="Keep canonical backup when materializing with replace.")
    return p.parse_args()


def _collect_source_files(src_dir: Path) -> List[Path]:
    keep: List[Path] = []
    for p in sorted(src_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() == ".parquet":
            keep.append(p)
            continue
        if p.name in {"wrds_bundle_manifest.json"}:
            keep.append(p)
            continue
    return keep


def _import_from_bundle(src_dir: Path, run_dir: Path) -> List[Path]:
    copied: List[Path] = []
    for src in _collect_source_files(src_dir):
        dst = run_dir / src.name
        shutil.copy2(src, dst)
        copied.append(dst)
    if not copied:
        raise ValueError(f"No importable files found in WRDS bundle dir: {src_dir}")
    return copied


def _run_wrds_online_extract(
    run_dir: Path,
    wrds_username: str,
    wrds_password: str | None,
    wrds_sql_dir: Path,
) -> Tuple[List[Path], Dict[str, object]]:
    try:
        import pandas as pd
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"pandas is required for WRDS online extraction: {exc}") from exc

    try:
        import wrds  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "WRDS online mode requires the 'wrds' package. "
            "Install with: python -m pip install wrds"
        ) from exc

    if not wrds_username:
        raise ValueError(
            "WRDS online mode requires --wrds-username (or WRDS_USERNAME env var)."
        )
    if not wrds_sql_dir.exists() or not wrds_sql_dir.is_dir():
        raise FileNotFoundError(f"--wrds-sql-dir not found: {wrds_sql_dir}")

    missing_required: List[str] = []
    sql_map: Dict[str, Path] = {}
    for parquet_name, sql_name, required in SQL_FILE_SPECS:
        sql_path = wrds_sql_dir / sql_name
        if sql_path.exists() and sql_path.is_file():
            sql_map[parquet_name] = sql_path
        elif required:
            missing_required.append(str(sql_path))
    if missing_required:
        raise FileNotFoundError(
            "Missing required WRDS SQL files:\n- "
            + "\n- ".join(missing_required)
        )

    conn_kwargs: Dict[str, object] = {"wrds_username": wrds_username}
    if wrds_password:
        conn_kwargs["wrds_password"] = wrds_password

    db = None
    try:
        try:
            db = wrds.Connection(**conn_kwargs)
        except TypeError:
            # Some wrds package versions do not accept wrds_password in constructor.
            db = wrds.Connection(wrds_username=wrds_username)

        copied: List[Path] = []
        executed_sql: List[str] = []
        for parquet_name, sql_name, required in SQL_FILE_SPECS:
            sql_path = sql_map.get(parquet_name)
            if sql_path is None:
                if not required:
                    print(f"[warn] optional SQL missing; skipping: {wrds_sql_dir / sql_name}")
                continue
            query = sql_path.read_text(encoding="utf-8")
            if not query.strip():
                raise ValueError(f"SQL file is empty: {sql_path}")
            df = db.raw_sql(query)
            if not isinstance(df, pd.DataFrame):
                raise RuntimeError(f"WRDS raw_sql did not return a DataFrame for {sql_path}")
            dst = run_dir / parquet_name
            df.to_parquet(dst, index=False)
            copied.append(dst)
            executed_sql.append(sql_name)
            print(f"[online] wrote {dst.name} rows={len(df)}")

        if not copied:
            raise RuntimeError(
                f"No parquet outputs were produced from SQL directory: {wrds_sql_dir}"
            )
        return copied, {"wrds_sql_dir": str(wrds_sql_dir), "wrds_sql_files_executed": executed_sql}
    finally:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass


def main() -> None:
    args = parse_args()
    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()
    if not bool(args.online) and not args.bundle:
        raise ValueError("Provide --bundle for local import, or use --online for WRDS online extraction.")

    data_dir = project_root / "data"
    if bool(args.materialize) and canonical_exists(data_dir) and not bool(args.replace_canonical):
        raise RuntimeError(
            "Canonical managed files already exist under data/. "
            "Use --replace-canonical for intentional replacement, or omit --materialize "
            "to only import a raw WRDS bundle."
        )

    raw_root = project_root / "data" / "raw" / "wrds"
    ensure_dir(raw_root)
    run_id = generate_bundle_id("run", raw_root, explicit=args.run_id)
    run_dir = raw_root / run_id
    ensure_clean_dir(run_dir)

    copied: List[Path] = []
    ingest_mode = "bundle"
    online_meta: Dict[str, object] = {}
    bundle_path = resolve_path_arg(project_root, str(args.bundle)) if args.bundle else None
    if bundle_path is not None and (not bundle_path.exists() or not bundle_path.is_dir()):
        raise FileNotFoundError(f"--bundle must be an existing directory: {bundle_path}")
    wrds_password = os.environ.get("WRDS_PASSWORD")
    if bool(args.prompt_password) and not wrds_password:
        wrds_password = getpass.getpass("WRDS password: ").strip()

    if bool(args.online):
        sql_dir = resolve_path_arg(project_root, str(args.wrds_sql_dir))
        try:
            copied, online_meta = _run_wrds_online_extract(
                run_dir=run_dir,
                wrds_username=str(args.wrds_username or ""),
                wrds_password=(wrds_password if wrds_password else None),
                wrds_sql_dir=sql_dir,
            )
            ingest_mode = "online"
        except Exception as exc:
            if bundle_path is None:
                raise RuntimeError(
                    f"WRDS online extraction failed and no --bundle fallback was provided: {exc}"
                ) from exc
            print(f"[warn] WRDS online extraction failed; falling back to local bundle. reason={exc}")
            shutil.rmtree(run_dir, ignore_errors=True)
            ensure_clean_dir(run_dir)
            copied = _import_from_bundle(bundle_path, run_dir)
            ingest_mode = "online_fallback_bundle"
            online_meta["online_error"] = str(exc)
    else:
        assert bundle_path is not None
        copied = _import_from_bundle(bundle_path, run_dir)

    manifest = build_manifest(source="wrds", bundle_id=run_id, files=copied)
    manifest["ingest_mode"] = ingest_mode
    if bundle_path is not None:
        manifest["bundle_source_path"] = str(bundle_path)
    if args.online:
        manifest["wrds_online_requested"] = True
        manifest["wrds_username"] = str(args.wrds_username or "")
        manifest.update(online_meta)
    write_bundle_manifest(run_dir, manifest)
    write_success_sentinel(run_dir)
    write_latest_pointer(raw_root, run_id)

    print(f"WRDS raw run imported: {run_dir}")
    print(f"Wrote {BUNDLE_MANIFEST_FILENAME}, {SUCCESS_SENTINEL}, and updated {LATEST_POINTER}.")

    if args.materialize:
        out_manifest, out = materialize_bundle(
            project_root=project_root,
            source="wrds",
            bundle_id=run_id,
            replace=bool(args.replace_canonical),
            verify=bool(args.verify),
            keep_backup=bool(args.keep_backup),
        )
        print(f"Canonical materialized: {out_manifest}")
        print(f"source={out.get('source')} bundle_id={out.get('bundle_id')} files={len(out.get('files', []))}")


if __name__ == "__main__":
    main()
