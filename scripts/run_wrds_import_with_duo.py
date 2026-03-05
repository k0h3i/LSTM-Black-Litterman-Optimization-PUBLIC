#!/usr/bin/env python3
from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional


def infer_project_root_from_this_file() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_path_arg(project_root: Path, raw_path: str) -> Path:
    p = Path(raw_path).expanduser()
    if not p.is_absolute():
        p = project_root / p
    return p.resolve()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Interactive WRDS online import wrapper. "
            "Runs a WRDS auth preflight (Duo) before starting online ingestion."
        )
    )
    p.add_argument("--project-root", type=str, default=None)
    p.add_argument("--bundle", type=str, default=None, help="Local WRDS export dir used for fallback import.")
    p.add_argument("--wrds-username", type=str, default=os.environ.get("WRDS_USERNAME"))
    p.add_argument(
        "--prompt-password",
        action="store_true",
        help="Securely prompt for WRDS password if WRDS_PASSWORD is not already set in env.",
    )
    p.add_argument("--wrds-sql-dir", type=str, default="scripts/wrds_sql")
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--materialize", action="store_true")
    p.add_argument("--replace-canonical", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--keep-backup", action="store_true")
    p.add_argument(
        "--no-bundle-fallback",
        action="store_true",
        help="If Duo/auth preflight fails, do not fallback to local --bundle import.",
    )
    return p.parse_args()


def _duo_preflight(wrds_username: str, wrds_password: Optional[str]) -> None:
    try:
        import wrds  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "WRDS preflight requires the 'wrds' package. Install with: python -m pip install wrds"
        ) from exc

    if not wrds_username:
        raise ValueError("WRDS username is required (--wrds-username or WRDS_USERNAME).")

    print("[duo] Starting WRDS auth preflight. Approve Duo prompt if requested...")
    db = None
    try:
        try:
            kwargs = {"wrds_username": wrds_username}
            if wrds_password:
                kwargs["wrds_password"] = wrds_password
            db = wrds.Connection(**kwargs)
        except TypeError:
            db = wrds.Connection(wrds_username=wrds_username)

        df = db.raw_sql("select 1 as ok")
        if df is None or df.empty or int(df.iloc[0]["ok"]) != 1:
            raise RuntimeError("Unexpected WRDS preflight query result.")
        print("[duo] WRDS preflight succeeded.")
    finally:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass


def _run_import(
    project_root: Path,
    args: argparse.Namespace,
    online: bool,
) -> None:
    wrds_sql_dir = resolve_path_arg(project_root, str(args.wrds_sql_dir))
    bundle_path = resolve_path_arg(project_root, str(args.bundle)) if args.bundle else None
    wrds_password = getattr(args, "wrds_password", None)
    env = os.environ.copy()
    if wrds_password:
        env["WRDS_PASSWORD"] = str(wrds_password)

    cmd: List[str] = [
        sys.executable,
        str(project_root / "scripts" / "import_wrds_bundle.py"),
        "--project-root",
        str(project_root),
        "--wrds-sql-dir",
        str(wrds_sql_dir),
    ]
    if online:
        cmd.append("--online")
        if args.wrds_username:
            cmd.extend(["--wrds-username", str(args.wrds_username)])
    if bundle_path is not None:
        cmd.extend(["--bundle", str(bundle_path)])
    if args.run_id:
        cmd.extend(["--run-id", str(args.run_id)])
    if bool(args.materialize):
        cmd.append("--materialize")
    if bool(args.replace_canonical):
        cmd.append("--replace-canonical")
    if bool(args.verify):
        cmd.append("--verify")
    if bool(args.keep_backup):
        cmd.append("--keep-backup")
    subprocess.run(cmd, check=True, cwd=str(project_root), env=env)


def main() -> None:
    args = parse_args()
    project_root = infer_project_root_from_this_file() if args.project_root is None else Path(args.project_root).expanduser().resolve()

    if not args.wrds_username:
        raise ValueError("Missing WRDS username. Set WRDS_USERNAME or pass --wrds-username.")

    bundle_path = resolve_path_arg(project_root, str(args.bundle)) if args.bundle else None
    if bundle_path is not None and (not bundle_path.exists() or not bundle_path.is_dir()):
        raise FileNotFoundError(f"--bundle must be an existing directory: {bundle_path}")

    wrds_password = os.environ.get("WRDS_PASSWORD")
    if bool(args.prompt_password) and not wrds_password:
        wrds_password = getpass.getpass("WRDS password: ").strip()
    setattr(args, "wrds_password", wrds_password if wrds_password else None)

    try:
        _duo_preflight(str(args.wrds_username), wrds_password if wrds_password else None)
        _run_import(project_root, args, online=True)
    except Exception as exc:
        if bool(args.no_bundle_fallback) or bundle_path is None:
            raise RuntimeError(
                f"WRDS online preflight/import failed and no fallback is available: {exc}"
            ) from exc
        print(f"[warn] WRDS online preflight/import failed; falling back to local bundle import. reason={exc}")
        _run_import(project_root, args, online=False)


if __name__ == "__main__":
    main()
