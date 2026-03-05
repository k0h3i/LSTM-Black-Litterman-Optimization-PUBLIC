from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import backtest_bl_factor_monthly as bbfm  # noqa: E402
import build_constituent_history as bch  # noqa: E402
import import_wrds_bundle as iwb  # noqa: E402
import materialize_canonical as mat  # noqa: E402
import pipeline as pipe  # noqa: E402
import run_wrds_import_with_duo as duo  # noqa: E402
import train_factor_lstm_mc_dropout as trainer  # noqa: E402
import validate_canonical as vc  # noqa: E402


def test_wrds_wrapper_resolves_paths_and_hides_password(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project_root = (tmp_path / "proj").resolve()
    project_root.mkdir(parents=True, exist_ok=True)

    captured: dict[str, object] = {}

    def fake_run(cmd, check, cwd, env):  # type: ignore[no-untyped-def]
        captured["cmd"] = list(cmd)
        captured["check"] = check
        captured["cwd"] = cwd
        captured["env"] = dict(env)

    monkeypatch.setattr(duo.subprocess, "run", fake_run)
    args = argparse.Namespace(
        wrds_sql_dir="scripts/wrds_sql",
        bundle="exports/wrds_export",
        wrds_username="alice",
        wrds_password="secret_pw",
        run_id=None,
        materialize=False,
        replace_canonical=False,
        verify=False,
        keep_backup=False,
    )

    duo._run_import(project_root, args, online=True)

    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert "--wrds-password" not in cmd
    assert captured["check"] is True
    assert captured["cwd"] == str(project_root)
    assert isinstance(captured["env"], dict)
    assert captured["env"]["WRDS_PASSWORD"] == "secret_pw"

    sql_idx = cmd.index("--wrds-sql-dir")
    sql_path = Path(cmd[sql_idx + 1])
    assert sql_path == (project_root / "scripts" / "wrds_sql").resolve()
    bundle_idx = cmd.index("--bundle")
    bundle_path = Path(cmd[bundle_idx + 1])
    assert bundle_path == (project_root / "exports" / "wrds_export").resolve()


def test_import_wrds_resolve_path_arg_relative(tmp_path: Path) -> None:
    project_root = (tmp_path / "proj").resolve()
    project_root.mkdir(parents=True, exist_ok=True)

    rel = iwb.resolve_path_arg(project_root, "scripts/wrds_sql")
    assert rel == (project_root / "scripts" / "wrds_sql").resolve()


def test_stock_profile_sql_is_time_aware() -> None:
    sql_path = REPO_ROOT / "scripts" / "wrds_sql" / "stock_profile.sql"
    sql = sql_path.read_text(encoding="utf-8").lower()
    assert "profile_report_date" in sql
    assert "where rn = 1" not in sql
    assert "namedt::date as profile_report_date" in sql


def test_trainer_validation_split_guard() -> None:
    class EmptySplit:
        def __len__(self) -> int:
            return 0

    with pytest.raises(RuntimeError, match="Validation split is empty"):
        trainer.ensure_non_empty_validation_split(EmptySplit())  # type: ignore[arg-type]


def test_backtest_long_only_cli_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    base = [
        "backtest_bl_factor_monthly.py",
        "--universe",
        "equity",
        "--symbols-file",
        "configs/us_equity_symbols_top300.txt",
        "--split-spec",
        "configs/splits/wf_ratio_k01.json",
    ]

    monkeypatch.setattr(sys, "argv", base)
    args_default = bbfm.parse_args()
    assert args_default.long_only is True

    monkeypatch.setattr(sys, "argv", base + ["--allow-short"])
    args_short = bbfm.parse_args()
    assert args_short.long_only is False

    monkeypatch.setattr(sys, "argv", base + ["--long-only"])
    args_long = bbfm.parse_args()
    assert args_long.long_only is True


def test_hf_recursive_copy_includes_nested_files(tmp_path: Path) -> None:
    pytest.importorskip("huggingface_hub")
    dd = importlib.import_module("download_data")

    snapshot_root = tmp_path / "snapshot"
    (snapshot_root / "data" / "nested").mkdir(parents=True, exist_ok=True)
    (snapshot_root / "data" / "stock_prices.parquet").write_text("p", encoding="utf-8")
    (snapshot_root / "data" / "nested" / "stock_profile.parquet").write_text("q", encoding="utf-8")
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    copied = dd._copy_snapshot_data_to_bundle(snapshot_root, bundle_dir)
    copied_names = sorted(p.name for p in copied)
    assert copied_names == ["stock_prices.parquet", "stock_profile.parquet"]
    assert (bundle_dir / "stock_prices.parquet").exists()
    assert (bundle_dir / "stock_profile.parquet").exists()


def test_hf_recursive_copy_fails_on_duplicate_basenames(tmp_path: Path) -> None:
    pytest.importorskip("huggingface_hub")
    dd = importlib.import_module("download_data")

    snapshot_root = tmp_path / "snapshot"
    (snapshot_root / "data" / "a").mkdir(parents=True, exist_ok=True)
    (snapshot_root / "data" / "b").mkdir(parents=True, exist_ok=True)
    (snapshot_root / "data" / "a" / "dup.parquet").write_text("x", encoding="utf-8")
    (snapshot_root / "data" / "b" / "dup.parquet").write_text("y", encoding="utf-8")
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(ValueError, match="duplicate basenames"):
        dd._copy_snapshot_data_to_bundle(snapshot_root, bundle_dir)


def test_hf_recursive_copy_fails_on_case_only_duplicate_basenames(tmp_path: Path) -> None:
    pytest.importorskip("huggingface_hub")
    dd = importlib.import_module("download_data")

    snapshot_root = tmp_path / "snapshot"
    (snapshot_root / "data" / "a").mkdir(parents=True, exist_ok=True)
    (snapshot_root / "data" / "b").mkdir(parents=True, exist_ok=True)
    (snapshot_root / "data" / "a" / "Dup.parquet").write_text("x", encoding="utf-8")
    (snapshot_root / "data" / "b" / "dup.parquet").write_text("y", encoding="utf-8")
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(ValueError, match="duplicate basenames"):
        dd._copy_snapshot_data_to_bundle(snapshot_root, bundle_dir)


def test_materialize_select_bundle_files_respects_managed_allowlist(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "company_tickers.json").write_text("{}", encoding="utf-8")
    (bundle_dir / "stock_prices.parquet").write_text("x", encoding="utf-8")
    (bundle_dir / "stock_profile.parquet").write_text("y", encoding="utf-8")
    (bundle_dir / "stock_statement.parquet").write_text("s", encoding="utf-8")
    (bundle_dir / "extra_features.parquet").write_text("z", encoding="utf-8")
    manifest = {
        "files": [
            {"path": "company_tickers.json", "sha256": "j"},
            {"path": "stock_prices.parquet", "sha256": "a"},
            {"path": "stock_profile.parquet", "sha256": "b"},
            {"path": "stock_statement.parquet", "sha256": "s"},
            {"path": "extra_features.parquet", "sha256": "c"},
        ]
    }
    selected = mat._select_bundle_files_from_manifest(bundle_dir, manifest)
    assert selected == ["company_tickers.json", "stock_prices.parquet", "stock_profile.parquet"]


def test_materialize_select_bundle_files_requires_core_files(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "stock_prices.parquet").write_text("x", encoding="utf-8")
    (bundle_dir / "company_tickers.json").write_text("{}", encoding="utf-8")
    manifest = {
        "files": [
            {"path": "stock_prices.parquet", "sha256": "a"},
            {"path": "company_tickers.json", "sha256": "b"},
        ]
    }
    with pytest.raises(ValueError, match="missing required core canonical files"):
        mat._select_bundle_files_from_manifest(bundle_dir, manifest)


def test_validate_canonical_required_columns_include_macro_and_sec() -> None:
    assert "daily_treasury_yield.parquet" in vc.REQUIRED_COLUMNS_BY_FILE
    assert "exchange_rate.parquet" in vc.REQUIRED_COLUMNS_BY_FILE
    assert "stock_sec_filing.parquet" in vc.REQUIRED_COLUMNS_BY_FILE


def test_wrds_online_sql_specs_require_shares() -> None:
    spec_map = {parquet: required for parquet, _, required in iwb.SQL_FILE_SPECS}
    assert spec_map.get("stock_prices.parquet") is True
    assert spec_map.get("stock_profile.parquet") is True
    assert spec_map.get("stock_shares_outstanding.parquet") is True


def test_trainer_rejects_nonpositive_epochs(monkeypatch: pytest.MonkeyPatch) -> None:
    argv = [
        "train_factor_lstm_mc_dropout.py",
        "--universe",
        "equity",
        "--symbols-file",
        "configs/us_equity_symbols_top300.txt",
        "--split-spec",
        "configs/splits/wf_ratio_k01.json",
        "--epochs",
        "0",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="--epochs must be > 0"):
        trainer.main()


def test_build_constituent_history_parser_has_manifest_gate_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    argv = [
        "build_constituent_history.py",
        "--universe",
        "equity",
        "--symbols-file",
        "configs/us_equity_symbols_top300.txt",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    args = bch.parse_args()
    assert hasattr(args, "allow_missing_manifest")
    assert hasattr(args, "require_fresh")
    assert hasattr(args, "download_manifest_max_age_days")
    assert int(args.download_manifest_max_age_days) == 30


def test_build_constituent_history_blocks_on_manifest_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project_root = (tmp_path / "proj").resolve()
    symbols_file = project_root / "configs" / "us_equity_symbols_top300.txt"
    symbols_file.parent.mkdir(parents=True, exist_ok=True)
    symbols_file.write_text("AAPL\n", encoding="utf-8")

    def fail_gate(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise ValueError("gate-failed")

    monkeypatch.setattr(bch, "gate_canonical", fail_gate)
    argv = [
        "build_constituent_history.py",
        "--project-root",
        str(project_root),
        "--universe",
        "equity",
        "--symbols-file",
        "configs/us_equity_symbols_top300.txt",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="gate-failed"):
        bch.main()


def test_pipeline_stage_daily_treasury_accepts_date_alias(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")

    project_root = (tmp_path / "proj").resolve()
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "bc3_month": [1.5, 1.6],
            "bc10_year": [2.0, 2.1],
        }
    )
    df.to_parquet(data_dir / "daily_treasury_yield.parquet", index=False)

    cfg = pipe.PipelineConfig(project_root=project_root)
    macro_stage = project_root / "staging" / "macro"
    macro_reports = project_root / "reports" / "macro"
    out, feat_out = pipe.stage_daily_treasury_yield(cfg, macro_stage, macro_reports)

    assert out.exists()
    assert feat_out.exists()
    staged = pd.read_parquet(out)
    assert "date" in staged.columns
    assert int(staged.shape[0]) == 2


def test_pipeline_stage_exchange_accepts_ticker_and_date_aliases(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")

    project_root = (tmp_path / "proj").resolve()
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "ticker": ["EURUSD=X", "EURUSD=X"],
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "open": [1.11, 1.12],
            "close": [1.12, 1.13],
            "high": [1.13, 1.14],
            "low": [1.10, 1.11],
        }
    )
    df.to_parquet(data_dir / "exchange_rate.parquet", index=False)

    cfg = pipe.PipelineConfig(project_root=project_root)
    macro_stage = project_root / "staging" / "macro"
    macro_reports = project_root / "reports" / "macro"
    out = pipe.stage_exchange_rate(cfg, macro_stage, macro_reports)

    assert out.exists()
    staged = pd.read_parquet(out)
    assert "symbol" in staged.columns
    assert "date" in staged.columns
    assert staged["symbol"].iloc[0] == "EURUSD=X"


def test_pipeline_stage_prices_accepts_date_alias(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")

    project_root = (tmp_path / "proj").resolve()
    data_dir = project_root / "data"
    staging_root = project_root / "staging" / "equity"
    reports_root = project_root / "reports" / "equity"
    data_dir.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        {
            "symbol": ["AAPL", "AAPL"],
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "open": [300.0, 301.0],
            "close": [301.0, 302.0],
            "high": [302.0, 303.0],
            "low": [299.0, 300.0],
            "volume": [1000, 1100],
        }
    )
    df.to_parquet(data_dir / "stock_prices.parquet", index=False)

    cfg = pipe.PipelineConfig(project_root=project_root)
    out = pipe.stage_stock_prices(
        cfg=cfg,
        staging_root=staging_root,
        reports_root=reports_root,
        symbols={"AAPL"},
        symbols_manifest={
            "symbols_file_path": "configs/us_equity_symbols_top300.txt",
            "symbols_file_canonical_path": "configs/us_equity_symbols_top300.txt",
            "symbols_file_sha1": "x",
            "symbols_count": 1,
        },
    )
    assert out.exists()
    staged = pd.read_parquet(out)
    assert "date" in staged.columns
    assert int(staged.shape[0]) == 2


def test_constituent_prices_loader_accepts_date_alias(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")

    prices_path = (tmp_path / "stock_prices.parquet").resolve()
    df = pd.DataFrame(
        {
            "symbol": ["AAPL", "AAPL", "MSFT"],
            "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-03"]),
            "close": [300.0, 301.0, 150.0],
        }
    )
    df.to_parquet(prices_path, index=False)

    out, trading_dates = bch.load_prices_for_calendar(
        prices_path=prices_path,
        allowed_symbols={"AAPL"},
        start_date=None,
        end_date=None,
    )
    assert int(out["symbol"].nunique()) == 1
    assert int(len(trading_dates)) == 2
    assert out["date"].min() == pd.Timestamp("2020-01-02")


def test_detect_sec_termination_prefers_filing_date_over_report_date(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")

    sec_path = (tmp_path / "stock_sec_filing.parquet").resolve()
    df = pd.DataFrame(
        {
            "symbol": ["ABC", "ABC"],
            "form_type": ["25", "10-K"],
            # Intentionally noisy report date for the termination row.
            "report_date": ["2050-01-01", "2020-01-15"],
            # Filing timeline is the trusted anchor.
            "filing_date": ["2020-01-02", "2020-01-15"],
        }
    )
    df.to_parquet(sec_path, index=False)

    out = bch.detect_sec_termination_dates(
        sec_filings_path=sec_path,
        allowed_symbols={"ABC"},
        start_date=None,
        end_date=None,
    )
    assert "ABC" in out
    assert pd.Timestamp(out["ABC"]).normalize() == pd.Timestamp("2020-01-02")


def test_validate_canonical_sec_filing_accepts_accepted_date_time_alias() -> None:
    groups = vc.REQUIRED_COLUMNS_BY_FILE["stock_sec_filing.parquet"]
    assert "accepted_date_time" in groups[1]
