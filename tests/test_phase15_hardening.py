from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from attribution_utils import compute_perm_importance  # noqa: E402
import run_feature_ablations as rfa  # noqa: E402
import backtest_bl_factor_monthly as bbfm  # noqa: E402

EPS = 1e-12
from train_factor_lstm_mc_dropout import current_training_signature  # noqa: E402


class LastStepTwo(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1, :2]


def test_perm_importance_deterministic() -> None:
    model = LastStepTwo()
    x = (np.arange(10 * 4 * 5, dtype=np.float32).reshape(10, 4, 5) / 100.0).astype(np.float32)
    y = (x[:, -1, :2] * 0.5 + 0.1).astype(np.float32)
    feature_cols = ["f0", "f1", "f2", "m0", "m1"]
    factor_cols = ["f0", "f1", "f2"]
    macro_cols = ["m0", "m1"]
    device = torch.device("cpu")

    df1, s1 = compute_perm_importance(
        model=model,
        x=x,
        y=y,
        feature_cols=feature_cols,
        factor_cols=factor_cols,
        macro_cols=macro_cols,
        repeats=3,
        seed=123,
        device=device,
    )
    df2, s2 = compute_perm_importance(
        model=model,
        x=x,
        y=y,
        feature_cols=feature_cols,
        factor_cols=factor_cols,
        macro_cols=macro_cols,
        repeats=3,
        seed=123,
        device=device,
    )

    pd.testing.assert_frame_equal(df1, df2, check_exact=True)
    assert s1 == s2


def test_perm_importance_shape_contract() -> None:
    model = LastStepTwo()
    x = np.random.default_rng(7).normal(size=(8, 3, 4)).astype(np.float32)
    y = np.random.default_rng(8).normal(size=(8, 2)).astype(np.float32)
    df, _ = compute_perm_importance(
        model=model,
        x=x,
        y=y,
        feature_cols=["a", "b", "c", "d"],
        factor_cols=["a", "b"],
        macro_cols=["c", "d"],
        repeats=2,
        seed=42,
        device=torch.device("cpu"),
    )
    assert list(df.columns) == [
        "feature",
        "group",
        "baseline_mse",
        "delta_mse_mean",
        "delta_mse_std",
        "repeats",
        "n_samples",
    ]


def test_runner_preflight_overwrite_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    project_root = tmp_path / "proj"
    class FixedDateTime(datetime):
        @classmethod
        def now(cls):  # type: ignore[override]
            return cls(2026, 3, 1, 12, 0, 0)

    monkeypatch.setattr(rfa, "datetime", FixedDateTime)
    (project_root / "results" / "2026-03-01" / "ab_test" / "factors_only").mkdir(parents=True, exist_ok=True)
    (project_root / "results" / "2026-03-01" / "ab_test" / "factors_only" / "summary.json").write_text("{}", encoding="utf-8")
    (project_root / "dummy_split.json").write_text(json.dumps({"x": 1}), encoding="utf-8")

    argv = [
        "run_feature_ablations.py",
        "--project-root",
        str(project_root),
        "--universe",
        "equity",
        "--symbols-file",
        "configs/us_equity_symbols_top300.txt",
        "--split-spec",
        "dummy_split.json",
        "--tag",
        "ab_test",
        "--dry-run",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(RuntimeError, match="Refusing to overwrite without --overwrite"):
        rfa.main()


def test_runner_overwrite_propagates_to_children(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    project_root = tmp_path / "proj"
    project_root.mkdir(parents=True, exist_ok=True)
    (project_root / "dummy_split.json").write_text(json.dumps({"x": 1}), encoding="utf-8")

    calls: list[list[str]] = []

    def fake_run_cmd(cmd: list[str], dry_run: bool, cwd: Path) -> None:
        assert dry_run is True
        assert cwd == project_root
        calls.append(cmd)

    monkeypatch.setattr(rfa, "run_cmd", fake_run_cmd)
    argv = [
        "run_feature_ablations.py",
        "--project-root",
        str(project_root),
        "--universe",
        "equity",
        "--symbols-file",
        "configs/us_equity_symbols_top300.txt",
        "--split-spec",
        "dummy_split.json",
        "--tag",
        "ab_overwrite",
        "--overwrite",
        "--dry-run",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    rfa.main()

    assert len(calls) == len(rfa.ABLATION_MODES) * 3
    seq_cmds = calls[0::3]
    train_cmds = calls[1::3]
    backtest_cmds = calls[2::3]
    assert all("--overwrite" in cmd for cmd in seq_cmds)
    assert all("--overwrite" in cmd for cmd in train_cmds)
    assert all("--overwrite" not in cmd for cmd in backtest_cmds)


def test_runner_overwrite_cleanup_failure_is_blocking(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    project_root = tmp_path / "proj"
    project_root.mkdir(parents=True, exist_ok=True)
    (project_root / "dummy_split.json").write_text(json.dumps({"x": 1}), encoding="utf-8")
    run_dir = project_root / "results" / "2026-03-01" / "ab_cleanup" / "factors_only"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "stale.tmp").write_text("x", encoding="utf-8")

    class FixedDateTime(datetime):
        @classmethod
        def now(cls):  # type: ignore[override]
            return cls(2026, 3, 1, 12, 0, 0)

    def fake_rmtree(path: Path) -> None:
        raise OSError("locked")

    def fail_run_cmd(cmd: list[str], dry_run: bool, cwd: Path) -> None:
        raise AssertionError("run_cmd should not execute when cleanup fails")

    monkeypatch.setattr(rfa, "datetime", FixedDateTime)
    monkeypatch.setattr(rfa.shutil, "rmtree", fake_rmtree)
    monkeypatch.setattr(rfa, "run_cmd", fail_run_cmd)
    argv = [
        "run_feature_ablations.py",
        "--project-root",
        str(project_root),
        "--universe",
        "equity",
        "--symbols-file",
        "configs/us_equity_symbols_top300.txt",
        "--split-spec",
        "dummy_split.json",
        "--tag",
        "ab_cleanup",
        "--overwrite",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(RuntimeError, match="Failed to clear existing ablation mode output before overwrite"):
        rfa.main()


def test_runner_passes_num_workers_and_non_deterministic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    project_root = tmp_path / "proj"
    project_root.mkdir(parents=True, exist_ok=True)
    (project_root / "dummy_split.json").write_text(json.dumps({"x": 1}), encoding="utf-8")

    calls: list[list[str]] = []

    def fake_run_cmd(cmd: list[str], dry_run: bool, cwd: Path) -> None:
        assert dry_run is True
        assert cwd == project_root
        calls.append(cmd)

    monkeypatch.setattr(rfa, "run_cmd", fake_run_cmd)
    argv = [
        "run_feature_ablations.py",
        "--project-root",
        str(project_root),
        "--universe",
        "equity",
        "--symbols-file",
        "configs/us_equity_symbols_top300.txt",
        "--split-spec",
        "dummy_split.json",
        "--tag",
        "ab_workers",
        "--num-workers",
        "4",
        "--train-non-deterministic",
        "--train-amp",
        "--dry-run",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    rfa.main()

    train_cmds = calls[1::3]
    assert len(train_cmds) == len(rfa.ABLATION_MODES)
    for cmd in train_cmds:
        assert "--num-workers" in cmd
        idx = cmd.index("--num-workers")
        assert cmd[idx + 1] == "4"
        assert "--non-deterministic" in cmd
        assert "--amp" in cmd
        assert "--early-stopping-patience" in cmd
        assert "--early-stopping-min-delta" in cmd
        assert "--early-stopping-min-epochs" in cmd


def test_runner_dry_run_does_not_create_matrix_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    project_root = tmp_path / "proj"
    project_root.mkdir(parents=True, exist_ok=True)
    (project_root / "dummy_split.json").write_text(json.dumps({"x": 1}), encoding="utf-8")

    class FixedDateTime(datetime):
        @classmethod
        def now(cls):  # type: ignore[override]
            return cls(2026, 3, 1, 12, 0, 0)

    monkeypatch.setattr(rfa, "datetime", FixedDateTime)
    argv = [
        "run_feature_ablations.py",
        "--project-root",
        str(project_root),
        "--universe",
        "equity",
        "--symbols-file",
        "configs/us_equity_symbols_top300.txt",
        "--split-spec",
        "dummy_split.json",
        "--tag",
        "dryrun_matrix",
        "--dry-run",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    rfa.main()

    matrix_root = project_root / "results" / "2026-03-01" / "dryrun_matrix"
    assert not matrix_root.exists()


def test_training_signature_includes_hparams() -> None:
    args = argparse.Namespace(
        split_spec=None,
        horizon=21,
        time_steps=63,
        seed=123,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
        lr=1e-3,
        batch_size=256,
        epochs=15,
        num_workers=0,
        amp=False,
        early_stopping_patience=0,
        early_stopping_min_delta=1e-4,
        early_stopping_min_epochs=0,
        model_output_suffix="",
    )
    sig = current_training_signature(
        args=args,
        split_meta={"split_label": "wf_ratio_k03", "windows": {"train_start": "2000-01-01"}},
        symbols_manifest={"symbols_file_sha1": "abc123"},
        ablation_mode="factors_only",
        ablation_seed=123,
        include_macro=False,
        macro_cols=[],
        feature_cols=["MKT", "MOM_252_21"],
        project_root=REPO_ROOT,
    )
    for k in [
        "hidden_size",
        "num_layers",
        "dropout",
        "lr",
        "batch_size",
        "epochs",
        "num_workers",
        "amp",
        "early_stopping_patience",
        "early_stopping_min_delta",
        "early_stopping_min_epochs",
        "model_output_suffix",
    ]:
        assert k in sig


def test_backtest_results_dir_relative_resolution(tmp_path: Path) -> None:
    project_root = (tmp_path / "proj").resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    resolved = bbfm.resolve_results_root(project_root, "results/custom")
    assert resolved == (project_root / "results" / "custom").resolve()


def test_backtest_compute_win_rate() -> None:
    assert bbfm.compute_win_rate(np.array([1, 0, 1, 1], dtype=np.int64)) == pytest.approx(0.75)
    assert np.isnan(bbfm.compute_win_rate(np.array([], dtype=np.int64)))
    assert bbfm.compute_win_rate(np.array([1.0, np.nan, 0.0], dtype=np.float64)) == pytest.approx(0.5)


def test_backtest_prediction_log_flag_default_and_set(monkeypatch: pytest.MonkeyPatch) -> None:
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
    assert args_default.write_prediction_log is False

    monkeypatch.setattr(sys, "argv", base + ["--write-prediction-log"])
    args_set = bbfm.parse_args()
    assert args_set.write_prediction_log is True


def test_invert_with_fallback_condition_guard() -> None:
    a = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-14]], dtype=np.float64)
    counters: dict[str, int] = {}
    inv = bbfm.invert_with_fallback(a, counters)
    assert np.all(np.isfinite(inv))
    assert int(counters.get("inverse_condition_fallback_count", 0)) >= 1


def test_dedupe_by_symbol_keep_last() -> None:
    df = pd.DataFrame({"symbol": ["A", "A", "B"], "v": [1, 2, 3]})
    out = bbfm.dedupe_by_symbol_keep_last(df)
    assert list(out["symbol"]) == ["A", "B"]
    assert list(out["v"]) == [2, 3]


def test_ablation_runner_win_rate_resolution() -> None:
    monthly = pd.DataFrame({"bl_win_abs": [1, 0, 1], "bl_win_vs_mkt": [1, 1, 0]})
    from_summary = rfa._win_rate_from_summary_or_monthly(
        summary={"win_rates": {"bl_net_abs": 0.5}},
        monthly=monthly,
        key="bl_net_abs",
        monthly_col="bl_win_abs",
    )
    assert from_summary == pytest.approx(0.5)

    from_monthly = rfa._win_rate_from_summary_or_monthly(
        summary={},
        monthly=monthly,
        key="bl_net_abs",
        monthly_col="bl_win_abs",
    )
    assert from_monthly == pytest.approx(2.0 / 3.0)


def test_ablation_runner_win_rate_resolution_nan_safe_fallback() -> None:
    monthly = pd.DataFrame({"bl_win_abs": [1, 0]})
    resolved = rfa._win_rate_from_summary_or_monthly(
        summary={"win_rates": {"bl_net_abs": "not-a-number"}},
        monthly=monthly,
        key="bl_net_abs",
        monthly_col="bl_win_abs",
    )
    assert resolved == pytest.approx(0.5)


def test_parse_risk_metric_levels() -> None:
    assert bbfm.parse_risk_metric_levels("0.99,0.95,0.95") == [0.95, 0.99]
    with pytest.raises(ValueError):
        bbfm.parse_risk_metric_levels("")
    with pytest.raises(ValueError):
        bbfm.parse_risk_metric_levels("1.2")


def test_hs_var_es_sign_convention() -> None:
    x = np.array([-0.08, -0.03, -0.01, 0.01, 0.02, 0.03], dtype=np.float64)
    out, method, warn = bbfm.compute_historical_var_es(x, levels=[0.95, 0.99], min_samples=3)
    assert warn is None
    assert method in {"linear", "linear_legacy_interpolation"}
    assert out["var_95"] is not None and float(out["var_95"]) >= 0.0
    assert out["es_95"] is not None and float(out["es_95"]) >= 0.0
    assert out["var_99"] is not None and float(out["var_99"]) >= 0.0
    assert out["es_99"] is not None and float(out["es_99"]) >= 0.0


def test_hs_var_es_tail_relation_with_eps() -> None:
    x = np.array([-0.09, -0.05, -0.04, -0.03, 0.01, 0.02, 0.04, 0.06], dtype=np.float64)
    out, _, _ = bbfm.compute_historical_var_es(x, levels=[0.95, 0.99], min_samples=3)
    assert float(out["es_95"]) >= float(out["var_95"]) - EPS
    assert float(out["es_99"]) >= float(out["var_99"]) - EPS


def test_hs_var_es_confidence_monotonicity_with_eps() -> None:
    x = np.array([-0.20, -0.10, -0.08, -0.06, -0.02, 0.01, 0.02, 0.03, 0.04], dtype=np.float64)
    out, _, _ = bbfm.compute_historical_var_es(x, levels=[0.95, 0.99], min_samples=3)
    assert float(out["var_99"]) >= float(out["var_95"]) - EPS
    assert float(out["es_99"]) >= float(out["es_95"]) - EPS


def test_hs_var_es_nan_safe_counts() -> None:
    x = np.array([-0.03, np.nan, 0.01, np.inf, -0.02], dtype=np.float64)
    out, _, warn = bbfm.compute_historical_var_es(x, levels=[0.95], min_samples=2)
    assert warn is None
    assert out["n"] == 3
    assert out["n_dropped"] == 2


def test_hs_var_es_insufficient_samples_schema_stable() -> None:
    x = np.array([0.01, -0.02], dtype=np.float64)
    out, method, warn = bbfm.compute_historical_var_es(x, levels=[0.95, 0.99], min_samples=10)
    assert method == "linear"
    assert isinstance(warn, str)
    for key in ["q_95", "var_95", "es_95", "q_99", "var_99", "es_99"]:
        assert key in out
        assert out[key] is None
    assert out["n"] == 2
    assert out["n_dropped"] == 0


def test_quantile_method_recorded_once_helper() -> None:
    x = np.array([-0.04, -0.03, 0.00, 0.01, 0.02], dtype=np.float64)
    _, method, _ = bbfm.compute_historical_var_es(x, levels=[0.95], min_samples=2)
    assert method in {"linear", "linear_legacy_interpolation"}


def test_merge_quantile_method_prefers_legacy() -> None:
    assert bbfm.merge_quantile_method("linear", "linear") == "linear"
    assert bbfm.merge_quantile_method("linear", "linear_legacy_interpolation") == "linear_legacy_interpolation"
    assert bbfm.merge_quantile_method("linear_legacy_interpolation", "linear") == "linear_legacy_interpolation"


def test_ablation_runner_risk_extraction() -> None:
    summary = {
        "risk_diagnostics": {
            "basis": "net",
            "by_portfolio": {
                "bl": {"n": 42, "var_95": 0.1, "es_95": 0.2},
                "mkt": {"n": 41, "var_95": 0.15, "es_95": 0.25},
            },
        }
    }
    assert rfa._risk_value_from_summary(summary, "bl", "var", 0.95) == pytest.approx(0.1)
    assert rfa._risk_n_from_summary(summary, "bl") == pytest.approx(42.0)


def test_ablation_runner_risk_extraction_nan_safe() -> None:
    summary = {
        "risk_diagnostics": {
            "basis": "net",
            "by_portfolio": {
                "bl": {"n": None, "var_95": "invalid"},
            },
        }
    }
    assert np.isnan(rfa._risk_value_from_summary(summary, "bl", "var", 0.95))
    assert np.isnan(rfa._risk_n_from_summary(summary, "bl"))


def test_ablation_runner_risk_extraction_basis_both_prefers_net() -> None:
    summary = {
        "risk_diagnostics": {
            "basis": "both",
            "by_portfolio": {
                "bl": {"n": 50, "var_95": 0.11},
            },
            "by_portfolio_basis": {
                "bl": {
                    "net": {"n": 50, "var_95": 0.11},
                    "net_excess": {"n": 49, "var_95": 0.22},
                }
            },
        }
    }
    assert rfa._risk_value_from_summary(summary, "bl", "var", 0.95) == pytest.approx(0.11)
    assert rfa._risk_n_from_summary(summary, "bl") == pytest.approx(50.0)


def test_ablation_runner_risk_extraction_basis_both_backward_compat_nested() -> None:
    summary = {
        "risk_diagnostics": {
            "basis": "both",
            "by_portfolio": {
                "bl": {
                    "net": {"n": 52, "var_95": 0.12},
                    "net_excess": {"n": 51, "var_95": 0.24},
                }
            },
        }
    }
    assert rfa._risk_value_from_summary(summary, "bl", "var", 0.95) == pytest.approx(0.12)
    assert rfa._risk_n_from_summary(summary, "bl") == pytest.approx(52.0)


def test_ablation_runner_warns_on_non_default_risk_levels() -> None:
    summary = {
        "risk_diagnostics": {
            "levels": [0.90],
        }
    }
    msg = rfa._risk_levels_warning(summary)
    assert isinstance(msg, str)
    assert "95/99 columns may be NaN" in msg


def test_ablation_runner_no_warning_on_default_risk_levels() -> None:
    summary = {
        "risk_diagnostics": {
            "levels": [0.95, 0.99],
        }
    }
    assert rfa._risk_levels_warning(summary) is None
