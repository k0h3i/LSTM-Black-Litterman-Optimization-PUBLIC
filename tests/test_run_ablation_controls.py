from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import run_ablation_controls as rac  # noqa: E402
import backtest_bl_factor_monthly as bbfm  # noqa: E402


def _base_args() -> argparse.Namespace:
    return argparse.Namespace(
        scenario="both",
        cost_grid="10|25",
        tau_grid="0.05|0.10",
        delta_grid="2.5",
        strength_cost_grid="10",
        grid="",
    )


def test_build_points_both_is_union_not_full_cartesian() -> None:
    args = _base_args()
    points = rac.build_points(args)
    ids = sorted(p.grid_point_id for p in points)
    assert len(points) == 3
    assert ids == ["c10_t0.05_d2.5", "c10_t0.10_d2.5", "c25_t0.05_d2.5"]


def test_build_points_custom_normalizes_float_tokens() -> None:
    args = argparse.Namespace(
        scenario="custom",
        cost_grid="",
        tau_grid="",
        delta_grid="",
        strength_cost_grid="",
        grid="cost_bps=10|10.0;tau=0.1|0.10;delta=2.5|2.50",
    )
    points = rac.build_points(args)
    assert len(points) == 1
    assert points[0].grid_point_id == "c10_t0.1_d2.5"


def test_build_points_custom_keeps_precision_distinctions() -> None:
    args = argparse.Namespace(
        scenario="custom",
        cost_grid="",
        tau_grid="",
        delta_grid="",
        strength_cost_grid="",
        grid="cost_bps=10;tau=0.051|0.052;delta=2.5",
    )
    points = rac.build_points(args)
    ids = sorted(p.grid_point_id for p in points)
    assert len(points) == 2
    assert ids == ["c10_t0.051_d2.5", "c10_t0.052_d2.5"]


def test_build_points_overlap_prefers_first_inserted_scenario() -> None:
    args = argparse.Namespace(
        scenario="both",
        cost_grid="10",
        tau_grid="0.05",
        delta_grid="2.5",
        strength_cost_grid="10",
        grid="",
    )
    points = rac.build_points(args)
    by_id = {p.grid_point_id: p for p in points}
    assert by_id["c10_t0.05_d2.5"].scenario == "cost"


def test_load_child_overrides_rejects_pathlike_key(tmp_path: Path) -> None:
    p = tmp_path / "override.json"
    p.write_text(json.dumps({"src/train_factor_lstm_mc_dropout.py": "ablation"}), encoding="utf-8")
    with pytest.raises(ValueError, match="basenames only"):
        rac.load_child_overrides(p)


def test_append_train_runtime_flags_respects_force_train() -> None:
    cmd = ["python", "train.py"]
    rac.append_train_runtime_flags(
        cmd,
        force_train=False,
        deterministic_mode=True,
        train_amp=False,
    )
    assert "--overwrite" not in cmd
    assert "--non-deterministic" not in cmd
    assert "--amp" not in cmd

    cmd2 = ["python", "train.py"]
    rac.append_train_runtime_flags(
        cmd2,
        force_train=True,
        deterministic_mode=False,
        train_amp=True,
    )
    assert "--overwrite" in cmd2
    assert "--non-deterministic" in cmd2
    assert "--amp" in cmd2


def test_model_output_dir_for_seed_uses_seed_suffix(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    out = rac.model_output_dir_for_seed(root, "equity", 21, 63, "factors_plus_macro", 124)
    assert out.name == "factor_h21_ts63__ab_factors_plus_macro__seed_124"


def test_resolve_child_flag_form_dry_run_does_not_probe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fail_probe(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("probe should not run in dry-run mode")

    monkeypatch.setattr(rac, "probe_child_ablation_mode_support", fail_probe)
    child = tmp_path / "train_factor_lstm_mc_dropout.py"
    child.write_text("print('x')", encoding="utf-8")
    would_probe: list[str] = []
    form, source, _ = rac.resolve_child_flag_form(
        child_script=child,
        overrides={},
        cache={},
        dry_run=True,
        project_root=tmp_path,
        would_probe=would_probe,
    )
    assert form == "ablation"
    assert source == "dryrun-default"
    assert would_probe == ["train_factor_lstm_mc_dropout.py"]


def test_build_ranking_pushes_null_es_to_bottom() -> None:
    agg = pd.DataFrame(
        [
            {
                "scenario": "cost",
                "grid_point_id": "c10_t0.05_d2.5",
                "split": "val",
                "cost_bps": 10.0,
                "tau": 0.05,
                "delta": 2.5,
                "net_bl_ann_sharpe_mean": 1.0,
                "bl_es_95_mean": 0.2,
                "bl_es_99_mean": 0.3,
                "avg_turnover_bl_mean": 0.1,
            },
            {
                "scenario": "cost",
                "grid_point_id": "c25_t0.05_d2.5",
                "split": "val",
                "cost_bps": 25.0,
                "tau": 0.05,
                "delta": 2.5,
                "net_bl_ann_sharpe_mean": 1.0,
                "bl_es_95_mean": float("nan"),
                "bl_es_99_mean": float("nan"),
                "avg_turnover_bl_mean": 0.05,
            },
        ]
    )
    notes: list[str] = []
    rank = rac.build_ranking(agg, split_screen="val", warn_notes=notes)
    assert list(rank["grid_point_id"]) == ["c10_t0.05_d2.5", "c25_t0.05_d2.5"]
    assert "ranking_null_es_promoted_to_inf" in notes


def test_backtest_parse_args_accepts_model_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    argv = [
        "backtest_bl_factor_monthly.py",
        "--universe",
        "equity",
        "--symbols-file",
        "configs/us_equity_symbols_top300.txt",
        "--split-spec",
        "configs/splits/wf_ratio_k03.json",
        "--model-path",
        "models/equity/factor_h21_ts63/lstm_mc_dropout.pt",
        "--train-metrics-path",
        "models/equity/factor_h21_ts63/train_metrics.json",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    args = bbfm.parse_args()
    assert args.model_path.endswith("lstm_mc_dropout.pt")
    assert args.train_metrics_path.endswith("train_metrics.json")
