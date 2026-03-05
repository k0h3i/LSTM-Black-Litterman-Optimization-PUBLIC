from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import sequence_factor_lstm as sfl  # noqa: E402
import check_sweep_contract as csc  # noqa: E402


def test_require_int_accepts_numeric_string() -> None:
    assert sfl._require_int("21", "horizon") == 21


def test_require_int_rejects_none() -> None:
    with pytest.raises(ValueError, match="horizon"):
        sfl._require_int(None, "horizon")


def test_current_sequence_signature_rejects_missing_required_ints() -> None:
    args = argparse.Namespace(horizon=None, time_steps=63, factor_set="px5")
    with pytest.raises(ValueError, match="horizon"):
        sfl.current_sequence_signature(
            args=args,
            spec={"split_label": "wf_ratio_k03", "windows": {}},
            ablation_mode="none",
            ablation_seed=123,
            include_macro=False,
            macro_cols=[],
            feature_cols=["MKT"],
            symbols_file_sha1="abc",
        )


def test_to_int_like_accepts_intlike_values() -> None:
    assert csc.to_int_like("4", "field") == 4
    assert csc.to_int_like("4.0", "field") == 4


def test_to_int_like_rejects_none_or_invalid() -> None:
    with pytest.raises(ValueError, match="field"):
        csc.to_int_like(None, "field")
    with pytest.raises(ValueError, match="field"):
        csc.to_int_like("abc", "field")
