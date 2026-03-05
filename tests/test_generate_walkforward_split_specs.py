from __future__ import annotations

import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import generate_walkforward_split_specs as gws  # noqa: E402


def _base_argv() -> list[str]:
    return [
        "generate_walkforward_split_specs.py",
        "ratio_anchor",
        "--universe",
        "equity",
    ]


def _parse(argv: list[str]):
    parser = gws.build_parser()
    return parser.parse_args(argv[1:])


def test_parse_args_defaults() -> None:
    args = _parse(_base_argv())
    assert args.out_dir == "configs/splits"
    assert args.overwrite is False
    assert tuple(args.split_ratio) == (70, 15, 15)
    assert tuple(args.largeN_split_ratio) == (80, 10, 10)
    assert args.min_val_count == 1
    assert args.min_test_count == 1
    assert args.max_folds == 5


def test_mode_required() -> None:
    parser = gws.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_rejects_unknown_mode() -> None:
    parser = gws.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "obsolete_anchor",
                "--universe",
                "equity",
            ]
        )


def test_parse_args_rejects_nonpositive_thresholds() -> None:
    argv = _base_argv() + ["--min-val-count", "0"]
    with pytest.raises(SystemExit):
        _parse(argv)

    argv = _base_argv() + ["--max-folds", "-1"]
    with pytest.raises(SystemExit):
        _parse(argv)


def test_output_paths_guard(tmp_path: Path) -> None:
    existing = tmp_path / "wf_ratio_k01.json"
    existing.write_text("{}", encoding="utf-8")
    manifest = tmp_path / "wf_ratio_manifest.json"

    with pytest.raises(FileExistsError, match="overwrite is disabled"):
        gws.ensure_output_paths_available([existing, manifest], overwrite=False)

    # Overwrite mode should allow existing outputs.
    gws.ensure_output_paths_available([existing, manifest], overwrite=True)


def test_counts_from_ratio_is_strict_and_does_not_override() -> None:
    tr, va, te = gws._counts_from_ratio(
        eligible_count=6177,
        ratio=(70, 15, 15),
        min_val_count=1,
        min_test_count=1,
    )
    assert (tr, va, te) == (4324, 927, 926)

    with pytest.raises(ValueError, match="violate minimum constraints"):
        gws._counts_from_ratio(
            eligible_count=6177,
            ratio=(70, 15, 15),
            min_val_count=2000,
            min_test_count=2000,
        )
