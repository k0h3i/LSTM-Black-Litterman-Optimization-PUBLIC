# LSTM-Augmented Black-Litterman Optimization

This repository is the public code snapshot for a quantitative portfolio research pipeline that combines LSTM factor forecasting with Black-Litterman portfolio construction for US equities. The active path uses a factor-view architecture (`views << assets`) with MC Dropout to estimate both expected views and uncertainty (`Omega`), then feeds those into a monthly BL allocation engine with turnover and transaction-cost controls.

High-level workflow:
- build canonical inputs and stage macro data
- construct the equity factor panel and split specs
- train the factor LSTM
- run BL backtests, ablations, and control sweeps
- generate reports and diagnostics from saved artifacts

## Public Snapshot

This public repository intentionally excludes large or generated artifacts, including:
- `data/`
- `staging/`
- `curated/`
- `models/`
- `results/`

Scratch notebooks, private paper material, and internal legacy notes are also omitted. Paths under those directories in the docs refer to artifacts you generate locally when reproducing the workflow.

## Environment

Use a local virtual environment and install the base dependencies:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Optional WRDS online-ingest dependency:

```bat
python -m pip install -r requirements-wrds.txt
```

`wrds` is only needed for the optional WRDS online import path. If it is not available for your Python version yet, use bundled-import mode or a Python 3.12/3.13 environment for WRDS-specific steps.

## Command Source Of Truth

Use [`notes/reproducibility.md`](notes/reproducibility.md) for the canonical command log. That document contains the runnable workflow for:
- canonical data ingress and validation
- candidate-universe and factor-panel construction
- split generation and sequence building
- model training and attribution
- backtesting, ablations, and control sweeps
- bootstrap significance testing and downstream diagnostics

This README is intentionally kept as a short orientation document rather than a second command reference.

## Required CLI Contract

For pipeline and model/backtest entrypoints, pass:
- `--universe <label>`
- `--symbols-file <path>`

No script should assume a universe label or symbols file by default.

Serialized metadata/config path fields follow:
- project-root-relative values only
- forward slash separators (`/`)
- `path_style=project_relative_v1`

Readers still support legacy absolute-path artifacts for backward compatibility.

Canonical example symbols file:
- `configs/us_equity_symbols_top300.txt`

## Repository Guide

Key code paths:
- `src/pipeline.py` for staging and macro joins
- `src/build_equity_factor_panel.py` for factor-panel construction
- `src/sequence_factor_lstm.py` for sequence generation
- `src/train_factor_lstm_mc_dropout.py` for model training
- `src/backtest_bl_factor_monthly.py` for BL backtesting
- `src/run_feature_ablations.py` and `src/run_ablation_controls.py` for evaluation sweeps

Supporting docs:
- `notes/reproducibility.md` for the full reproducible workflow
- `notes/README.md` for the notes index

## Output Contract

Core generated artifact families:
- staged and curated datasets under `staging/` and `curated/`
- trained models under `models/`
- run outputs under `results/`
- plots and reporting artifacts under `reports/figures` and `results/`

Common run-level outputs include:
- `summary.json`
- `monthly.csv`
- `config_snapshot.json`
- `omega_calibration_summary.json`
- `universe_snapshot.json`

## Notes

If you are trying to reproduce the pipeline end to end, start with [`notes/reproducibility.md`](notes/reproducibility.md), not this README.
