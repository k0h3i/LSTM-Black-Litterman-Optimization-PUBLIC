# Reproducibility Commands (Terminal-Only, Core Happy Path)

This is the canonical command path for the active **Phase 1 equity-factor reset** workflow.

Public snapshot note:
- This repository does not ship generated `data/`, `staging/`, `curated/`, `models/`, or `results/` artifacts.
- Paths under those directories in this document are expected outputs you create locally after running the workflow.
- Legacy ETF-era notes and compatibility wrappers are intentionally omitted from the public snapshot.

## Required Environment

```bat
set HF_TOKEN=YOUR_HF_TOKEN
```

Optional WRDS online-ingest dependency:

```bat
python -m pip install -r requirements-wrds.txt
```

`wrds` is only required for the optional WRDS online import path. If it is not available for your Python version yet, use local bundle import or a Python 3.12/3.13 environment for WRDS-specific steps.

## Path Policy

- Metadata/config path fields are serialized as project-root-relative paths with `/`.
- Legacy absolute-path artifacts remain readable by reporting/contract scripts.

## 1) Canonical Raw Data Ingress

Choose one HF path:

Path A (default, auto-materialize):

```bat
python scripts\download_data.py
python scripts\validate_canonical.py
python src\pipeline.py stage --universe equity --symbols-file configs\us_equity_symbols_top300.txt
python src\pipeline.py stage_macro --universe equity --symbols-file configs\us_equity_symbols_top300.txt --pull-vix-fred
python src\pipeline.py curate --universe equity --symbols-file configs\us_equity_symbols_top300.txt --with-macro --join-vix-fred --macro-lag 1
```

Path B (manual promotion from raw, only when needed):

```bat
python scripts\download_data.py --no-materialize
python scripts\materialize_canonical.py --source huggingface --latest --replace --verify
python scripts\validate_canonical.py
python src\pipeline.py stage --universe equity --symbols-file configs\us_equity_symbols_top300.txt
python src\pipeline.py stage_macro --universe equity --symbols-file configs\us_equity_symbols_top300.txt --pull-vix-fred
python src\pipeline.py curate --universe equity --symbols-file configs\us_equity_symbols_top300.txt --with-macro --join-vix-fred --macro-lag 1
```

Do not run both Path A and Path B back-to-back unless you intentionally want to replace canonical again.

Operational note:
- `curate` requires `staging/equity/stock_prices.parquet` from `pipeline.py stage`.
- If `curate` fails with missing staged stock prices, run `python src\pipeline.py stage --universe ... --symbols-file ...` first, then retry `curate`.

Expected output:
- `data/raw/huggingface/snapshot_<...>/bundle_manifest.json`
- `data/raw/huggingface/snapshot_<...>/SUCCESS`
- `data/raw/huggingface/LATEST`
- `data/download_manifest.json`

## 1.1) WRDS Raw Import (Optional Path)

```bat
python scripts\import_wrds_bundle.py --bundle <path_to_wrds_export> --materialize --verify
python scripts\validate_canonical.py
```

WRDS online + fallback command:

```bat
python scripts\import_wrds_bundle.py --online --wrds-username <wrds_user> --wrds-sql-dir scripts\wrds_sql --bundle <path_to_wrds_export> --materialize --verify
python scripts\validate_canonical.py
```

Interactive Duo preflight wrapper:

```bat
python scripts\run_wrds_import_with_duo.py --wrds-username <wrds_user> --wrds-sql-dir scripts\wrds_sql --bundle <path_to_wrds_export> --materialize --verify --replace-canonical
python scripts\validate_canonical.py
```

Online mode requires SQL files in `scripts\wrds_sql`:
- required: `stock_prices.sql`, `stock_profile.sql`, `stock_shares_outstanding.sql`
- optional: `stock_statement.sql`, `stock_split_events.sql`, `stock_dividend_events.sql`
- on online failure, importer falls back to `--bundle` when provided.

Expected output:
- `data/raw/wrds/run_<...>/bundle_manifest.json`
- `data/raw/wrds/run_<...>/SUCCESS`
- `data/raw/wrds/LATEST`
- `data/download_manifest.json`

## 1.2) Explicit Canonical Materialization (Any Source)

```bat
python scripts\materialize_canonical.py --source huggingface --latest --replace --verify
python scripts\materialize_canonical.py --source wrds --bundle-id run_YYYYMMDD_HHMM --replace --verify
python scripts\validate_canonical.py
```

Notes:
- Raw bundles are immutable. Reusing an existing explicit bundle id/run id fails by design.
- Canonical replacement requires `--replace` (or `--replace-canonical` on auto-materialize scripts).
- Canonical commit marker is `data/download_manifest.json`; validation requires full manifest hash match.
- Files under `data/` not referenced in the manifest are preserved and ignored by validator/gate.
- Coverage caveat: not all tables share the same history window. Treat snapshot/late-start tables (for example `stock_profile.parquet`, `stock_statement.parquet`) as metadata unless you add explicit as-of joins and coverage checks.

Managed canonical overwrite allowlist:
- `stock_prices.parquet`
- `stock_shares_outstanding.parquet`
- `stock_profile.parquet`
- `stock_split_events.parquet`
- `stock_dividend_events.parquet`
- `daily_treasury_yield.parquet`
- `exchange_rate.parquet`
- `stock_sec_filing.parquet`
- `company_tickers.json`
- `download_manifest.json`

## 2) Build Top-300 US Candidate Universe + Sector Map

```bat
python src\build_equity_candidate_universe.py --universe equity --candidate-size 300
```

Expected output:
- `configs/us_equity_symbols_top300.txt`
- `curated/equity/candidate_universe_ranked.parquet`
- `curated/equity/candidate_universe_report.json`
- `curated/equity/sector_map.parquet`
- `curated/equity/sector_map.csv`

## 3) Build Survivorship-Aware Constituents History (Hybrid Default)

```bat
python src\build_constituent_history.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --mode hybrid --output data\constituents_history.parquet --report-out data\constituents_history_report.json
```

Expected output:
- `data/constituents_history.parquet`
- `data/constituents_history_report.json`

## 4) Macro Staging + Curated Macro Panel

```bat
python src\pipeline.py stage --universe equity --symbols-file configs\us_equity_symbols_top300.txt
python src\pipeline.py stage_macro --universe equity --symbols-file configs\us_equity_symbols_top300.txt --pull-vix-fred
python src\pipeline.py curate --universe equity --symbols-file configs\us_equity_symbols_top300.txt --with-macro --join-vix-fred --macro-lag 1
```

Strict prerequisite:
- Always run `pipeline.py stage` before `curate` on a fresh/reset workspace.

Expected output:
- `staging/macro/daily_treasury_yield.parquet`
- `staging/macro/treasury_features.parquet`
- `staging/macro/exchange_rate.parquet`
- `staging/macro/vix_fred.parquet`
- `curated/equity/panel_with_macro.parquet`
- `reports/equity/panel_with_macro_quality.json` (includes `macro_lag_trading_days`)

## 5) Build Equity-Factor Panel

```bat
python src\build_equity_factor_panel.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --universe-policy constituent_history --constituents-file data\constituents_history.parquet --return-mode total
```

Expected output:
- `curated/equity/panel_with_macro.parquet`
- `curated/equity/universe_schedule.parquet`
- `curated/equity/factor_daily.parquet`
- `curated/equity/factor_exposures.parquet`
- `curated/equity/universe_snapshot.json`
- `curated/equity/universe_quality_report.json`

## 5.1) Generate Split Specs (Ratio Mode)

```bat
python src\generate_walkforward_split_specs.py ratio_anchor --universe equity --panel panel_with_macro --split-ratio 70,15,15 --largeN-threshold 50000 --largeN-split-ratio 80,10,10 --min-val-count 1 --min-test-count 1 --horizon 21 --time-steps 63 --max-folds 5 --split-label-prefix wf_ratio --out-dir configs\splits --overwrite
```

## 6) Build Factor Sequences (Baseline: Factors Only)

```bat
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json
```

Expected output:
- `curated/equity/factor_sequences/h21_ts63/`
- `curated/equity/factor_sequences/h21_ts63/split_meta.json`
- `curated/equity/factor_sequences/h21_ts63/horizon_membership_report.json`

## 7) Build Factor Sequences (With Macro Inputs)

```bat
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation factors_plus_macro --macro-cols spread_10y_2y,spread_10y_3m,spread_5y_2y
```

Strict policy:
- Use macro only for macro-related modes.
- `factors_only` -> no macro.
- `macro_only` -> macro required.
- `factors_plus_macro` -> macro required.
- `factors_plus_shuffled_macro` -> macro required.
- `none` -> baseline mode; macro optional, but in strict workflow keep this as non-macro baseline and use explicit macro ablation modes for macro experiments.
- Keep `--ablation none` for unsuffixed baseline artifacts only.
- Do not use `--ablation none --include-macro` when baseline artifacts already exist unless you intentionally pass `--overwrite`.

Expected output updates:
- `split_meta.json` contains:
  - `include_macro=true`
  - `macro_cols`
  - `feature_cols`
  - `macro_lag_trading_days`
- `X_train.npy` feature dimension increases vs baseline.

## 7.1) Build Factor Sequences (Phase 1.5 Ablations)

```bat
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation factors_only
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation factors_plus_macro
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation macro_only
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation factors_plus_shuffled_macro --ablation-seed 123
```

Expected:
- `ablation=none` keeps the default unsuffixed path (`h21_ts63`).
- Non-none modes use suffixed paths (`h21_ts63__ab_<mode>`).
- Split metadata includes:
  - `ablation_mode`
  - `ablation_seed`
  - `macro_lag_trading_days`
  - `macro_lag_source`
  - `macro_shuffle_applied`.

## 8) Train Factor LSTM

```bat
python src\train_factor_lstm_mc_dropout.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --epochs 15 --seed 123
```

Expected output:
- `models/equity/factor_h21_ts63/lstm_mc_dropout.pt`
- `models/equity/factor_h21_ts63/train_metrics.json`
- `train_metrics.json` includes:
  - `include_macro`
  - `factor_cols`
  - `macro_cols`
  - `feature_cols`
  - `macro_lag_trading_days`
  - `weight_decay`
  - `deterministic_mode=true`
  - `determinism_flags`

Optional throughput tuning (defaults unchanged):

```bat
python src\train_factor_lstm_mc_dropout.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --epochs 15 --seed 123 --batch-size 1024 --num-workers 4
```

Optional regularization tuning (no pipeline math change):

```bat
python src\train_factor_lstm_mc_dropout.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --epochs 15 --seed 123 --weight-decay 0.0001
```

Policy note:
- Use throughput/speed tuning for pre-training iteration only.
- For final/full training runs used for reporting, use the fixed planned training setup with deterministic mode enabled.
- Deterministic mode is not only for testing; it is the standard mode for reproducible baseline/final runs.
- Deterministic mode can reduce GPU utilization because cuDNN autotune is disabled (`cudnn.benchmark=false`) and deterministic kernels are enforced.
- AMP (`--amp`) can run with deterministic mode; they are independent toggles.
- For strict hash-level reproducibility checks, keep AMP off.
- For speed exploration, enable AMP and optionally add `--non-deterministic`.
- If you have a high-VRAM GPU (for example 24GB class), use larger batch sizes (`--batch-size 1024` and optionally `2048` if stable) for throughput tuning.

- Recommended final-model workflow: first run one full-size speed/sanity pass with `--non-deterministic` (and optional `--amp`).
- Then rerun the exact final config with deterministic mode ON (omit `--non-deterministic`) as the reproducible record run.

Speed exploration (opt out of deterministic mode):

```bat
python src\train_factor_lstm_mc_dropout.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --epochs 15 --seed 123 --batch-size 1024 --num-workers 4 --non-deterministic
```

## 8.1) Train Factor LSTM (Ablation + Attribution)

```bat
python src\train_factor_lstm_mc_dropout.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation factors_plus_macro --epochs 15 --seed 123 --attr-split val --attr-repeats 5
```

Expected output additions:
- `models/equity/factor_h21_ts63__ab_factors_plus_macro/attribution_perm_importance.csv`
- `train_metrics.json` includes:
  - `ablation_mode`, `ablation_seed`
  - `attribution_split_requested`, `attribution_split_used`
  - `attribution_group_summary`.

## 8.1) Overwrite Guard Behavior

By default, sequence/model paths are guarded against incompatible reruns.

If you intentionally replace artifacts, use:

```bat
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --include-macro --macro-cols spread_10y_2y,spread_10y_3m,spread_5y_2y --overwrite
python src\train_factor_lstm_mc_dropout.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --epochs 15 --seed 123 --overwrite
```

Opt-out of strict deterministic mode (speed-first path):

```bat
python src\train_factor_lstm_mc_dropout.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --epochs 15 --seed 123 --non-deterministic
```

## Optional: Strict Gate Mode (Pre-Training Only)

Use this when you want fail-fast gate enforcement for pre-training readiness.

```bat
python src\build_equity_candidate_universe.py --universe equity --candidate-size 300 --strict
python src\build_constituent_history.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --mode hybrid --output data\constituents_history.parquet --report-out data\constituents_history_report.json
python src\build_equity_factor_panel.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --universe-policy constituent_history --constituents-file data\constituents_history.parquet --require-constituent-history --return-mode total --require-fresh --download-manifest-max-age-days 30 --dq-strict --dq-no-nonpositive-close --dq-min-active-symbols 20
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --require-fresh --download-manifest-max-age-days 30
python src\train_factor_lstm_mc_dropout.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --epochs 15 --seed 123 --require-fresh --download-manifest-max-age-days 30
```

Gate behavior defaults:
- Missing/invalid canonical manifest is blocking unless `--allow-missing-manifest` is explicitly passed.
- Staleness is warning-only by default and becomes blocking with `--require-fresh`.
- Set `--download-manifest-max-age-days 0` to disable staleness checks.

Expected additional artifacts:
- `curated/equity/exclusions.csv`
- `curated/equity/universe_membership_log.parquet`
- `curated/equity/factor_meta.json`

## Candidate Builder Smoke + Determinism Check

```bat
python src\build_equity_candidate_universe.py --universe equity --candidate-size 300
for /f "tokens=1" %%H in ('certutil -hashfile configs\us_equity_symbols_top300.txt SHA1 ^| findstr /R "^[0-9A-F][0-9A-F]"') do @echo First SHA1: %%H
python src\build_equity_candidate_universe.py --universe equity --candidate-size 300
for /f "tokens=1" %%H in ('certutil -hashfile configs\us_equity_symbols_top300.txt SHA1 ^| findstr /R "^[0-9A-F][0-9A-F]"') do @echo Second SHA1: %%H
```

Expected:
- First SHA1 equals Second SHA1
- `curated/equity/candidate_universe_report.json` has `candidate_size_selected`, thresholds, chosen columns, and sector coverage.

## Macro-Inclusion Smoke + Determinism Check

```bat
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json
for /f "tokens=*" %%A in ('python -c "import numpy as np;print(np.load(r'curated/equity/factor_sequences/h21_ts63/X_train.npy',mmap_mode='r').shape)"') do @echo Baseline shape: %%A

python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --include-macro --macro-cols spread_10y_2y,spread_10y_3m,spread_5y_2y
for /f "tokens=*" %%A in ('python -c "import numpy as np;print(np.load(r'curated/equity/factor_sequences/h21_ts63/X_train.npy',mmap_mode='r').shape)"') do @echo Macro shape: %%A
```

Expected:
- Macro run has larger feature dimension than baseline.
- `split_meta.json` reflects `include_macro=true` and ordered `feature_cols`.

## Overwrite-Guard Smoke Check

```bat
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --include-macro --macro-cols spread_10y_2y,spread_10y_3m,spread_5y_2y
```

Expected:
- Second command fails with incompatible-artifact mismatch unless `--overwrite` is supplied.

## Phase 1.5 Smoke Checks

### 1) `ablation=none` compatibility

```bat
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation none
```

Expected:
- Path is unchanged (`curated/equity/factor_sequences/h21_ts63`).

### 2) Shuffled-macro determinism

```bat
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation factors_plus_shuffled_macro --ablation-seed 123
for /f "tokens=1" %%H in ('certutil -hashfile curated\equity\factor_sequences\h21_ts63__ab_factors_plus_shuffled_macro\X_train.npy SHA256 ^| findstr /R "^[0-9A-F][0-9A-F]"') do @echo First: %%H
python src\sequence_factor_lstm.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation factors_plus_shuffled_macro --ablation-seed 123 --overwrite
for /f "tokens=1" %%H in ('certutil -hashfile curated\equity\factor_sequences\h21_ts63__ab_factors_plus_shuffled_macro\X_train.npy SHA256 ^| findstr /R "^[0-9A-F][0-9A-F]"') do @echo Second: %%H
```

Expected:
- First and Second hashes match.

### 3) Attribution determinism

```bat
python src\train_factor_lstm_mc_dropout.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation factors_plus_macro --seed 123 --epochs 15 --attr-split val --attr-repeats 5
for /f "tokens=1" %%H in ('certutil -hashfile models\equity\factor_h21_ts63__ab_factors_plus_macro\attribution_perm_importance.csv SHA256 ^| findstr /R "^[0-9A-F][0-9A-F]"') do @echo Attr First: %%H
python src\train_factor_lstm_mc_dropout.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --split-spec configs\splits\wf_ratio_k03.json --ablation factors_plus_macro --seed 123 --epochs 15 --attr-split val --attr-repeats 5 --overwrite
for /f "tokens=1" %%H in ('certutil -hashfile models\equity\factor_h21_ts63__ab_factors_plus_macro\attribution_perm_importance.csv SHA256 ^| findstr /R "^[0-9A-F][0-9A-F]"') do @echo Attr Second: %%H
```

Expected:
- Attr First and Attr Second hashes match.

### 4) Backtest hardening counters + HS VaR/ES diagnostics

```bat
python src\backtest_bl_factor_monthly.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --horizon 21 --time-steps 63 --ablation factors_plus_macro --split val --split-spec configs\splits\wf_ratio_k03.json --risk-model factor --factor-sigma-specvar-floor 1e-8 --mc-samples 100 --lookback 252 --sigma-shrinkage oas --tau 0.05 --delta 2.5 --cost-bps 50 --seed 123 --risk-metrics-basis net --risk-metrics-levels 0.95,0.99 --risk-metrics-min-samples 24
```

Expected:
- `summary.json` includes telemetry fields:
  - `sigma_repair_count`
  - `omega_repair_count`
  - `sigma_post_repair_count`
  - `solver_fallback_count`
  - `nan_guard_fail_count`
  - `risk_model_factor_dates`
  - `risk_model_asset_dates`
  - `risk_model_fallback_count`
- `summary.json.config.risk_model_requested` is present (`asset` or `factor`).
- `summary.json.risk_diagnostics` exists with:
  - `method=historical`
  - `frequency=rebalance_period` (monthly under current settings)
  - `return_type=log`
  - `quantile_method`
  - per-portfolio `n`, `n_dropped`, and level keys (`q_95`, `var_95`, `es_95`, `q_99`, `var_99`, `es_99`).
- If samples are below `--risk-metrics-min-samples`, schema stays stable and values are null with warnings under `risk_diagnostics.notes`.
- If sector map exists, diagnostics-only artifacts are emitted:
  - `results/<date>/<run_tag>/sector_weights_by_rebalance.csv`
  - `summary.json.sector_diagnostics`

Risk diagnostics are reporting-only in this phase. Future ES/CVaR optimization use is deferred.

### 5) Full 4-mode matrix runner

```bat
python src\run_feature_ablations.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k03.json --horizon 21 --time-steps 63 --risk-model factor
```

Optional trainer passthrough tuning from runner:

```bat
python src\run_feature_ablations.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k03.json --horizon 21 --time-steps 63 --risk-model factor --batch-size 1024 --num-workers 4
python src\run_feature_ablations.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k03.json --horizon 21 --time-steps 63 --risk-model factor --batch-size 1024 --num-workers 4 --train-non-deterministic
```

Expected:
- `results/<date>/ablation_feature_matrix/ablation_summary.csv` with all four modes.
- Runner summary includes:
  - `risk_model`
  - `risk_model_factor_dates`
  - `risk_model_asset_dates`
  - `risk_model_fallback_count`
  - `bl_var_95`, `bl_es_95`, `bl_var_99`, `bl_es_99`
  - `mkt_var_95`, `mkt_es_95`, `mkt_var_99`, `mkt_es_99`
  - `bl_risk_n`, `mkt_risk_n`.
- If `delta_bl_mkt` remains negative across modes, do not treat that run as final-training-ready.
- First tune BL/portfolio controls (`tau`, `delta`, `omega-calibration`, `omega-error-window`, `omega-corr-shrink-gamma`, turnover/cost controls) and rerun matrix checks.

### 6) Control runner (train once per seed, scenario sweeps, deterministic TEST confirm)

Default screening uses `--repeats 3` for speed. Use `--repeats 5` when comparing close/noisy candidates.

Seed-isolation policy:
- Control runner now passes per-seed model output suffixes (`__seed_<seed>`) to trainer.
- Repeats with different seeds no longer collide on trainer signature guards in shared model directories.
- `--force-train` is only for intentional retrain/refresh, not required for normal repeat sweeps.

Dry-run first (no child process probes, no writes):

```bat
python src\run_ablation_controls.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k03.json --horizon 21 --time-steps 63 --ablation-mode factors_plus_macro --scenario both --risk-model asset --num-workers 8 --train-amp --dry-run
```

Cost scenario:

```bat
python src\run_ablation_controls.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k03.json --horizon 21 --time-steps 63 --ablation-mode factors_plus_macro --scenario cost --cost-grid 0|5|10|25|50 --risk-model asset --num-workers 8 --train-amp --tag controls_cost --overwrite
```

BL-strength scenario:

```bat
python src\run_ablation_controls.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k03.json --horizon 21 --time-steps 63 --ablation-mode factors_plus_macro --scenario bl_strength --strength-cost-grid 10|50 --tau-grid 0.01|0.05|0.10 --delta-grid 1.5|2.5|4.0 --risk-model asset --num-workers 8 --train-amp --tag controls_strength --overwrite
```

Both scenarios (union, not full cost*tau*delta cartesian):

```bat
python src\run_ablation_controls.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k03.json --horizon 21 --time-steps 63 --ablation-mode factors_plus_macro --scenario both --risk-model asset --num-workers 8 --train-amp --tag controls_both --overwrite
```

Custom full-cartesian override:

```bat
python src\run_ablation_controls.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k03.json --horizon 21 --time-steps 63 --ablation-mode factors_plus_macro --scenario custom --grid "cost_bps=10|50;tau=0.01|0.05|0.10;delta=1.5|2.5|4.0" --risk-model asset --num-workers 8 --train-amp --tag controls_custom --overwrite
```

Notes:
- Control runner forwards `--weight-decay` to trainer and includes it in train-cache signature keying.
- Sequence artifacts are now validated against split windows before reuse; incompatible split metadata triggers automatic sequence rebuild in runner mode.
- Backtest `summary.json` now includes `omega_calibration_coverage` for hybrid Omega runs (per-factor alpha/error-history coverage).

Default confirmation behavior:
- VAL screening ranks points.
- Top-K TEST confirmation retrains deterministically with `confirm_seed` (default `seed_base`).
- `--confirm-use-screen-model` is opt-in only.

Expected artifacts:
- `results/<date>/<tag>/control_runs_long.csv`
- `results/<date>/<tag>/control_summary.csv`
- `results/<date>/<tag>/control_ranking.csv`
- `results/<date>/<tag>/control_confirm_test_topk.csv` (when ranking rows exist)
- `results/<date>/<tag>/train_cache.json`
- `results/<date>/<tag>/child_flag_support.json`

Locked deterministic control run (current reference):
- Date/tag: `2026-02-27/ablation_controls_both_b1028_det`
- Command used:

```bat
python src\run_ablation_controls.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k03.json --horizon 21 --time-steps 63 --ablation-mode factors_plus_macro --scenario both --risk-model asset --batch-size 1028 --num-workers 8 --repeats 3 --confirm-top-k 5 --tag ablation_controls_both_b1028_det --overwrite
```

- Run integrity:
- `grid_points=21`
- `repeats=3`
- `confirm_runs=5`
- `total_runs=68`
- `control_runs_long.csv`: `68/68` rows with `status=ok`
- deterministic training path confirmed in cache (`train_non_deterministic=false`, `train_amp=false`, seeds `123,124,125`)

- VAL ranking top candidate:
- `grid_point_id=c10_t0.10_d1.5`
- `net_bl_ann_sharpe_mean=1.139751`
- `delta_bl_mkt_mean=-0.136056`

- TEST confirm top-5 (all `status=ok`, positive `delta_bl_mkt`):
- `c10_t0.10_d1.5` -> `delta_bl_mkt=+0.126060`
- `c10_t0.10_d2.5` -> `delta_bl_mkt=+0.116200`
- `c0_t0.05_d2.5` -> `delta_bl_mkt=+0.113928`
- `c10_t0.10_d4.0` -> `delta_bl_mkt=+0.092041`
- `c5_t0.05_d2.5` -> `delta_bl_mkt=+0.114217`

Locked deterministic cross-fold control run (`wf_ratio_k01..k05`):
- Tags:
  - `2026-02-27/ablation_controls_both_b1028_det_k01`
  - `2026-02-28/ablation_controls_both_b1028_det_k02`
  - `2026-02-28/ablation_controls_both_b1028_det_k03`
  - `2026-02-28/ablation_controls_both_b1028_det_k04`
  - `2026-02-28/ablation_controls_both_b1028_det_k05`
- Command pattern used per fold:

```bat
python src\run_ablation_controls.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k0X.json --horizon 21 --time-steps 63 --ablation-mode factors_plus_macro --scenario both --risk-model asset --batch-size 1028 --num-workers 8 --repeats 3 --confirm-top-k 5 --tag ablation_controls_both_b1028_det_k0X --overwrite --force-sequence --force-train
```

- Per-fold run integrity:
  - `k01: 68/68 ok`
  - `k02: 68/68 ok`
  - `k03: 67/68 ok` (single failed row: `bl_strength c10_t0.01_d1.5 seed=124 split=val`)
  - `k04: 68/68 ok`
  - `k05: 68/68 ok`
- How metrics were attained:
  - Aggregated from each fold's `control_summary.csv` (VAL ranking means) and `control_confirm_test_topk.csv` (TEST confirm rows) across `k01..k05`.
  - Ranking rule unchanged (`bl_sharpe_mean` desc, then risk/turnover tie-breaks).
- Cross-fold VAL mean top candidates (5-fold average from `control_summary.csv`, split=`val`):
  - `c0_t0.05_d2.5` -> `bl_sharpe_mean=1.027953`, `delta_mean=+0.001825`
  - `c10_t0.10_d1.5` -> `bl_sharpe_mean=1.025762`, `delta_mean=+0.008210`
  - `c5_t0.05_d2.5` -> `bl_sharpe_mean=1.024995`, `delta_mean=+0.003155`
- Cross-fold TEST confirm robustness (from `control_confirm_test_topk.csv`, positive `delta_bl_mkt`):
  - `c10_t0.10_d2.5` -> `delta_mean=+0.173465` across 4 folds
  - `c5_t0.05_d2.5` -> `delta_mean=+0.173278` across 4 folds
  - `c0_t0.05_d2.5` -> `delta_mean=+0.172786` across 4 folds
  - `c10_t0.10_d1.5` -> `delta_mean=+0.154408` across 3 folds

Locked selection for next full training:
- Primary control parameter set: `c10_t0.10_d1.5` (`cost_bps=10`, `tau=0.10`, `delta=1.5`).
- Why this was selected:
  - VAL Sharpe gap vs `c0_t0.05_d2.5` is small (`1.025762` vs `1.027953`, diff `~0.00219`), so Sharpe is effectively a near-tie.
  - `c10_t0.10_d1.5` has stronger cross-fold VAL `delta_bl_mkt` (`+0.008210` vs `+0.001825`).
  - `k03` TEST confirm delta was stronger for `c10_t0.10_d1.5` (`+0.126060`) than `c0_t0.05_d2.5` (`+0.113928`).
- Caveat:
  - Single-fold VAL (especially `k03`) can still be negative while TEST confirm is positive. Do not use one-fold VAL alone for final parameter lock.

Final deterministic point-lock comparison across all folds (`k01..k05`, no AMP):
- Purpose:
  - Compare the three near-tie candidates head-to-head with the exact same deterministic control-runner settings and one-point custom grid each.
- Point-lock tags:
  - `results/2026-02-28/final_lock_k01_c10_t010_d15` .. `final_lock_k05_c10_t010_d15`
  - `results/2026-02-28/final_lock_k01_c0_t005_d25` .. `final_lock_k05_c0_t005_d25`
  - `results/2026-02-28/final_lock_k01_c5_t005_d25` .. `final_lock_k05_c5_t005_d25`
- Command pattern:

```bat
python src\run_ablation_controls.py --universe equity --symbols-file configs\us_equity_symbols_top300.txt --split-spec configs\splits\wf_ratio_k0X.json --horizon 21 --time-steps 63 --ablation-mode factors_plus_macro --scenario custom --grid "cost_bps=<cost>;tau=<tau>;delta=<delta>" --risk-model asset --batch-size 1028 --num-workers 8 --repeats 3 --confirm-top-k 1 --confirm-seed 123 --force-sequence --force-train --overwrite --tag final_lock_k0X_<point_tag>
```

Split windows used (`wf_ratio_manifest.json`, ratio-anchor 70/15/15):
- Data coverage note:
  - The latest TEST endpoint across folds is `2026-02-20` (`wf_ratio_k05`), so this lock uses data through `2026-02-20`.

| Split | Train window | Val window | Test window | Train/Val/Test counts |
|---|---|---|---|---|
| `wf_ratio_k01` | 1997-07-30 to 2014-10-03 | 2014-10-06 to 2018-06-11 | 2018-06-12 to 2022-02-11 | 4324 / 927 / 926 |
| `wf_ratio_k02` | 1997-07-30 to 2015-06-17 | 2015-06-18 to 2019-04-16 | 2019-04-17 to 2023-02-14 | 4500 / 964 / 965 |
| `wf_ratio_k03` | 1997-07-30 to 2016-03-01 | 2016-03-02 to 2020-02-24 | 2020-02-25 to 2024-02-15 | 4677 / 1002 / 1002 |
| `wf_ratio_k04` | 1997-07-30 to 2016-11-08 | 2016-11-09 to 2020-12-28 | 2020-12-29 to 2025-02-19 | 4853 / 1040 / 1040 |
| `wf_ratio_k05` | 1997-07-30 to 2017-07-25 | 2017-07-26 to 2021-11-03 | 2021-11-04 to 2026-02-20 | 5030 / 1078 / 1077 |

How cross-fold aggregates were computed:
- VAL aggregates:
  - Mean of `net_bl_ann_sharpe_mean`, `delta_bl_mkt_mean`, ES, and turnover over fold `control_summary.csv` rows where `split=val` and point params match.
- TEST confirm aggregates:
  - Mean of `net_bl_ann_sharpe`, `delta_bl_mkt`, ES, and turnover over fold `control_confirm_test_topk.csv` rows where `split=test`, `status=ok`, and point params match.
- Fold count for all candidates:
  - `5/5` folds had valid VAL and TEST rows for each point.

Cross-fold aggregate results (`k01..k05`):

| Point | VAL Sharpe mean (std) | VAL delta mean (std) | VAL +delta folds | TEST Sharpe mean | TEST delta mean (std) | TEST +delta folds |
|---|---:|---:|---:|---:|---:|---:|
| `c0_t0.05_d2.5` | 1.027953 (0.147526) | +0.001825 (0.085373) | 4/5 | 0.661035 | +0.163106 (0.052461) | 5/5 |
| `c5_t0.05_d2.5` | 1.024995 (0.147290) | +0.003155 (0.085054) | 4/5 | 0.659231 | +0.163618 (0.052569) | 5/5 |
| `c10_t0.10_d1.5` | 1.025762 (0.142360) | +0.008210 (0.082722) | 4/5 | 0.661100 | +0.167804 (0.047098) | 5/5 |

Risk/turnover aggregate context:

| Point | VAL ES95 | VAL ES99 | VAL turnover | TEST ES95 | TEST ES99 | TEST turnover |
|---|---:|---:|---:|---:|---:|---:|
| `c0_t0.05_d2.5` | 0.110697 | 0.178840 | 0.077652 | 0.145462 | 0.211444 | 0.070747 |
| `c5_t0.05_d2.5` | 0.110733 | 0.178877 | 0.077652 | 0.145497 | 0.211475 | 0.070747 |
| `c10_t0.10_d1.5` | 0.110372 | 0.178769 | 0.078375 | 0.146305 | 0.211943 | 0.071635 |

Cross-fold win-rate context (from per-run `summary.json -> win_rates`):
- Metric definitions:
  - `bl_net_abs`: fraction of periods where BL net return > 0.
  - `bl_net_vs_mkt`: fraction of periods where BL net return > MKT net return.
  - `bl_net_vs_ew`: fraction of periods where BL net return > EW net return.
- Aggregation method:
  - VAL: average of fold-level means over screen seeds (`seed123/124/125`) for each fold.
  - TEST: average over fold confirm rows (`seed123`) for each fold.

| Point | Split | BL abs win rate | BL vs MKT win rate | BL vs EW win rate |
|---|---|---:|---:|---:|
| `c0_t0.05_d2.5` | `val` | 0.7012 | 0.4441 | 0.5217 |
| `c0_t0.05_d2.5` | `test` | 0.6224 | 0.4897 | 0.5636 |
| `c5_t0.05_d2.5` | `val` | 0.7007 | 0.4443 | 0.5211 |
| `c5_t0.05_d2.5` | `test` | 0.6222 | 0.4899 | 0.5632 |
| `c10_t0.10_d1.5` | `val` | 0.6967 | 0.4419 | 0.5245 |
| `c10_t0.10_d1.5` | `test` | 0.6190 | 0.4893 | 0.5669 |

Interpretation caveat:
- It is possible for `delta_bl_mkt` (Sharpe spread) to be positive while `bl_net_vs_mkt` is below 0.5.
- This indicates BL can win fewer periods but still deliver stronger risk-adjusted outcomes over the full test window.

Fold-level caveat (explicit):
- `k03` was the negative VAL fold for all three candidates:
  - `c0_t0.05_d2.5`: `delta_bl_mkt=-0.148674`
  - `c5_t0.05_d2.5`: `delta_bl_mkt=-0.146767`
  - `c10_t0.10_d1.5`: `delta_bl_mkt=-0.136056`
- Despite that, TEST confirm was positive for all three in `5/5` folds.
- Regime-boundary interpretation note (critical):
  - `k03` VAL ends on `2020-02-24` (not 2022), directly at the COVID regime break window (late-February to March 2020 shock onset).
  - This is a plausible contributor to weaker/negative VAL delta in `k03` because the fold boundary cuts across an abrupt market regime transition.
  - Treat this as a hypothesis, not proof; causality is not established without dedicated event/regime analysis.

Practical selection interpretation for next-stage training:
- Strict ranking rule (VAL Sharpe desc, then ES95/ES99/turnover asc) on this 3-point lock:
  - `1) c0_t0.05_d2.5`
  - `2) c10_t0.10_d1.5`
  - `3) c5_t0.05_d2.5`
- Practical note:
  - `c0` and `c10` remain near-tied on VAL Sharpe (`~0.00219` gap), while `c10` still has the strongest mean VAL/TEST delta among the three.

## Bootstrap Sharpe Ratio Significance Tests (Paper Section 6.9)

Post-processing step that computes bootstrap confidence intervals and hypothesis tests for the Sharpe ratio difference (BL vs Market) using existing backtest outputs. No re-training or re-backtesting required.

### Data Source

Per-period net log returns from the final_lock confirm (test) `monthly.csv` files:

```
results/2026-02-28/final_lock_k{01..05}_c10_t010_d15/confirm/custom/c10_t0.1_d1.5/seed123/monthly.csv
```

Key columns: `bl_net_logret`, `mkt_net_logret` (already net of 10 bps transaction costs).

### Command

```bat
python src\bootstrap_sharpe.py
```

### Methodology

- Loads paired (BL, Market) return series from each of 5 test folds (seed 123, confirm split)
- 10,000 bootstrap resamples per fold; annualized using sqrt(252/21) for 21-day periods
- Standard i.i.d. bootstrap with paired resampling (same index for BL and Market)
- 95% percentile confidence intervals; p-value = proportion of resamples where difference <= 0
- Pooled test concatenates all folds
- Random seed: 42

### Results (2026-02-28 final_lock)

```
Fold         N  BL Sharpe  MKT Sharpe  D.Sharpe               95% CI    p-value
-------------------------------------------------------------------------------
k01        905     0.8671      0.7349   +0.1323   [+0.0360, +0.2266]     0.0049
k02        944     0.4938      0.3334   +0.1604   [+0.0697, +0.2524]     0.0002
k03        981     0.7573      0.6312   +0.1261   [+0.0221, +0.2316]     0.0090
k04       1019     0.6714      0.4279   +0.2435   [+0.1332, +0.3534]    <0.0001
k05       1056     0.5158      0.3390   +0.1768   [+0.0778, +0.2737]     0.0004
-------------------------------------------------------------------------------
Pooled    4905     0.6480      0.4810   +0.1670   [+0.1214, +0.2133]    <0.0001

Summary:
  Folds with p < 0.05: 5/5
  All fold CIs exclude zero: True
  Pooled Sharpe difference: +0.1670
  Pooled 95% CI: [+0.1214, +0.2133]
  Pooled p-value: <0.0001
```

### Interpretation

- BL portfolio achieves statistically significant Sharpe improvement in **all 5 test folds** (p < 0.01 in every case)
- All per-fold 95% CIs exclude zero
- Pooled Sharpe difference of +0.167 with tight CI [+0.121, +0.213]
- Smallest improvement is k03 (+0.126, COVID-19 onset), still significant at p = 0.009
- Largest improvement is k04 (+0.244, post-COVID recovery and 2022 bear market)

### Known Limitations

- Standard i.i.d. bootstrap does not account for return autocorrelation (block bootstrap would be more conservative)
- No multiple-testing correction across 5 folds (pooled test partially addresses this)
- Does not account for data-snooping bias from hyperparameter selection (Hansen's SPA test)

### Output Artifacts

- `results/2026-02-28/bootstrap_sharpe_significance/bootstrap_results.txt` — Human-readable results table
- `results/2026-02-28/bootstrap_sharpe_significance/bootstrap_results.json` — Machine-readable results per fold
- `src/bootstrap_sharpe.py` — Self-contained script


## Legacy Script Flow

Legacy ETF-era scripts and notes are intentionally omitted from this public snapshot. The public repo documents only the active equity-factor workflow.

