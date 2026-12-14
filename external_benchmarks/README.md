# External estimators | frozen Z4.5 comparison

These scripts fit twelve estimators. They require private market observations. No serialized estimator or saved forecast is used for fitting. The independent score comparison opens the references after fitting. This directory can be copied without the DF-AMEF model directory. Retain the parent archive.sha256 and 实验汇总/scores.csv for the comparison step.

## Run

Run from the repository root. Use the original macOS arm64 environment with Python 3.13 and the pinned versions for numerical comparisons. Reproduction on other platforms has not been tested.

```sh
python3.13 -m venv .venv-external
. .venv-external/bin/activate
python -m pip install -r external/requirements.txt
python -B external/run.py "$ARCHIVE" "$RAW" "$WORK"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B external/trace.py "$WORK"
```

Set ARCHIVE to the matching research ZIP, RAW to a private directory holding four additional files, and WORK to a new path outside the checkout. Use a different empty path and append `--smoke` to the run command for a first-block test on the first 20 Lonzhong origins. The smoke test does not score the holdout. Its full block size matters for floating-point inference in neural networks.

Required additional CSVs in RAW

- gfex_lc_top20_positions_raw.csv
- gfex_lc_warehouse_receipts_raw.csv
- sina_LC0_daily.csv
- sina_SC0_daily.csv

The project dates files contain trading dates only. prepare.py reconstructs the candidate panel from the source CSVs and checks field names, dates, numeric arrays, contract slots and training offsets against inputs.json. There are no proposal-specific feature matrices or selected column lists in the training inputs. Each raw column also has a lag and a first difference. Both lithium series include both quotation sources in the candidate universe. Availability assumptions are implemented in code/pool.py. Input parity alone cannot verify historical vendor revisions.

## Training boundaries and outputs

Twelve estimators are fit separately on each price series. Predictions are issued every session, with model updates in 20-session blocks. The first block starts on 2024-11-26 for lithium carbonate and 2024-01-02 for industrial silicon. For the eight conventional implementations, a common training prefix ends ten sessions before the first origin of the block for multi-output targets. VMD uses the spot prefix through the refit date. NGBoost uses horizon-specific mature labels. The AR model uses observed returns. Neural networks train on complete ten-step labels. PID and CQR corrections require the target to have matured strictly before the current origin.

- code/fit.py and code/neural.py implement AR, NGBoost, PatchTST-t and TFT.
- code/train8.py, code/models.py and code/pool.py fit the other eight models with their own input rules. The helper file in 代码工程 contains extracted estimator utilities, scaling, VMD and probability converters. It does not load the proposed model.
- compare.py checks dates, realizations, seed outputs, test forecasts and two primary losses. comparison.csv shows absolute gaps against archived predictions and scores, with tolerance 1e-12. To recheck an existing full run use `python external/compare.py "$ARCHIVE" "$WORK"`.
- trace.py independently reconstructs RidgeCV and SVR decisions, checks their predictions, and consolidates PID contract slots, tree column counts, NGBoost selections and fitted AR-GARCH-t parameters. choices.csv has one row per series, block and horizon. ar.csv stores scaled-return coefficients and the scale. Contract slot zero denotes the active futures quote. Slots 1 onward follow ascending delivery month. Missing selected quotes fall back to slot zero.
- Keep WORK private. It contains training data, prediction arrays and logs. No remote endpoint is used by the training scripts.

See [configuration details](../BENCHMARKS.md). These are study adaptations. The scripts reproduce the recorded design and do not certify identical tuning budgets, unobserved publication times or out-of-sample independence from all previous design decisions.

## Local verification record

[Recorded checks](verified_scores.csv) cover the three series and twelve estimators. The recovered estimators were refit from scratch on the archived input panels. Independently rebuilt panels from source CSVs matched all recorded input hashes. The complete predictions matched the earlier training archives exactly. The largest differences from the study ZIP were 3.55e-15 for prices and 1.11e-16 for probabilities. The standalone packaging was separately tested on the full first block of 20 Lonzhong origins for all twelve estimators. No public market-data download is provided.
