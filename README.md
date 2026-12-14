# DF-AMEF (`modelv1.0`) — Sanitized Reproduction Package (Peer Review)

> **Peer-Review Notice**: This repository is an anonymized, data-sanitized reproduction package prepared exclusively for peer review of the accompanying manuscript. Upon acceptance and publication, the complete public repository will be officially open-sourced on GitHub and will replace the anonymous review link in the article.

Official reproduction code, external benchmark pipelines, and aggregated evaluation tables for:

> **DF-AMEF: A dual-track adaptive multi-expert framework for forecasting battery-grade lithium carbonate spot prices**

## 1. Repository Structure & Isolation Guarantee

- `modelv1.0/`: Pure battery-grade lithium carbonate core (`modelv1_0_core.py`, `modelv1_0_forecast.py`, `modelv1_0_features.py`, `modelv1_0_utils.py`). Contains **zero** references to industrial silicon (SI) or flat-quote post-processing.
  - `modelv1_0_si_validation.py`: Isolated Section 4.5 generalization validation loader that passes GFEX industrial silicon (SI, Grade 441) directly into the unmodified core (`predict_from_inputs`) with zero retuning.
  - `modelv1_0_si_adapter.py`: Standalone Section 4.6 post-diagnostic flat-quote L1 shrinkage adapter, strictly decoupled from the core model.
  - `modelv1_0_verify.py`: Automated causality (chronological truncation & future shock perturbation), SI-isolation, and checkpoint verification suite.
- `external_benchmarks/`: Training and evaluation pipelines for all 12 rolling external comparators (`TV-ECM`, `PID`, `AR-GARCH-t`, `Dist-GBDT`, `CQR-GBDT`, `NGBoost`, `DLinear`, `RevIN-MLP`, `PatchTST-t`, `VMD-GBDT`, `Evo-SVR`, `TFT`) plus the random-walk reference (`RW`).
- `scripts/`: Reproducible experiment scripts covering external benchmarks (`01`), internal ablations (`02`), SI generalization & attribution (`03`), vector figure rendering (`04`), single-thread CPU compute-fair benchmarking (`05`), and supplementary tables/figures (`06`).
- `results/`: Public aggregated evaluation tables (`lc_main/` for Lonzhong and Wind lithium carbonate; `si_validation/` for isolated SI generalization validation).

## 2. Data Licensing Notice

Raw commercial spot price series from Lonzhong Information and Wind, along with origin-level forecast checkpoint archives (`.npz`), are **excluded** from this public repository due to commercial licensing restrictions. All public aggregated evaluation CSVs, model source code, external training pipelines, and feature-isolation checks are included directly.

## 3. Environment Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional for running all 12 external benchmarks (AR-GARCH-t, NGBoost, PatchTST-t, TFT):
pip install -r external_benchmarks/requirements.txt
```

## 4. Verification & Reproducibility

With licensed local data placed in the expected data directories, run all causality, SI-isolation, and experiment checks on a single CPU thread:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python3.13 -B modelv1.0/modelv1_0_verify.py LZ
python3.13 -B modelv1.0/modelv1_0_verify.py Wind
python3.13 -B modelv1.0/modelv1_0_verify.py SI
python3.13 -B modelv1.0/modelv1_0_verify.py SI --adapter
```
