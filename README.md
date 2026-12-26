# PeakGuard-TS

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyPOTS 2.1](https://img.shields.io/badge/PyPOTS-2.1-green.svg)](https://github.com/WenjieDu/PyPOTS)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code, verified missingness masks, audited benchmark results, and interactive diagnostic suite (**PeakGuard-TS V2.0**) for:

> **Beyond Average Error: Evaluating Peak Preservation, Alert Reliability, and Site-Level Disparities in Multi-Site Time-Series Imputation**

![Framework Overview](figures/fig0_framework_overview.png)

---

## Overview

Standard time-series imputation benchmarks primarily evaluate random point missingness (MCAR) with global average reconstruction error (MAE/MSE). In real multi-site environmental and smart-grid sensor networks, outages occur as **contiguous cross-site blocks** and downstream decisions hinge on **fixed-threshold extreme event alerting**.

**PeakGuard-TS** provides a leakage-free **three-layer reliability benchmark** built on the `PyPOTS 2.1` ecosystem:
- **Layer 1 (Global Reconstruction)**: Overall MAE / RMSE.
- **Layer 2 (Extreme Peak & Offline Alerting)**: Peak-weighted pooled Peak Bias, Micro-F1, Precision/Recall/FPR, and offline linear alerting cost ($\text{Cost} = C_{\text{FN}}\cdot\text{FN} + C_{\text{FP}}\cdot\text{FP}$).
- **Layer 3 (Site-Level Reliability Disparity)**: Active-site Macro-F1 (excluding zero-peak sites rather than coding as 0), Worst-20% F1, Station Win Rate, and Leave-One-Station-Out (LOSO) sensitivity.

---

## Key Empirical Findings (v4 Strict Protocol, 3 Seeds)

Under synchronous cross-site contiguous outages (**R3**, $L \in \{12, 24\}$ h, ~20% missingness; **5–7 of 12 stations** on `BeijingAir`, **8–12 of 20 clients** on `Electricity`) at training-only **P95** thresholds:

1. **Universal Peak Flattening & Weak MAE Coupling**:
   - On `BeijingAir`, Vanilla `SAITS` achieves the best baseline MAE (`18.40`) yet exhibits `-64.68 µg/m³` peak-weighted Peak Bias (`Micro-F1 = 0.7508`, `Macro-F1 = 0.7003`). Spatio-temporal/graph baselines suffer heavier flattening (`ImputeFormer`: `0.3704` / `-157.13`; `StemGNN`: `0.4613` / `-131.64`).
   - MAE–Micro-F1 Spearman rank correlation is strong on `BeijingAir` ($\rho = -0.900, p < 0.001$) but weak and non-significant on heterogeneous `Electricity` ($\rho = -0.343, p = 0.366$).
2. **Layer-3 Site-Level Disparity (`MT_187` LOSO Reversal & P90 Robustness, Unified Per-Seed Aggregation)**:
   - On `Electricity` P95 (19 active clients; `MT_159` has zero true P95 peaks and is excluded in every seed), validation-only HPO lifts `SAITS_Tuned + CS-PeakPlug` to the highest **Micro-F1 (`0.3212`)**, yet its **Active-Site Macro-F1 is only `0.0890`** vs `KNN 0.1413` (`−5.23pp`, 11/19 active clients at F1=0, win/tie/loss `2/6/11`, well below `Linear 0.1725` and `LOCF 0.1596`). Removing a single client (`MT_187`: `0.5160 vs 0.2254`) flips its Micro-F1 delta vs `KNN` from `+2.36pp` to **`−5.99pp`**.
   - **P90 Threshold Robustness**: At P90, `SAITS_Tuned + CS-PeakPlug` significantly beats `KNN` on Micro-F1 (`+4.22pp`, $p=0.001$, 3/3 seeds), yet STILL lags on Macro-F1 (`0.2036 vs 0.2508`, `−4.72pp`, WTL `7/1/11`)—proving site-level disparity is not a P95 sparsity artifact.
3. **Auxiliary Diagnostic Probe (`CS-PeakPlug`) & Validation Model Selection**:
   - `BeijingAir`: `SAITS_+C1` alone captures `+5.18pp` (`0.7508 → 0.8026`); `SAITS_+C1+C2` reaches **`Micro-F1 = 0.8041`** (`+5.32pp`, Macro `0.7779`, Worst-20% `0.6281`, robust win `11/12`, $r^* = 0.739$); `Full (+C1+C2+C3)` trades F1 (`0.7900`, `+3.92pp`) for lower PeakBias (`−22.66`, $r^* = 1.091$).
   - `Electricity`: Pure `+C1` (`0.0926`), pure `+C2` (`0.0987`), and pure `+C3` (`0.0861`) fail individually vs Vanilla (`0.1017`), whereas **`+C1+C2` jumps to `0.2123` (`+11.07pp`)**—revealing data-regime-dependent `C1 × C2` synergy.
   - **Validation Model-Selection Criteria (`results/v5_selection/`)**: Selecting models by standard `Val_MCAR_MAE` picks `Linear` on `BeijingAir` (`Test P95 Micro-F1 = 0.7033`), whereas switching to R3-aware validation (`Val_R3_MicroF1 / MacroF1`) lifts blind test Micro-F1 by **+10.0pp** (`0.8032`) and Macro-F1 by **+9.3pp** (`0.7767`). On `Electricity P95`, `Val_R3_MacroF1` beats `Val_R3_MicroF1` by **+5.33pp** on blind test Macro-F1 (`0.1596 vs 0.1063`).
4. **Robustness & Variance Decomposition (`v0.3.0`, `results/v6_p1/`)**:
   - **Decoupled 5 Train Seeds × 10 Test Masks (`P1-A`)**: For P95 `SAITS` variants, variance is mask-dominated on `BeijingAir` (`85%–97%` test-mask share, `1%–10%` training-seed share; `SAITS_+C1+C2` `0.7809 ± 0.0293` vs Vanilla `0.7341`) and training-seed-dominated on `Electricity` (`78%–97%` training-seed share for `SAITS` variants, while deterministic `KNN` achieves `0.2925 ± 0.0187`).
   - **BeijingAir Empirical Natural-Outage Bootstrap (`P1-B`)**: Sampling empirical marginal run lengths ($L \ge 4$h, median `13h`, P90 `42h`, up to `72h`) and multi-site drop counts ($k \ge 2$, including `k=12` blackouts) strictly from `train_raw`, `SAITS_+C1` (`0.6653` Micro / `0.6151` Macro) slightly edges `SAITS_+C1+C2` (`0.6642 / 0.6136`), both outperforming Vanilla (`0.6330 / 0.5676`).
   - **Expanded Electricity Clients (`P1-C`, 3 Disjoint 20-Client Cohorts + 60-Client Grid)**: Across 60 active clients (`Expanded_60`, strict 24–36 drops), `KNN` leads on both Micro-F1 and Macro-F1 at P95 (`0.3083 / 0.1888` vs `SAITS_Tuned + CS-PeakPlug` `0.2244 / 0.1125`, `−8.39pp`, WTL `9/9/40`) and P90 (`0.4929 / 0.3491` vs `0.4600 / 0.3001`), confirming that the initial 20-client pooled lead was driven by `MT_187` cohort sampling.

---

## Repository Structure

```text
PeakGuard-TS/
├── README.md                 # Project overview & quick start
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
├── .gitignore                # Ignore rules
├── data/
│   ├── README.md             # Public dataset download & preprocessing guide
│   ├── preprocessing/        # Chronological split & strict mask generation scripts
│   └── masks/                # Verified R3 missingness masks (Beijing 5-7, Electricity 8-12)
├── src/
│   ├── cs_peak_plug.py       # Frozen CS-PeakPlug module (SHA-256 verified)
│   ├── metrics.py            # Unified Layer 1-3 metrics & offline cost analysis
│   └── project_config.py     # Portable path resolver
├── experiments/
│   ├── baselines/            # 9-model baselines, spatio-temporal models & fairness HPO
│   ├── ablation/             # Smoke verification & 7-group ablation suites
│   └── evaluation/           # Protocol audit, Layer-3 stats & figure generation scripts
├── results/
│   ├── beijing/              # BeijingAir strict 5-7 raw & case-study results
│   ├── electricity/          # Electricity baselines, pure C2/C3 & HPO/KNN grids
│   └── v4_audited/           # Audited Layer 1-3 summary tables & metadata
├── dashboard/
│   ├── app.py                # PeakGuard-TS V2.0 interactive Streamlit app
│   └── demo.csv              # Built-in 480h x 8-site demo dataset
├── figures/                  # Publication-ready benchmark & analysis figures
├── docs/                     # Frozen evaluation protocol, dashboard guide & BibTeX
└── tests/
    └── verify_core_results.py # Automated protocol & integrity regression tests
```

---

## Quick Start

### 1. Installation
```bash
git clone https://github.com/shmily-Doctor/PeakGuard-TS.git
cd PeakGuard-TS
python -m venv .venv
# Activate .venv, install PyTorch matching your CUDA/CPU environment, then:
pip install -r requirements.txt
```

### 2. Verify Integrity & Mask Protocol Assertions
```bash
python -X utf8 tests/verify_core_results.py
```

### 3. Launch Interactive Diagnostic Suite (`PeakGuard-TS V2.0`)
Upload any wide-format multi-site CSV (or use the built-in 1-click demo) to detect synchronous outages, run fast online imputers (`Linear`, `LOCF`, `Mean`, `Cross-Site KNN`), inspect Layer-3 disparities, and export Markdown diagnostic reports:
```bash
streamlit run dashboard/app.py
```

---

## Reproducibility Fingerprint
- Frozen `src/cs_peak_plug.py` SHA-256: `6c4afadf5030055f20e5660fe99fe7b82f44ffc4938d91ab81b79a72df769f72`
- Evaluation protocol specification: [`docs/PROTOCOL.md`](docs/PROTOCOL.md)
- Verified bibliography (23 entries): [`docs/references.bib`](docs/references.bib)
