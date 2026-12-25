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
2. **Layer-3 Site-Level Disparity (`MT_187` LOSO Reversal)**:
   - On `Electricity` (19 active clients; `MT_159` has zero true P95 peaks), validation-only HPO lifts `SAITS_Tuned + CS-PeakPlug` to the highest **Micro-F1 (`0.3212`)**, yet its **Active-Site Macro-F1 is only `0.0883`** (11/19 active clients at F1=0; win/tie/loss vs `KNN` is `2/6/11`, well below `Linear 0.1737` and `KNN 0.1398`). Removing a single client (`MT_187`) flips its Micro-F1 delta vs `KNN` from `+2.36pp` to **`-5.99pp`**.
   - Under equivalent validation-only HPO, `ImputeFormer_Tuned` (`0.0002`) and `StemGNN_Tuned` (`0.0000`) still collapse; `KNN` $k \in \{3,5,7,10\}$ shows validation MAE improving monotonically (`35.81 → 33.41`) while test P95 F1 degrades (`0.307 → 0.284`).
3. **7-Group Ablation & Non-Additive `C1 × C2` Synergy (`CS-PeakPlug`)**:
   - `BeijingAir`: `SAITS_+C1+C2` reaches **`Micro-F1 = 0.8041`** (`+5.32pp` vs Vanilla, WTL `12/0/0`), `Macro-F1 = 0.7774`, `Worst-20% = 0.6406`, `MAE = 16.05`, PeakBias `-35.52` (offline cost breakeven $r^* = 0.739$); `Full (+C1+C2+C3)` reaches `0.7900` (`+3.92pp`) and cuts PeakBias to `-22.66` ($r^* = 1.091$).
   - `Electricity`: Pure `+C1` (`0.0926`), pure `+C2` (`0.0987`), and pure `+C3` (`0.0861`) fail individually vs Vanilla (`0.1017`), whereas **`+C1+C2` jumps to `0.2123` (+11.07pp)**—demonstrating genuine non-additive synergy between block-MIT training (`C1`) and online cross-site extreme context (`C2`).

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
