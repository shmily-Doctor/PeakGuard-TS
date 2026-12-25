# Datasets & Missingness Masks

Both datasets used in **PeakGuard-TS** are public UCI benchmarks. Raw datasets are not redistributed in this repository; please download them directly from UCI and run the chronological preprocessing scripts in `data/preprocessing/`.

## 1. Beijing Multi-Site Air Quality (12 Stations × 11 Features, 35,064 Hours)
- **Source**: UCI Machine Learning Repository — *Beijing Multi-Site Air-Quality Data* (Zhang et al., 2017; `2013-03-01` to `2017-02-28`).
- **Split**: Strict chronological `70% / 10% / 20%` (no shuffling). Normalization and alerting thresholds (`tau_main = 75.0`, `P90 = 184.0`, `P95 = 239.0 µg/m³`) are fitted strictly on the training segment.
- **Verified Strict 5–7 Masks**: Pre-generated and audited R3 test masks (`k ∈ {5, 6, 7}` of 12 stations simultaneously dropped) are included in `data/masks/beijing_strict_5_7/` (`9` `.npz` files + manifest).

## 2. UCI Electricity Load Diagrams (20 Active Clients, 35,064 Hours)
- **Source**: UCI Machine Learning Repository — *ElectricityLoadDiagrams20112014* (`LD2011_2014.txt`, 15-min intervals resampled to 1h via `resample('1h', closed='right', label='left').mean()`).
- **Locked 20 Clients**: `MT_124` through `MT_190` (exact client list and per-client training-only P90/P95 thresholds are recorded in `results/electricity/electricity_split_meta.json`).
- **Verified 8–12 Masks**: Pre-generated and audited R3 test masks (`k ∈ [8, 12]` of 20 clients) are included in `data/masks/electricity_8_12/`.
