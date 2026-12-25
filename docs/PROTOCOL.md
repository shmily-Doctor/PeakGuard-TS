# PeakGuard-TS Evaluation Protocol (Layers 1–3)

1. **Leakage-Free Chronological Split**: Strict `70% / 10% / 20%` train / validation / test split with zero shuffling. All scaling parameters (`mean`, `std`) and extreme alerting thresholds (`P90`, `P95`) are estimated strictly on the training segment.
2. **Offline Retrospective Scope**: All evaluated models operate on 48-hour windows or bidirectional interpolation; results measure **offline retrospective alert reconstruction**, not causal real-time alerting.
3. **Missingness Regimes**:
   - `R1`: Random point missingness (10% and 30%).
   - `R2`: Single-station contiguous blocks ($L \in \{6, 12, 24\}$ h).
   - `R3` (Primary): Synchronous cross-site contiguous blocks ($L \in \{6, 12, 24\}$ h, ~20% missingness; strictly `ceil(0.4S)..floor(0.6S)` = **5–7 stations** on BeijingAir and **8–12 clients** on Electricity).
4. **Three-Layer Metrics (`src/metrics.py`)**:
   - **Layer 1**: Overall `MAE` and `RMSE`.
   - **Layer 2**: Pooled `Micro-F1`, `Precision`, `Recall`, `FPR`, **peak-weighted pooled Peak Bias** (weighted by `n_peaks = TP + FN`), and offline linear alerting cost $\text{Cost} = C_{\text{FN}}\cdot\text{FN} + C_{\text{FP}}\cdot\text{FP}$ with breakeven ratio $r^* = \Delta\text{FP}/(-\Delta\text{FN})$.
   - **Layer 3**: Active sites defined by $TP_s + FN_s > 0$ (zero-peak sites excluded rather than coded as 0); `Macro-F1` (equal-weight mean across active sites), `Worst-20% F1` ($k = \max(1, \lceil 0.2 N_{\text{active}} \rceil)$), `Station Win Rate` (`win/tie/loss`), and `Leave-One-Station-Out (LOSO)` sensitivity.
