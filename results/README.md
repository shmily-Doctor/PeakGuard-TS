# Audited Benchmark Results

This folder stores all lightweight, publication-verified result tables (`< 1 MB` total):
- `v4_audited/`: Final Layer 1–3 audited tables (`20261225_v4_primary_table.csv`, `20261225_v4_site_station_f1.csv`, `20261225_v4_strict_vs_legacy.csv`, `20261225_v4_rank_correlations.csv`, `20261225_v4_cost_curve.csv`, `20261225_v4_layer3_stats.json`) and metadata JSONs.
- `beijing/`: Strict 5–7 station BeijingAir raw metrics, KNN $k$-sensitivity, case-study waveform, and split metadata.
- `electricity/`: Electricity baselines, pure `+C2`/`+C3` ablations, 26-config validation-only HPO grid, KNN $k$-sensitivity, and split metadata.

> **Note on large per-station-day CSVs**: Raw `*_station_day*.csv` files (25–80 MB each) are excluded via `.gitignore` to keep the repository lightweight. They can be regenerated deterministically by running the scripts in `experiments/`.
