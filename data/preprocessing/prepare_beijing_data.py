"""
Leakage-free chronological preparation of Beijing Multi-Site Air Quality (UCI 501).
Follows 01_文献与查新/20261222_评测口径与止损标准.md strictly:
- 12 stations x 11 numeric features (6 pollutants + 5 meteorological vars) = 132 channels
- Strict chronological 70% / 10% / 20% split (NO shuffling, NO boundary overlap)
- Scaler mean/std and P90/P95 thresholds computed ONLY on training split
"""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "02_数据与预处理"
OUT_DIR = DATA_DIR / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["USERPROFILE"] = str(DATA_DIR)
os.environ["HOME"] = str(DATA_DIR)

import tsdb  # noqa: E402

FEATURE_COLS = [
    "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "WSPM",
]
TAU_MAIN = 75.0  # GB 3095-2012 24h secondary standard applied hourly (pre-fixed)


def main():
    raw = tsdb.load("beijing_multisite_air_quality")
    df = raw["X"].copy()
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])

    stations = sorted(df["station"].unique().tolist())
    assert len(stations) == 12, f"Expected 12 stations, got {len(stations)}"

    # Build aligned (T, 12, 11) tensor strictly sorted by timestamp
    all_ts = np.sort(df["datetime"].unique())
    T = len(all_ts)
    S = len(stations)
    F = len(FEATURE_COLS)
    tensor = np.full((T, S, F), np.nan, dtype=np.float32)

    for s_idx, st in enumerate(stations):
        sub = df[df["station"] == st].sort_values("datetime").set_index("datetime")
        sub = sub.reindex(all_ts)
        tensor[:, s_idx, :] = sub[FEATURE_COLS].to_numpy(dtype=np.float32)

    # Strict chronological 70% / 10% / 20% split (NO shuffling)
    t_train_end = int(T * 0.70)
    t_val_end = int(T * 0.80)

    train_raw = tensor[:t_train_end]
    val_raw = tensor[t_train_end:t_val_end]
    test_raw = tensor[t_val_end:]

    # Fit normalization stats ONLY on training split
    train_mean = np.nanmean(train_raw, axis=0)  # (S, F)
    train_std = np.nanstd(train_raw, axis=0)    # (S, F)
    train_std = np.where(train_std < 1e-6, 1.0, train_std)

    # Pre-fixed thresholds computed ONLY on training PM2.5 (feature index 0)
    train_pm25 = train_raw[:, :, 0]
    train_pm25_obs = train_pm25[~np.isnan(train_pm25)]
    tau_p90 = float(np.percentile(train_pm25_obs, 90))
    tau_p95 = float(np.percentile(train_pm25_obs, 95))

    # Save arrays
    np.savez_compressed(
        OUT_DIR / "beijing_air_split.npz",
        train_raw=train_raw,
        val_raw=val_raw,
        test_raw=test_raw,
        train_mean=train_mean.astype(np.float32),
        train_std=train_std.astype(np.float32),
        timestamps=all_ts.astype("datetime64[h]").astype(str),
        stations=np.array(stations),
        features=np.array(FEATURE_COLS),
        t_train_end=np.array(t_train_end),
        t_val_end=np.array(t_val_end),
    )

    test_pm25 = test_raw[:, :, 0]
    test_pm25_obs = test_pm25[~np.isnan(test_pm25)]

    meta = {
        "dataset": "BeijingAir",
        "total_hours": int(T),
        "n_stations": int(S),
        "n_features_per_station": int(F),
        "stations": stations,
        "features": FEATURE_COLS,
        "split_indices": {
            "train": [0, int(t_train_end)],
            "val": [int(t_train_end), int(t_val_end)],
            "test": [int(t_val_end), int(T)],
        },
        "split_time_ranges": {
            "train": [str(all_ts[0]), str(all_ts[t_train_end - 1])],
            "val": [str(all_ts[t_train_end]), str(all_ts[t_val_end - 1])],
            "test": [str(all_ts[t_val_end]), str(all_ts[-1])],
        },
        "natural_missing_rate_pm25": {
            "train": round(float(np.isnan(train_raw[:, :, 0]).mean()), 5),
            "val": round(float(np.isnan(val_raw[:, :, 0]).mean()), 5),
            "test": round(float(np.isnan(test_raw[:, :, 0]).mean()), 5),
        },
        "thresholds_prefixed_from_train_only": {
            "tau_main": TAU_MAIN,
            "tau_p90": round(tau_p90, 4),
            "tau_p95": round(tau_p95, 4),
        },
        "test_exceedance_rate_diagnostic_only": {
            "ge_75": round(float((test_pm25_obs >= TAU_MAIN).mean()), 4),
            "ge_p90": round(float((test_pm25_obs >= tau_p90).mean()), 4),
            "ge_p95": round(float((test_pm25_obs >= tau_p95).mean()), 4),
        },
    }

    with open(OUT_DIR / "beijing_split_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
