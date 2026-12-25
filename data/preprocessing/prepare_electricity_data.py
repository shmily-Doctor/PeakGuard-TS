"""
Leakage-free preparation & R1/R2/R3 mask generation for Electricity (UCI LD2011_2014).
Follows 01_文献与查新/20261222_方法线B重新预注册方案_v2_1.md strictly:
- resample('1h', closed='right', label='left').mean() -> exact 35,064 hours (assert 4/4 samples per bucket!)
- Locked 20 active clients selected deterministically from training split (first 70%) ONLY
- Strict chronological 70% / 10% / 20% split (0:24544 / 24544:28051 / 28051:35064)
- Per-station train-only mean/std and per-station train-only P90 / P95 thresholds
- Fixed R1 (10%, 30%), R2 (L=6,12,24, ~20%), R3 (L=6,12,24, 8..12 of 20 stations sync drop, ~20%) masks x 3 seeds
"""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "02_数据与预处理"
OUT_DIR = DATA_DIR / "processed_electricity"
MASK_DIR = OUT_DIR / "masks"
MASK_DIR.mkdir(parents=True, exist_ok=True)

os.environ["USERPROFILE"] = str(DATA_DIR)
os.environ["HOME"] = str(DATA_DIR)

import tsdb  # noqa: E402

LOCKED_20_CLIENTS = [
    "MT_124", "MT_156", "MT_158", "MT_159", "MT_163",
    "MT_166", "MT_168", "MT_169", "MT_171", "MT_172",
    "MT_174", "MT_175", "MT_176", "MT_180", "MT_182",
    "MT_183", "MT_187", "MT_188", "MT_189", "MT_190",
]
SEEDS = [42, 123, 2024]
BLOCK_LENS = [6, 12, 24]
R1_RATES = [0.10, 0.30]
TARGET_BLOCK_RATE = 0.20


def gen_r1_point_mask(T: int, S: int, rate: float, rng: np.random.Generator):
    return rng.random((T, S)) < rate, []


def gen_r2_single_station_blocks(T: int, S: int, L: int, target_rate: float, rng: np.random.Generator):
    mask_2d = np.zeros((T, S), dtype=bool)
    blocks = []
    stride = L + 1
    n_slots = T // stride
    n_select = min(int(round((target_rate * T) / L)), n_slots)
    for s in range(S):
        chosen = np.sort(rng.choice(n_slots, size=n_select, replace=False))
        for idx in chosen:
            start = int(idx * stride)
            end = min(start + L, T)
            mask_2d[start:end, s] = True
            blocks.append({"station": int(s), "start": start, "end": end})
    return mask_2d, blocks


def gen_r3_cross_station_blocks(T: int, S: int, L: int, target_rate: float, rng: np.random.Generator):
    mask_2d = np.zeros((T, S), dtype=bool)
    blocks = []
    stride = L + 1
    n_slots = T // stride
    n_windows = min(int(round((target_rate * T * S) / (L * (S * 0.5)))), n_slots)
    chosen_windows = np.sort(rng.choice(n_slots, size=n_windows, replace=False))
    min_k = int(np.floor(S * 0.4))  # 8 of 20
    max_k = int(np.ceil(S * 0.6))   # 12 of 20
    for w_idx, slot in enumerate(chosen_windows):
        start = int(slot * stride)
        end = min(start + L, T)
        k = int(rng.integers(min_k, max_k + 1))
        stations = np.sort(rng.choice(S, size=k, replace=False))
        for s in stations:
            mask_2d[start:end, s] = True
            blocks.append({"window_id": int(w_idx), "station": int(s), "start": start, "end": end})
    return mask_2d, blocks


def main():
    raw = tsdb.load("electricity_load_diagrams")["X"]
    # Verify exact 4 quarter-hour samples per hourly bucket
    counts = raw[LOCKED_20_CLIENTS[0]].resample("1h", closed="right", label="left").count()
    assert len(counts) == 35064 and int(counts.min()) == 4 and int(counts.max()) == 4, (
        f"Expected 35064 exact 4-sample hourly buckets, got len={len(counts)}, min={counts.min()}, max={counts.max()}"
    )

    df_h = raw.resample("1h", closed="right", label="left").mean()
    T_total = len(df_h)
    t_train_end = int(T_total * 0.70)
    t_val_end = int(T_total * 0.80)

    # Re-verify deterministic selection rule on train split matches LOCKED_20_CLIENTS 100%
    tr_all = df_h.iloc[:t_train_end]
    vf = ((tr_all.notna()) & (tr_all > 0)).mean(axis=0)
    st = tr_all.std(axis=0)
    cand = pd.DataFrame({"col": df_h.columns, "nz": vf.values, "std": st.values})
    cand = cand[cand["std"] > 1e-3].sort_values(by=["nz", "col"], ascending=[False, True])
    selected = cand.head(20)["col"].tolist()
    assert selected == LOCKED_20_CLIENTS, f"Selection mismatch: {selected} != {LOCKED_20_CLIENTS}"

    sub = df_h[LOCKED_20_CLIENTS]
    all_ts = sub.index.to_numpy()
    # Shape (T, S=20, F=1) to stay 100% compatible with (T, S, F) tensor pipeline
    tensor = sub.to_numpy(dtype=np.float32)[:, :, None]

    train_raw = tensor[:t_train_end]
    val_raw = tensor[t_train_end:t_val_end]
    test_raw = tensor[t_val_end:]

    train_mean = np.nanmean(train_raw, axis=0).astype(np.float32)  # (20, 1)
    train_std = np.nanstd(train_raw, axis=0).astype(np.float32)    # (20, 1)
    train_std = np.where(train_std < 1e-6, 1.0, train_std)

    # Per-station thresholds fitted ONLY on training split
    tau_p90 = np.zeros(20, dtype=np.float32)
    tau_p95 = np.zeros(20, dtype=np.float32)
    for s in range(20):
        vals = train_raw[:, s, 0]
        obs = vals[~np.isnan(vals)]
        tau_p90[s] = float(np.percentile(obs, 90))
        tau_p95[s] = float(np.percentile(obs, 95))

    np.savez_compressed(
        OUT_DIR / "electricity_split.npz",
        train_raw=train_raw,
        val_raw=val_raw,
        test_raw=test_raw,
        train_mean=train_mean,
        train_std=train_std,
        tau_p90=tau_p90,
        tau_p95=tau_p95,
        timestamps=pd.to_datetime(all_ts).strftime("%Y-%m-%dT%H:%M:%S").to_numpy(),
        stations=np.array(LOCKED_20_CLIENTS),
        features=np.array(["Load_kW"]),
        t_train_end=np.array(t_train_end),
        t_val_end=np.array(t_val_end),
    )

    # Generate fixed test masks
    T_te, S, _ = test_raw.shape
    obs_te = ~np.isnan(test_raw[:, :, 0])
    audit_rows = []
    for seed in SEEDS:
        for rate in R1_RATES:
            rng = np.random.default_rng(seed * 1000 + int(rate * 100))
            m2d, _ = gen_r1_point_mask(T_te, S, rate, rng)
            ev = m2d & obs_te
            tag = f"R1_rate{int(rate*100)}_seed{seed}"
            np.savez_compressed(MASK_DIR / f"{tag}.npz", mask_2d=m2d, eval_mask=ev)
            audit_rows.append({
                "tag": tag, "regime": "R1", "block_len": 1, "target_rate": rate, "seed": seed,
                "actual_station_hour_rate": round(float(m2d.mean()), 5),
                "eval_observed_count": int(ev.sum()), "n_blocks": 0,
            })
        for L in BLOCK_LENS:
            rng = np.random.default_rng(seed * 2000 + L)
            m2d, blocks = gen_r2_single_station_blocks(T_te, S, L, TARGET_BLOCK_RATE, rng)
            ev = m2d & obs_te
            tag = f"R2_L{L}_seed{seed}"
            np.savez_compressed(MASK_DIR / f"{tag}.npz", mask_2d=m2d, eval_mask=ev, blocks_json=np.array(json.dumps(blocks)))
            audit_rows.append({
                "tag": tag, "regime": "R2", "block_len": L, "target_rate": TARGET_BLOCK_RATE, "seed": seed,
                "actual_station_hour_rate": round(float(m2d.mean()), 5),
                "eval_observed_count": int(ev.sum()), "n_blocks": len(blocks),
            })
        for L in BLOCK_LENS:
            rng = np.random.default_rng(seed * 3000 + L)
            m2d, blocks = gen_r3_cross_station_blocks(T_te, S, L, TARGET_BLOCK_RATE, rng)
            ev = m2d & obs_te
            tag = f"R3_L{L}_seed{seed}"
            np.savez_compressed(MASK_DIR / f"{tag}.npz", mask_2d=m2d, eval_mask=ev, blocks_json=np.array(json.dumps(blocks)))
            audit_rows.append({
                "tag": tag, "regime": "R3", "block_len": L, "target_rate": TARGET_BLOCK_RATE, "seed": seed,
                "actual_station_hour_rate": round(float(m2d.mean()), 5),
                "eval_observed_count": int(ev.sum()), "n_blocks": len(blocks),
            })

    pd.DataFrame(audit_rows).to_csv(MASK_DIR / "20261222_electricity_mask_audit_log.csv", index=False, encoding="utf-8-sig")

    meta = {
        "dataset": "Electricity",
        "resample_rule": "resample('1h', closed='right', label='left').mean()",
        "bucket_sample_count_verified": {"min": int(counts.min()), "max": int(counts.max()), "total_buckets": int(len(counts))},
        "first_3_raw_timestamps": [str(x) for x in raw.index[:3]],
        "last_2_raw_timestamps": [str(x) for x in raw.index[-2:]],
        "total_hours": int(T_total),
        "n_stations": 20,
        "n_features_per_station": 1,
        "locked_20_clients": LOCKED_20_CLIENTS,
        "split_indices": {"train": [0, t_train_end], "val": [t_train_end, t_val_end], "test": [t_val_end, T_total]},
        "split_time_ranges": {
            "train": [str(df_h.index[0]), str(df_h.index[t_train_end - 1])],
            "val": [str(df_h.index[t_train_end]), str(df_h.index[t_val_end - 1])],
            "test": [str(df_h.index[t_val_end]), str(df_h.index[-1])],
        },
        "natural_missing_rate": {
            "train": round(float(np.isnan(train_raw).mean()), 6),
            "val": round(float(np.isnan(val_raw).mean()), 6),
            "test": round(float(np.isnan(test_raw).mean()), 6),
        },
        "per_station_train_thresholds": {
            LOCKED_20_CLIENTS[s]: {
                "train_mean": round(float(train_mean[s, 0]), 4),
                "train_std": round(float(train_std[s, 0]), 4),
                "P90": round(float(tau_p90[s]), 4),
                "P95": round(float(tau_p95[s]), 4),
            }
            for s in range(20)
        },
    }
    with open(OUT_DIR / "electricity_split_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in meta.items() if k != "per_station_train_thresholds"}, ensure_ascii=False, indent=2))
    print("First 3 stations thresholds:", {k: meta["per_station_train_thresholds"][k] for k in LOCKED_20_CLIENTS[:3]})


if __name__ == "__main__":
    main()
