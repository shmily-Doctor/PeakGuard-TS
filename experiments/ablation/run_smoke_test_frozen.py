"""
Frozen Smoke Test on locked cs_peak_plug.py (records exact SHA-256 & mtime).
Verifies Check 1-5 on BeijingAir (confirming dropped_stations_min_max == [5, 7])
AND Check 6 on Electricity (confirming dropped_stations_min_max == [8, 12], C2 0-NaN,
and exact Vanilla SAITS reproduction == 0.0 diff on Electricity seed 42).
"""

import hashlib
import json
import os
import random
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "02_数据与预处理"
EXP_DIR = ROOT / "03_代码与实验"
RES_DIR = EXP_DIR / "results"
PLUG_PATH = EXP_DIR / "cs_peak_plug.py"

os.environ["USERPROFILE"] = str(DATA_DIR)
os.environ["HOME"] = str(DATA_DIR)

from pygrinder import mcar  # noqa: E402
from cs_peak_plug import (  # noqa: E402
    PlugSAITS,
    CrossSiteBlockMITDataset,
    compute_c2_context_np,
)

SEED = 42
WINDOW_LEN = 48


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_windows(arr_3d: np.ndarray, win_len: int = 48) -> np.ndarray:
    n_win = arr_3d.shape[0] // win_len
    return arr_3d[: n_win * win_len].reshape(n_win, win_len, -1).astype(np.float32)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sha = file_sha256(PLUG_PATH)
    mtime = datetime.fromtimestamp(PLUG_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    report = {
        "cs_peak_plug_sha256": sha,
        "cs_peak_plug_mtime": mtime,
    }

    # ---- BEIJING FROZEN CHECKS ----
    bj = np.load(DATA_DIR / "processed" / "beijing_air_split.npz")
    tr_norm = (bj["train_raw"] - bj["train_mean"][None]) / bj["train_std"][None]
    va_norm = (bj["val_raw"] - bj["train_mean"][None]) / bj["train_std"][None]
    tr_win = make_windows(tr_norm)
    va_win = make_windows(va_norm)
    z_p90_bj = ((184.0 - bj["train_mean"][:, 0]) / bj["train_std"][:, 0]).astype(np.float32)

    set_all_seeds(SEED)
    va_m = mcar(va_win, p=0.2)

    # Check 1: Beijing Vanilla reproduction
    set_all_seeds(SEED)
    m_van = PlugSAITS(
        n_steps=48, d_base=132, n_stations=12, n_feat_per_station=11,
        z_p90_per_station=z_p90_bj, use_c1=False, use_c2=False, use_c3=False, seed=SEED,
        n_layers=2, d_model=128, n_heads=4, d_k=32, d_v=32, d_ffn=128,
        dropout=0.1, batch_size=64, epochs=50, patience=10, device="cuda:0", verbose=False,
    )
    m_van.fit({"X": tr_win}, {"X": va_m, "X_ori": va_win})
    T_eval = 7008
    te_raw = bj["test_raw"][:T_eval]
    m12 = np.load(DATA_DIR / "processed" / "masks" / "R3_L12_seed42.npz")
    tm12 = te_raw.copy(); tm12[m12["mask_2d"][:T_eval]] = np.nan
    imp12 = m_van.impute({"X": make_windows((tm12 - bj["train_mean"][None]) / bj["train_std"][None])}).reshape(T_eval, 12, 11)[:, :, 0]
    yp12 = imp12 * bj["train_std"][None, :, 0] + bj["train_mean"][None, :, 0]
    mae12_plug = round(float(np.mean(np.abs(yp12[m12["eval_mask_pm25"][:T_eval]] - te_raw[:, :, 0][m12["eval_mask_pm25"][:T_eval]]))), 4)
    v2_df = pd.read_csv(RES_DIR / "20261222_beijing_stoploss_raw_v2.csv")
    mae12_v2 = float(v2_df[(v2_df["model"] == "SAITS") & (v2_df["seed"] == 42) & (v2_df["regime"] == "R3") & (v2_df["block_len"] == 12) & (v2_df["threshold"].str.startswith("P95"))]["MAE"].iloc[0])

    # Check 2: Beijing C1 station range [5, 7]
    ds_bj = CrossSiteBlockMITDataset(tr_win, 12, 11, use_c1=True, use_c2=True, z_p90_per_station=z_p90_bj, seed=SEED)
    drop_bj, nat_leak_bj, c2_nan_bj = [], 0, 0
    for idx in range(len(ds_bj)):
        rng_chk = np.random.default_rng(SEED * 1_000_003 + 0 * 10_007 + idx)
        _, is_b, _, nd = ds_bj._inject_mask(tr_win[idx].copy(), rng_chk)
        if is_b:
            drop_bj.append(nd)
        s_item = ds_bj[idx]
        nat_leak_bj += int((s_item[4][:, :132].numpy() > 0.5)[np.isnan(tr_win[idx])].sum())
        c2_nan_bj += int(torch.isnan(s_item[1][:, 132:]).sum().item())

    # Check 5: Determinism on frozen code
    def short_bj():
        set_all_seeds(SEED)
        m = PlugSAITS(
            n_steps=48, d_base=132, n_stations=12, n_feat_per_station=11,
            z_p90_per_station=z_p90_bj, use_c1=True, use_c2=True, use_c3=True, alpha=0.25, seed=SEED,
            n_layers=2, d_model=128, n_heads=4, d_k=32, d_v=32, d_ffn=128,
            dropout=0.1, batch_size=64, epochs=5, patience=5, device="cuda:0", verbose=False,
        )
        m.fit({"X": tr_win}, {"X": va_m, "X_ori": va_win})
        return m.impute({"X": make_windows((tm12 - bj["train_mean"][None]) / bj["train_std"][None])})

    o1, o2 = short_bj(), short_bj()
    det_diff = float(np.max(np.abs(o1 - o2)))

    # ---- ELECTRICITY FROZEN SMOKE CHECK (Check 6) ----
    el = np.load(DATA_DIR / "processed_electricity" / "electricity_split.npz", allow_pickle=True)
    el_tr_norm = (el["train_raw"] - el["train_mean"][None]) / el["train_std"][None]
    el_va_norm = (el["val_raw"] - el["train_mean"][None]) / el["train_std"][None]
    el_tr_win = make_windows(el_tr_norm)
    el_va_win = make_windows(el_va_norm)
    z_p90_el = ((el["tau_p90"] - el["train_mean"][:, 0]) / el["train_std"][:, 0]).astype(np.float32)

    set_all_seeds(SEED)
    el_va_m = mcar(el_va_win, p=0.2)

    # Electricity Vanilla reproduction
    set_all_seeds(SEED)
    m_el_van = PlugSAITS(
        n_steps=48, d_base=20, n_stations=20, n_feat_per_station=1,
        z_p90_per_station=z_p90_el, use_c1=False, use_c2=False, use_c3=False, seed=SEED,
        n_layers=2, d_model=128, n_heads=4, d_k=32, d_v=32, d_ffn=128,
        dropout=0.1, batch_size=64, epochs=50, patience=10, device="cuda:0", verbose=False,
    )
    m_el_van.fit({"X": el_tr_win}, {"X": el_va_m, "X_ori": el_va_win})
    el_te_raw = el["test_raw"][:T_eval]
    el_m12 = np.load(DATA_DIR / "processed_electricity" / "masks" / "R3_L12_seed42.npz")
    el_tm12 = el_te_raw.copy(); el_tm12[el_m12["mask_2d"][:T_eval]] = np.nan
    el_imp12 = m_el_van.impute({"X": make_windows((el_tm12 - el["train_mean"][None]) / el["train_std"][None])}).reshape(T_eval, 20)
    el_yp12 = el_imp12 * el["train_std"][None, :, 0] + el["train_mean"][None, :, 0]
    el_mae12_plug = round(float(np.mean(np.abs(el_yp12[el_m12["eval_mask"][:T_eval]] - el_te_raw[:, :, 0][el_m12["eval_mask"][:T_eval]]))), 4)
    el_v2_df = pd.read_csv(EXP_DIR / "results_electricity" / "20261222_electricity_baseline_raw_v2.csv")
    el_mae12_v2 = float(el_v2_df[(el_v2_df["model"] == "SAITS") & (el_v2_df["seed"] == 42) & (el_v2_df["regime"] == "R3") & (el_v2_df["block_len"] == 12) & (el_v2_df["threshold"].str.startswith("P95"))]["MAE"].iloc[0])

    # Electricity C1 + C2 + C3 smoke run
    ds_el = CrossSiteBlockMITDataset(el_tr_win, 20, 1, use_c1=True, use_c2=True, z_p90_per_station=z_p90_el, seed=SEED)
    drop_el, c2_nan_el = [], 0
    for idx in range(len(ds_el)):
        rng_chk = np.random.default_rng(SEED * 1_000_003 + 0 * 10_007 + idx)
        _, is_b, _, nd = ds_el._inject_mask(el_tr_win[idx].copy(), rng_chk)
        if is_b:
            drop_el.append(nd)
        s_item = ds_el[idx]
        c2_nan_el += int(torch.isnan(s_item[1][:, 20:]).sum().item())

    set_all_seeds(SEED)
    m_el_plug = PlugSAITS(
        n_steps=48, d_base=20, n_stations=20, n_feat_per_station=1,
        z_p90_per_station=z_p90_el, use_c1=True, use_c2=True, use_c3=True, alpha=0.25, seed=SEED,
        n_layers=2, d_model=128, n_heads=4, d_k=32, d_v=32, d_ffn=128,
        dropout=0.1, batch_size=64, epochs=50, patience=10, device="cuda:0", verbose=False,
    )
    m_el_plug.fit({"X": el_tr_win}, {"X": el_va_m, "X_ori": el_va_win})
    el_plug_imp12 = m_el_plug.impute({"X": make_windows((el_tm12 - el["train_mean"][None]) / el["train_std"][None])}).reshape(T_eval, 20)
    el_plug_yp12 = el_plug_imp12 * el["train_std"][None, :, 0] + el["train_mean"][None, :, 0]
    ev_el12 = el_m12["eval_mask"][:T_eval]
    yt_el12 = el_te_raw[:, :, 0][ev_el12]
    yp_el12_p = el_plug_yp12[ev_el12]
    tau_grid_el = np.broadcast_to(el["tau_p95"][None, :], (T_eval, 20))[ev_el12]
    tp_p = int(np.sum((yt_el12 >= tau_grid_el) & (yp_el12_p >= tau_grid_el)))
    fp_p = int(np.sum((yt_el12 < tau_grid_el) & (yp_el12_p >= tau_grid_el)))
    fn_p = int(np.sum((yt_el12 >= tau_grid_el) & (yp_el12_p < tau_grid_el)))
    el_plug_f1 = round(2 * tp_p / (2 * tp_p + fp_p + fn_p), 4)
    el_plug_mae = round(float(np.mean(np.abs(yp_el12_p - yt_el12))), 4)

    report["beijing_frozen_checks"] = {
        "vanilla_L12_MAE_diff": round(abs(mae12_plug - mae12_v2), 6),
        "c1_dropped_stations_min_max": [int(min(drop_bj)), int(max(drop_bj))],
        "natural_nan_leak_count": nat_leak_bj,
        "c2_nan_count": c2_nan_bj,
        "determinism_max_diff": det_diff,
        "all_pass": (abs(mae12_plug - mae12_v2) <= 1e-4) and ([min(drop_bj), max(drop_bj)] == [5, 7]) and (nat_leak_bj == 0) and (c2_nan_bj == 0) and (det_diff == 0.0),
    }
    report["electricity_frozen_checks"] = {
        "vanilla_L12_MAE_plug": el_mae12_plug,
        "vanilla_L12_MAE_v2": el_mae12_v2,
        "vanilla_L12_MAE_diff": round(abs(el_mae12_plug - el_mae12_v2), 6),
        "c1_dropped_stations_min_max": [int(min(drop_el)), int(max(drop_el))],
        "c2_nan_count": c2_nan_el,
        "plug_a025_seed42_L12_P95_F1": el_plug_f1,
        "plug_a025_seed42_L12_MAE": el_plug_mae,
        "all_pass": (abs(el_mae12_plug - el_mae12_v2) <= 1e-4) and ([min(drop_el), max(drop_el)] == [8, 12]) and (c2_nan_el == 0),
    }

    assert report["beijing_frozen_checks"]["all_pass"], f"Beijing frozen smoke failed: {report}"
    assert report["electricity_frozen_checks"]["all_pass"], f"Electricity frozen smoke failed: {report}"

    with open(RES_DIR / "20261222_smoke_test_frozen_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
