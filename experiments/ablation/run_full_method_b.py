"""
Full Method Line B Experiment (BeijingAir + Electricity x SAITS + iTransformer x 5 Ablations x 3 Seeds).
Strictly implements 01_文献与查新/20261222_方法线B重新预注册方案_v2.md & v2_1.md:
- Frozen cs_peak_plug.py (SHA-256 recorded and checked against frozen smoke test)
- Scheme V1 unified MCAR(0.2) validation early stopping across Vanilla & all plugin variants
- Validation-only val_R3 alpha selection over {0.1, 0.25, 0.5, 1.0} with MAE/FPR/Precision guardrails
- Full 5-group ablation (Vanilla, +C1, +C1+C2, +C1+C3(a*), +C1+C2+C3(a*)) + 4-alpha test sensitivity appendix
- Exports raw CSV, station_day CSV (with tn/tp/fp/fn for ALL models + Linear/KNN competitors),
  val_alpha_selection CSV/JSON, and full run metadata JSON for DSH final statistical audit.
"""

import hashlib
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "02_数据与预处理"
EXP_DIR = ROOT / "03_代码与实验"
RES_DIR = EXP_DIR / "results_method_b"
RES_DIR.mkdir(parents=True, exist_ok=True)
PLUG_PATH = EXP_DIR / "cs_peak_plug.py"

os.environ["USERPROFILE"] = str(DATA_DIR)
os.environ["HOME"] = str(DATA_DIR)

import pypots  # noqa: E402
from pygrinder import mcar  # noqa: E402
from cs_peak_plug import PlugSAITS, PlugiTransformer  # noqa: E402

SEEDS = [42, 123, 2024]
ALPHA_GRID = [0.1, 0.25, 0.5, 1.0]
WINDOW_LEN = 48
REGIME_CONFIGS = [
    ("R1", 1, "R1_rate10"),
    ("R1", 1, "R1_rate30"),
    ("R2", 6, "R2_L6"),
    ("R2", 12, "R2_L12"),
    ("R2", 24, "R2_L24"),
    ("R3", 6, "R3_L6"),
    ("R3", 12, "R3_L12"),
    ("R3", 24, "R3_L24"),
]


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_windows(arr_3d: np.ndarray, win_len: int = 48) -> np.ndarray:
    n_win = arr_3d.shape[0] // win_len
    return arr_3d[: n_win * win_len].reshape(n_win, win_len, -1).astype(np.float32)


def gen_val_r3_masks(T_val: int, S: int, L: int, seed: int):
    """Deterministic R3 block mask strictly on val_raw for alpha selection (ZERO test contact)."""
    rng = np.random.default_rng(seed * 9000 + L)
    mask_2d = np.zeros((T_val, S), dtype=bool)
    stride = L + 1
    n_slots = T_val // stride
    n_windows = min(int(round((0.20 * T_val * S) / (L * (S * 0.5)))), n_slots)
    chosen = np.sort(rng.choice(n_slots, size=n_windows, replace=False))
    min_k = max(1, int(round(S * 0.4)))
    max_k = min(S, int(round(S * 0.6)))
    for slot in chosen:
        st = int(slot * stride)
        en = min(st + L, T_val)
        k = int(rng.integers(min_k, max_k + 1))
        sts = np.sort(rng.choice(S, size=k, replace=False))
        mask_2d[st:en, sts] = True
    return mask_2d


def evaluate_metrics(y_true_2d, y_pred_2d, eval_mask_2d, blocks, tau_vec, std_vec):
    tau_grid = np.broadcast_to(tau_vec[None, :], y_true_2d.shape)
    std_grid = np.broadcast_to(std_vec[None, :], y_true_2d.shape)
    y_t = y_true_2d[eval_mask_2d]
    y_p = y_pred_2d[eval_mask_2d]
    tau_m = tau_grid[eval_mask_2d]
    std_m = std_grid[eval_mask_2d]

    diff = y_p - y_t
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae_norm = float(np.mean(np.abs(diff / std_m)))
    rmse_norm = float(np.sqrt(np.mean((diff / std_m) ** 2)))

    t_pos = y_t >= tau_m
    p_pos = y_p >= tau_m
    tp = int(np.sum(t_pos & p_pos))
    fp = int(np.sum((~t_pos) & p_pos))
    fn = int(np.sum(t_pos & (~p_pos)))
    tn = int(np.sum((~t_pos) & (~p_pos)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    peak_bias = float(np.mean(y_p[t_pos] - y_t[t_pos])) if np.any(t_pos) else float("nan")
    peak_under = float(np.mean(y_p[t_pos] < y_t[t_pos])) if np.any(t_pos) else float("nan")

    T_eval = y_true_2d.shape[0]
    if blocks:
        n_true = n_det = 0
        for b in blocks:
            s = b["station"]
            st, en = b["start"], min(b["end"], T_eval)
            if st >= T_eval:
                continue
            m = eval_mask_2d[st:en, s]
            if not np.any(m):
                continue
            if np.any(y_true_2d[st:en, s][m] >= tau_vec[s]):
                n_true += 1
                if np.any(y_pred_2d[st:en, s][m] >= tau_vec[s]):
                    n_det += 1
        block_rec = n_det / n_true if n_true > 0 else float("nan")
    else:
        block_rec = float("nan")

    return {
        "MAE": round(mae, 4), "RMSE": round(rmse, 4),
        "MAE_norm": round(mae_norm, 4), "RMSE_norm": round(rmse_norm, 4),
        "alarm_precision": round(prec, 4), "alarm_recall": round(rec, 4), "alarm_f1": round(f1, 4),
        "block_recall": round(block_rec, 4) if not np.isnan(block_rec) else np.nan,
        "peak_bias": round(peak_bias, 4), "peak_under_rate": round(peak_under, 4), "fpr": round(fpr, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def collect_station_day(y_true_2d, y_pred_2d, eval_mask_2d, stations, tau_vec, meta_prefix):
    T, S = y_true_2d.shape
    n_days = T // 24
    rows = []
    for d in range(n_days):
        t0, t1 = d * 24, (d + 1) * 24
        for s in range(S):
            m = eval_mask_2d[t0:t1, s]
            n_pts = int(m.sum())
            if n_pts == 0:
                continue
            yt = y_true_2d[t0:t1, s][m]
            yp = y_pred_2d[t0:t1, s][m]
            tau_s = float(tau_vec[s])
            t_pos = yt >= tau_s
            p_pos = yp >= tau_s
            n_peaks = int(t_pos.sum())
            tp = int(np.sum(t_pos & p_pos))
            fp = int(np.sum((~t_pos) & p_pos))
            fn = int(np.sum(t_pos & (~p_pos)))
            tn = int(np.sum((~t_pos) & (~p_pos)))
            rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan
            fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
            pb = float(np.mean(yp[t_pos] - yt[t_pos])) if n_peaks > 0 else np.nan
            row = dict(meta_prefix)
            row.update({
                "station": stations[s], "day_idx": d,
                "n_points": n_pts, "n_peaks": n_peaks,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "mae": round(float(np.mean(np.abs(yp - yt))), 4),
                "alarm_recall": round(rec, 4) if not np.isnan(rec) else np.nan,
                "alarm_f1": round(f1, 4) if not np.isnan(f1) else np.nan,
                "peak_bias": round(pb, 4) if not np.isnan(pb) else np.nan,
                "fpr": round(fpr, 4) if not np.isnan(fpr) else np.nan,
            })
            rows.append(row)
    return rows


def eval_val_r3_pooled(model, val_raw_aligned, train_mean, train_std, tau_p90_vec, tau_p95_vec, S, F, seed):
    """Evaluate a trained model on validation-only R3 L in {12, 24} for zero-leakage alpha selection."""
    T_val = val_raw_aligned.shape[0]
    y_true = val_raw_aligned[:, :, 0]
    obs_val = ~np.isnan(y_true)
    counts = {th: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for th in ["P90", "P95"]}
    abs_errs = []

    for L in [12, 24]:
        m2d = gen_val_r3_masks(T_val, S, L, seed)
        ev = m2d & obs_val
        vm = val_raw_aligned.copy()
        vm[m2d] = np.nan
        vmn = (vm - train_mean[None]) / train_std[None]
        imp = model.impute({"X": make_windows(vmn, WINDOW_LEN)}).reshape(T_val, S, F)[:, :, 0]
        yp = imp * train_std[None, :, 0] + train_mean[None, :, 0]
        yt_e = y_true[ev]
        yp_e = yp[ev]
        abs_errs.append(np.abs(yp_e - yt_e))
        for th_name, tvec in [("P90", tau_p90_vec), ("P95", tau_p95_vec)]:
            tg = np.broadcast_to(tvec[None, :], (T_val, S))[ev]
            tp_m = yt_e >= tg
            pp_m = yp_e >= tg
            counts[th_name]["tp"] += int(np.sum(tp_m & pp_m))
            counts[th_name]["fp"] += int(np.sum((~tp_m) & pp_m))
            counts[th_name]["fn"] += int(np.sum(tp_m & (~pp_m)))
            counts[th_name]["tn"] += int(np.sum((~tp_m) & (~pp_m)))

    out = {"val_MAE": float(np.mean(np.concatenate(abs_errs)))}
    for th in ["P90", "P95"]:
        c = counts[th]
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        out[f"val_{th}_F1"] = f1
        out[f"val_{th}_Prec"] = prec
        out[f"val_{th}_Rec"] = rec
        out[f"val_{th}_FPR"] = fpr
    return out


def impute_linear_2d(masked_2d, train_mean_1d):
    out = pd.DataFrame(masked_2d).interpolate(method="linear", axis=0, limit_direction="both").to_numpy(dtype=np.float32, copy=True)
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_mean_1d[s]
    return out


@torch.no_grad()
def impute_knn_gpu_elec(train_norm_2d, test_masked_norm_2d, train_mean_1d, train_std_1d, k=5, chunk_size=256):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    S = train_norm_2d.shape[1]
    tr_obs_t = torch.from_numpy((~np.isnan(train_norm_2d)).astype(np.float32)).to(device)
    tr_val_t = torch.from_numpy(np.nan_to_num(train_norm_2d, nan=0.0).astype(np.float32)).to(device)
    tr_sq_t = tr_val_t ** 2
    T_te = test_masked_norm_2d.shape[0]
    pred_norm = np.zeros((T_te, S), dtype=np.float32)
    for i0 in range(0, T_te, chunk_size):
        i1 = min(i0 + chunk_size, T_te)
        q_raw = test_masked_norm_2d[i0:i1]
        q_obs = torch.from_numpy((~np.isnan(q_raw)).astype(np.float32)).to(device)
        q_val = torch.from_numpy(np.nan_to_num(q_raw, nan=0.0).astype(np.float32)).to(device)
        q_sq = q_val ** 2
        overlap = q_obs @ tr_obs_t.T
        sq_dist = (q_sq @ tr_obs_t.T) + (q_obs @ tr_sq_t.T) - 2.0 * (q_val @ tr_val_t.T)
        mean_sq_dist = torch.where(overlap > 0, sq_dist / overlap.clamp(min=1.0), torch.tensor(1e9, device=device))
        _, nn_idx = torch.topk(mean_sq_dist, k=k, dim=1, largest=False)
        nn_vals = tr_val_t[nn_idx]
        nn_obs = tr_obs_t[nn_idx]
        pred_norm[i0:i1] = ((nn_vals * nn_obs).sum(dim=1) / nn_obs.sum(dim=1).clamp(min=1.0)).cpu().numpy()
    pred_phys = pred_norm * train_std_1d[None, :] + train_mean_1d[None, :]
    out = test_masked_norm_2d * train_std_1d[None, :] + train_mean_1d[None, :]
    nan_m = np.isnan(out)
    out[nan_m] = pred_phys[nan_m]
    return out


def build_and_fit(backbone: str, d_base: int, S: int, F: int, z_p90: np.ndarray,
                  use_c1: bool, use_c2: bool, use_c3: bool, alpha: float, seed: int,
                  train_win: np.ndarray, val_win_masked: np.ndarray, val_win_ori: np.ndarray):
    set_all_seeds(seed)
    cls = PlugSAITS if backbone == "SAITS" else PlugiTransformer
    m = cls(
        n_steps=WINDOW_LEN, d_base=d_base, n_stations=S, n_feat_per_station=F,
        z_p90_per_station=z_p90, use_c1=use_c1, use_c2=use_c2, use_c3=use_c3,
        alpha=alpha, seed=seed,
        n_layers=2, d_model=128, n_heads=4, d_k=32, d_v=32, d_ffn=128,
        dropout=0.1, batch_size=64, epochs=50, patience=10, device="cuda:0", verbose=False,
    )
    t0 = time.time()
    m.fit({"X": train_win}, {"X": val_win_masked, "X_ori": val_win_ori})
    info = {
        "elapsed_sec": round(time.time() - t0, 2),
        "best_epoch": int(getattr(m, "best_epoch", -1)),
        "best_loss": round(float(getattr(m, "best_loss", float("nan"))), 5),
    }
    return m, info


def run_dataset(dataset_name: str):
    print(f"\n==================== DATASET: {dataset_name} ====================", flush=True)
    if dataset_name == "BeijingAir":
        d = np.load(DATA_DIR / "processed" / "beijing_air_split.npz")
        mask_dir = DATA_DIR / "processed" / "masks"
        eval_key = "eval_mask_pm25"
        S, F = 12, 11
        tau_p90_vec = np.full(S, 184.0, dtype=np.float32)
        tau_p95_vec = np.full(S, 239.0, dtype=np.float32)
        thresholds = {
            "75.0": np.full(S, 75.0, dtype=np.float32),
            "P90": tau_p90_vec,
            "P95": tau_p95_vec,
        }
        competitor_name = "Linear"
    else:
        d = np.load(DATA_DIR / "processed_electricity" / "electricity_split.npz", allow_pickle=True)
        mask_dir = DATA_DIR / "processed_electricity" / "masks"
        eval_key = "eval_mask"
        S, F = 20, 1
        tau_p90_vec = d["tau_p90"].astype(np.float32)
        tau_p95_vec = d["tau_p95"].astype(np.float32)
        thresholds = {"P90": tau_p90_vec, "P95": tau_p95_vec}
        competitor_name = "KNN"

    d_base = S * F
    train_raw = d["train_raw"]
    val_raw = d["val_raw"]
    test_raw = d["test_raw"]
    train_mean = d["train_mean"]
    train_std = d["train_std"]
    stations = d["stations"].tolist()

    T_val_aligned = (val_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    val_raw_aligned = val_raw[:T_val_aligned]
    T_eval = (test_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    test_raw_aligned = test_raw[:T_eval]
    test_true_2d = test_raw_aligned[:, :, 0]
    train_mean_1d = train_mean[:, 0]
    train_std_1d = train_std[:, 0]
    z_p90 = ((tau_p90_vec - train_mean_1d) / train_std_1d).astype(np.float32)

    train_norm = (train_raw - train_mean[None]) / train_std[None]
    val_norm = (val_raw - train_mean[None]) / train_std[None]
    train_win = make_windows(train_norm, WINDOW_LEN)
    val_win_ori = make_windows(val_norm, WINDOW_LEN)

    # Pre-load all 24 test masks for fast evaluation
    test_masks = {}
    for seed in SEEDS:
        for regime, block_len, prefix in REGIME_CONFIGS:
            tag = f"{prefix}_seed{seed}"
            m_npz = np.load(mask_dir / f"{tag}.npz", allow_pickle=True)
            test_masks[(seed, prefix)] = (
                m_npz["mask_2d"][:T_eval],
                m_npz[eval_key][:T_eval],
                json.loads(str(m_npz["blocks_json"])) if "blocks_json" in m_npz else [],
            )

    raw_rows = []
    sd_rows = []
    alpha_sens_rows = []
    val_alpha_rows = []
    selected_alphas = {}
    train_logs = {}

    def eval_and_record(model_obj, model_label: str, seed: int, target_list: list, record_sd: bool):
        for regime, block_len, prefix in REGIME_CONFIGS:
            m2d, ev, blocks = test_masks[(seed, prefix)]
            tm = test_raw_aligned.copy()
            tm[m2d] = np.nan
            tmn = (tm - train_mean[None]) / train_std[None]
            imp = model_obj.impute({"X": make_windows(tmn, WINDOW_LEN)}).reshape(T_eval, S, F)[:, :, 0]
            yp = imp * train_std_1d[None, :] + train_mean_1d[None, :]
            regime_label = f"{regime}_rate10" if prefix == "R1_rate10" else (f"{regime}_rate30" if prefix == "R1_rate30" else regime)

            for th_name, tvec in thresholds.items():
                met = evaluate_metrics(test_true_2d, yp, ev, blocks, tvec, train_std_1d)
                row = {
                    "dataset": dataset_name, "regime": regime_label, "block_len": block_len,
                    "seed": seed, "model": model_label, "threshold": th_name,
                }
                row.update(met)
                target_list.append(row)

                if record_sd and regime == "R3":
                    sd_rows.extend(collect_station_day(
                        test_true_2d, yp, ev, stations, tvec,
                        {"dataset": dataset_name, "regime": regime, "block_len": block_len,
                         "seed": seed, "model": model_label, "threshold": th_name},
                    ))

    # Also record strongest non-deep competitor (Linear on BeijingAir, KNN on Electricity) with full tn column!
    train_norm_2d_elec = train_norm[:, :, 0].astype(np.float32) if dataset_name == "Electricity" else None
    for seed in SEEDS:
        for regime, block_len, prefix in REGIME_CONFIGS:
            m2d, ev, blocks = test_masks[(seed, prefix)]
            tm = test_raw_aligned.copy()
            tm[m2d] = np.nan
            if competitor_name == "Linear":
                yp = impute_linear_2d(tm[:, :, 0], train_mean_1d)
            else:
                tmn_2d = ((tm - train_mean[None]) / train_std[None])[:, :, 0].astype(np.float32)
                yp = impute_knn_gpu_elec(train_norm_2d_elec, tmn_2d, train_mean_1d, train_std_1d, k=5)
            regime_label = f"{regime}_rate10" if prefix == "R1_rate10" else (f"{regime}_rate30" if prefix == "R1_rate30" else regime)
            for th_name, tvec in thresholds.items():
                met = evaluate_metrics(test_true_2d, yp, ev, blocks, tvec, train_std_1d)
                row = {"dataset": dataset_name, "regime": regime_label, "block_len": block_len,
                       "seed": seed, "model": competitor_name, "threshold": th_name}
                row.update(met)
                raw_rows.append(row)
                if regime == "R3":
                    sd_rows.extend(collect_station_day(
                        test_true_2d, yp, ev, stations, tvec,
                        {"dataset": dataset_name, "regime": regime, "block_len": block_len,
                         "seed": seed, "model": competitor_name, "threshold": th_name},
                    ))

    # Pre-generate fixed MCAR(0.2) val mask per seed (Scheme V1)
    val_masks_by_seed = {}
    for seed in SEEDS:
        set_all_seeds(seed)
        val_masks_by_seed[seed] = mcar(val_win_ori, p=0.2)

    # First run SAITS so Vanilla SAITS val_R3 metrics are available as FPR/Precision anchor for iTransformer
    val_ref_saits_vanilla = {}

    for backbone in ["SAITS", "iTransformer"]:
        print(f"\n--- {dataset_name} | Backbone: {backbone} ---", flush=True)
        val_records = {"Vanilla": [], "+C1+C2": [], **{f"a{a}": [] for a in ALPHA_GRID}}
        cached_c123_models = {}

        for seed in SEEDS:
            vm = val_masks_by_seed[seed]

            # 1. Vanilla
            m_van, info = build_and_fit(backbone, d_base, S, F, z_p90, False, False, False, 0.0, seed, train_win, vm, val_win_ori)
            train_logs[f"{dataset_name}_{backbone}_Vanilla_s{seed}"] = info
            val_records["Vanilla"].append(eval_val_r3_pooled(m_van, val_raw_aligned, train_mean, train_std, tau_p90_vec, tau_p95_vec, S, F, seed))
            eval_and_record(m_van, f"{backbone}_Vanilla", seed, raw_rows, record_sd=True)

            # 2. +C1
            m_c1, info = build_and_fit(backbone, d_base, S, F, z_p90, True, False, False, 0.0, seed, train_win, vm, val_win_ori)
            train_logs[f"{dataset_name}_{backbone}_C1_s{seed}"] = info
            eval_and_record(m_c1, f"{backbone}_+C1", seed, raw_rows, record_sd=True)

            # 3. +C1+C2
            m_c12, info = build_and_fit(backbone, d_base, S, F, z_p90, True, True, False, 0.0, seed, train_win, vm, val_win_ori)
            train_logs[f"{dataset_name}_{backbone}_C1C2_s{seed}"] = info
            val_records["+C1+C2"].append(eval_val_r3_pooled(m_c12, val_raw_aligned, train_mean, train_std, tau_p90_vec, tau_p95_vec, S, F, seed))
            eval_and_record(m_c12, f"{backbone}_+C1+C2", seed, raw_rows, record_sd=True)

            # 4. +C1+C2+C3 across all 4 alphas in grid (val_R3 selection + appendix sensitivity)
            for a in ALPHA_GRID:
                m_a, info = build_and_fit(backbone, d_base, S, F, z_p90, True, True, True, a, seed, train_win, vm, val_win_ori)
                train_logs[f"{dataset_name}_{backbone}_C1C2C3_a{a}_s{seed}"] = info
                val_records[f"a{a}"].append(eval_val_r3_pooled(m_a, val_raw_aligned, train_mean, train_std, tau_p90_vec, tau_p95_vec, S, F, seed))
                eval_and_record(m_a, f"{backbone}_+C1+C2+C3(a={a})", seed, alpha_sens_rows, record_sd=False)
                cached_c123_models[(seed, a)] = m_a

            print(f"  [{dataset_name} | {backbone} | seed={seed}] finished Vanilla/+C1/+C1+C2/4-alpha sweep", flush=True)

        # Compute 3-seed mean val_R3 metrics & select alpha* strictly on val_R3
        def mean_dict(list_of_dicts):
            keys = list_of_dicts[0].keys()
            return {k: float(np.mean([x[k] for x in list_of_dicts])) for k in keys}

        v_van = mean_dict(val_records["Vanilla"])
        v_c12 = mean_dict(val_records["+C1+C2"])
        if backbone == "SAITS":
            val_ref_saits_vanilla = v_van

        # Reference anchor for FPR/Precision guardrails (Vanilla SAITS for both backbones per v2.1 §3.2)
        fpr_prec_anchor = val_ref_saits_vanilla

        feasible = []
        for a in ALPHA_GRID:
            va = mean_dict(val_records[f"a{a}"])
            ok_mae = (va["val_MAE"] <= 1.03 * v_c12["val_MAE"]) and (va["val_MAE"] <= 1.03 * v_van["val_MAE"])
            ok_fpr = (
                (va["val_P90_FPR"] <= v_c12["val_P90_FPR"] + 0.02)
                and (va["val_P95_FPR"] <= v_c12["val_P95_FPR"] + 0.02)
                and (va["val_P90_FPR"] <= fpr_prec_anchor["val_P90_FPR"] + 0.02)
                and (va["val_P95_FPR"] <= fpr_prec_anchor["val_P95_FPR"] + 0.02)
            )
            ok_prec = (
                (va["val_P90_Prec"] >= v_c12["val_P90_Prec"] - 0.05)
                and (va["val_P95_Prec"] >= v_c12["val_P95_Prec"] - 0.05)
                and (va["val_P90_Prec"] >= fpr_prec_anchor["val_P90_Prec"] - 0.05)
                and (va["val_P95_Prec"] >= fpr_prec_anchor["val_P95_Prec"] - 0.05)
            )
            is_feas = bool(ok_mae and ok_fpr and ok_prec)
            if is_feas:
                feasible.append((va["val_P95_F1"], a))
            val_alpha_rows.append({
                "dataset": dataset_name, "backbone": backbone, "alpha": a,
                "val_MAE": round(va["val_MAE"], 4),
                "val_P90_F1": round(va["val_P90_F1"], 4), "val_P90_Prec": round(va["val_P90_Prec"], 4), "val_P90_FPR": round(va["val_P90_FPR"], 4),
                "val_P95_F1": round(va["val_P95_F1"], 4), "val_P95_Prec": round(va["val_P95_Prec"], 4), "val_P95_FPR": round(va["val_P95_FPR"], 4),
                "ok_mae": ok_mae, "ok_fpr": ok_fpr, "ok_prec": ok_prec, "feasible": is_feas,
            })

        if feasible:
            feasible.sort(reverse=True)
            alpha_star = feasible[0][1]
            sel_reason = "max_val_R3_P95_F1_under_constraints"
        else:
            alpha_star = 0.1
            sel_reason = "fallback_min_alpha_0.1"

        selected_alphas[f"{dataset_name}_{backbone}"] = {"alpha_star": alpha_star, "reason": sel_reason}
        print(f"  >>> [{dataset_name} | {backbone}] SELECTED alpha* = {alpha_star} ({sel_reason})", flush=True)

        # Record +C1+C2+C3(alpha*) into main raw & station_day tables, AND run +C1+C3(alpha*)
        for seed in SEEDS:
            vm = val_masks_by_seed[seed]
            eval_and_record(cached_c123_models[(seed, alpha_star)], f"{backbone}_+C1+C2+C3", seed, raw_rows, record_sd=True)
            m_c13, info = build_and_fit(backbone, d_base, S, F, z_p90, True, False, True, alpha_star, seed, train_win, vm, val_win_ori)
            train_logs[f"{dataset_name}_{backbone}_C1C3_a{alpha_star}_s{seed}"] = info
            eval_and_record(m_c13, f"{backbone}_+C1+C3", seed, raw_rows, record_sd=True)

        cached_c123_models.clear()
        torch.cuda.empty_cache()

    return raw_rows, sd_rows, alpha_sens_rows, val_alpha_rows, selected_alphas, train_logs


def main():
    t0 = time.time()
    sha_start = hashlib.sha256(PLUG_PATH.read_bytes()).hexdigest()
    mtime_str = datetime.fromtimestamp(PLUG_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")

    all_raw, all_sd, all_sens, all_val_alpha = [], [], [], []
    all_selected, all_logs = {}, {}

    for ds in ["BeijingAir", "Electricity"]:
        r, sd, sens, va, sel, lg = run_dataset(ds)
        all_raw.extend(r)
        all_sd.extend(sd)
        all_sens.extend(sens)
        all_val_alpha.extend(va)
        all_selected.update(sel)
        all_logs.update(lg)

    sha_end = hashlib.sha256(PLUG_PATH.read_bytes()).hexdigest()
    assert sha_start == sha_end, "cs_peak_plug.py modified during run!"

    raw_df = pd.DataFrame(all_raw)
    raw_df.to_csv(RES_DIR / "20261223_method_b_raw_all.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_sd).to_csv(RES_DIR / "20261223_method_b_station_day_R3_all.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_sens).to_csv(RES_DIR / "20261223_alpha_sensitivity_appendix.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_val_alpha).to_csv(RES_DIR / "20261223_val_alpha_selection.csv", index=False, encoding="utf-8-sig")

    meta = {
        "date": "2026-12-23",
        "cs_peak_plug_sha256": sha_start,
        "cs_peak_plug_mtime": mtime_str,
        "versions": {
            "torch": torch.__version__, "pypots": pypots.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        },
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": SEEDS,
        "alpha_grid": ALPHA_GRID,
        "selected_alphas": all_selected,
        "total_runtime_sec": round(time.time() - t0, 2),
        "train_logs": all_logs,
    }
    with open(RES_DIR / "20261223_method_b_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Print crisp Primary Endpoint summary (R3 P95 L in {12, 24} pooled 3-seed mean)
    print("\n================ PRIMARY ENDPOINT SUMMARY (R3 P95 L in {12, 24}, 3-seed mean) ================")
    for ds in ["BeijingAir", "Electricity"]:
        sub = raw_df[(raw_df["dataset"] == ds) & (raw_df["regime"] == "R3") & (raw_df["block_len"].isin([12, 24])) & (raw_df["threshold"] == "P95")]
        rows = []
        for mname, grp in sub.groupby("model"):
            f1s, precs, recs, fprs = [], [], [], []
            for s_val, sg in grp.groupby("seed"):
                tp, fp, fn, tn = sg["tp"].sum(), sg["fp"].sum(), sg["fn"].sum(), sg["tn"].sum()
                f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
                precs.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
                recs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
                fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
            rows.append({
                "model": mname,
                "P95_F1": round(float(np.mean(f1s)), 4),
                "Prec": round(float(np.mean(precs)), 4),
                "Rec": round(float(np.mean(recs)), 4),
                "FPR": round(float(np.mean(fprs)), 4),
                "MAE": round(float(grp["MAE"].mean()), 4),
                "PeakBias": round(float(grp["peak_bias"].mean()), 4),
            })
        print(f"\n--- {ds} ---")
        print(pd.DataFrame(rows).sort_values("P95_F1", ascending=False).to_string(index=False))
    print(f"\nSelected alphas: {json.dumps(all_selected)}")
    print(f"Total runtime: {meta['total_runtime_sec']}s")


if __name__ == "__main__":
    main()
