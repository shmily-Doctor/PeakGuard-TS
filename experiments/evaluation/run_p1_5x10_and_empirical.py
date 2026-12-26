"""
P1 Robustness Suite — Part A & Part B (v0.3.0 Milestone):
  Part P1-A: Decoupled 5 Training Seeds x 10 Independent Test Mask Sets
             (train_seeds=[101,202,303,404,505] x mask_seeds=[1001..1010])
             on BOTH BeijingAir (strict 5-7) and Electricity (strict 8-12).
             Trains each stochastic model ONLY 5 times, evaluates across all 10
             independent test mask pairs (L in {12, 24}) -> 50 cells/model, and
             performs Two-Way Variance Decomposition (Train vs Mask vs Interaction/Residual).
  Part P1-B: BeijingAir Real Natural-Outage Empirical Bootstrap Evaluation.
             Extracts empirical multi-hour missing run lengths (L >= 4h, incl. >24h
             multi-day runs up to 72h) and empirical multi-site simultaneous drop counts
             (k >= 2, incl. real k=12 full-network blackouts) strictly from BeijingAir
             training split (0:24544, ZERO test leakage), and evaluates the 5 trained
             models + non-deep baselines across 10 empirical test masks.
Outputs to independent directory 03_代码与实验/results_v6_p1/.
"""

import hashlib
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from project_config import DATA_DIR, configure_pypots_home  # noqa: E402

configure_pypots_home()

import pypots  # noqa: E402
from pygrinder import mcar  # noqa: E402
from pypots.optim import Adam  # noqa: E402
from cs_peak_plug import PlugSAITS, PlugiTransformer  # noqa: E402

OUT_DIR = EXP_DIR / "results_v6_p1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLUG_PATH = EXP_DIR / "cs_peak_plug.py"

TRAIN_SEEDS = [101, 202, 303, 404, 505]
MASK_SEEDS = list(range(1001, 1011))
EMP_MASK_SEEDS = list(range(2001, 2011))
WINDOW_LEN = 48
ALPHA_STAR = 0.1


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_windows(arr_3d: np.ndarray, win_len: int = 48) -> np.ndarray:
    n_win = arr_3d.shape[0] // win_len
    return arr_3d[: n_win * win_len].reshape(n_win, win_len, -1).astype(np.float32)


def time_features_from_timestamps(ts_arr) -> np.ndarray:
    dt = pd.to_datetime(ts_arr)
    hour = dt.hour.to_numpy(dtype=np.float32)
    dow = dt.day_of_week.to_numpy(dtype=np.float32)
    month = dt.month.to_numpy(dtype=np.float32)
    return np.stack([
        np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0),
        np.sin(2 * np.pi * month / 12.0), np.cos(2 * np.pi * month / 12.0),
    ], axis=1).astype(np.float32)


def gen_strict_r3_mask(T: int, S: int, L: int, seed_int: int) -> np.ndarray:
    """Strictly ceil(0.4*S)..floor(0.6*S) synchronous stations dropped."""
    rng = np.random.default_rng(seed_int)
    mask_2d = np.zeros((T, S), dtype=bool)
    stride = L + 1
    n_slots = T // stride
    n_windows = min(int(round((0.20 * T * S) / (L * (S * 0.5)))), n_slots)
    chosen = np.sort(rng.choice(n_slots, size=n_windows, replace=False))
    min_k = max(1, int(math.ceil(S * 0.4)))
    max_k = min(S, int(math.floor(S * 0.6)))
    for slot in chosen:
        st = int(slot * stride)
        en = min(st + L, T)
        k = int(rng.integers(min_k, max_k + 1))
        sts = np.sort(rng.choice(S, size=k, replace=False))
        mask_2d[st:en, sts] = True
    return mask_2d


def extract_beijing_empirical_outage_dist(train_pm25: np.ndarray):
    """Extract empirical multi-hour contiguous run lengths (L>=4, capped at 72h) and multi-site k>=2 distribution from train_raw ONLY."""
    isna = np.isnan(train_pm25)
    T, S = isna.shape
    runs = []
    for s in range(S):
        cur = 0
        for v in isna[:, s]:
            if v:
                cur += 1
            elif cur > 0:
                runs.append(cur)
                cur = 0
        if cur > 0:
            runs.append(cur)
    runs_arr = np.array(runs, dtype=int)
    emp_lengths = np.clip(runs_arr[runs_arr >= 4], 4, 72)

    sync_counts = isna.sum(axis=1)
    emp_k = sync_counts[sync_counts >= 2].astype(int)

    stats = {
        "train_natural_missing_rate": round(float(isna.mean()), 5),
        "total_natural_runs": int(len(runs_arr)),
        "n_runs_ge4h": int(len(emp_lengths)),
        "run_ge4h_median": float(np.median(emp_lengths)),
        "run_ge4h_mean": round(float(np.mean(emp_lengths)), 2),
        "run_ge4h_p90": float(np.percentile(emp_lengths, 90)),
        "run_ge4h_frac_gt24h": round(float(np.mean(emp_lengths > 24)), 4),
        "multi_site_hours_ge2": int(len(emp_k)),
        "multi_site_k_counts": {str(k): int(v) for k, v in zip(*np.unique(emp_k, return_counts=True))},
    }
    return emp_lengths, emp_k, stats


def gen_empirical_natural_mask(T: int, S: int, emp_lengths: np.ndarray, emp_k: np.ndarray, target_rate: float, seed_int: int) -> np.ndarray:
    """Bootstrap-sample realistic multi-site outage episodes using empirical (L, k) from Beijing train split."""
    rng = np.random.default_rng(seed_int)
    mask_2d = np.zeros((T, S), dtype=bool)
    target_cells = int(round(target_rate * T * S))
    guard = 0
    while int(mask_2d.sum()) < target_cells and guard < 4000:
        guard += 1
        L = int(rng.choice(emp_lengths))
        k = int(rng.choice(emp_k))
        st = int(rng.integers(0, max(1, T - L)))
        sts = rng.choice(S, size=min(k, S), replace=False)
        mask_2d[st : st + L, sts] = True
    return mask_2d


def impute_linear(masked_2d, train_mean):
    out = pd.DataFrame(masked_2d).interpolate(method="linear", axis=0, limit_direction="both").to_numpy(dtype=np.float32, copy=True)
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_mean[s]
    return out


def impute_locf(masked_2d, train_mean):
    out = pd.DataFrame(masked_2d).ffill().to_numpy(dtype=np.float32, copy=True)
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_mean[s]
    return out


@torch.no_grad()
def impute_knn_gpu(train_norm_2d, query_masked_norm_2d, mean_t, std_t, S, F, k=5, chunk_size=256):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tr_obs = (~np.isnan(train_norm_2d)).astype(np.float32)
    tr_val = np.nan_to_num(train_norm_2d, nan=0.0).astype(np.float32)
    tr_val_t = torch.from_numpy(tr_val).to(device)
    tr_obs_t = torch.from_numpy(tr_obs).to(device)
    tr_sq_t = tr_val_t ** 2

    target_cols = [s * F for s in range(S)]
    tr_tgt_val = tr_val_t[:, target_cols]
    tr_tgt_obs = tr_obs_t[:, target_cols]

    T_q = query_masked_norm_2d.shape[0]
    pred_norm = np.zeros((T_q, S), dtype=np.float32)
    for i0 in range(0, T_q, chunk_size):
        i1 = min(i0 + chunk_size, T_q)
        q_raw = query_masked_norm_2d[i0:i1]
        q_obs_np = (~np.isnan(q_raw)).astype(np.float32)
        q_obs = torch.from_numpy(q_obs_np).to(device)
        q_val = torch.from_numpy(np.nan_to_num(q_raw, nan=0.0).astype(np.float32)).to(device)
        q_sq = q_val ** 2

        overlap = q_obs @ tr_obs_t.T
        sq_dist = (q_sq @ tr_obs_t.T) + (q_obs @ tr_sq_t.T) - 2.0 * (q_val @ tr_val_t.T)
        # Note: when all S stations drop simultaneously (k=12 blackout), overlap == 0 -> falls back to 0 norm (train mean)!
        mean_sq_dist = torch.where(overlap > 0, sq_dist / overlap.clamp(min=1.0), torch.tensor(1e9, device=device))

        _, nn_idx = torch.topk(mean_sq_dist, k=k, dim=1, largest=False)
        nn_vals = tr_tgt_val[nn_idx]
        nn_obs = tr_tgt_obs[nn_idx]
        est = (nn_vals * nn_obs).sum(dim=1) / nn_obs.sum(dim=1).clamp(min=1.0)
        # Zero-overlap rows (100% network blackout) fallback cleanly to train mean (norm=0)
        has_any_obs = (q_obs.sum(dim=1, keepdim=True) > 0)
        est = torch.where(has_any_obs, est, torch.zeros_like(est))
        pred_norm[i0:i1] = est.cpu().numpy()

    pred_phys = pred_norm * std_t[None, :] + mean_t[None, :]
    out = query_masked_norm_2d[:, target_cols] * std_t[None, :] + mean_t[None, :]
    nan_m = np.isnan(out)
    out[nan_m] = pred_phys[nan_m]
    return out


def train_hgbr_models(train_y, train_tf, seed):
    S = train_y.shape[1]
    models = []
    for s in range(S):
        other = [j for j in range(S) if j != s]
        y = train_y[:, s]
        valid = ~np.isnan(y)
        X = np.concatenate([train_y[valid][:, other], train_tf[valid]], axis=1)
        reg = HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.08, random_state=seed + s)
        reg.fit(X, y[valid])
        models.append(reg)
    return models


def predict_hgbr(models, masked_y, tf):
    S = masked_y.shape[1]
    out = masked_y.copy()
    for s in range(S):
        other = [j for j in range(S) if j != s]
        nan_m = np.isnan(out[:, s])
        if np.any(nan_m):
            X = np.concatenate([masked_y[nan_m][:, other], tf[nan_m]], axis=1)
            out[nan_m, s] = models[s].predict(X).astype(np.float32)
    return out


def build_plug_model(backbone, d_base, S, F, d_model, lr, dropout, z_p90, c1, c2, c3, alpha, seed):
    set_all_seeds(seed)
    n_heads = 4 if d_model % 4 == 0 else 2
    d_k = d_model // n_heads
    cls = PlugSAITS if backbone == "SAITS" else PlugiTransformer
    return cls(
        n_steps=WINDOW_LEN, d_base=d_base, n_stations=S, n_feat_per_station=F,
        z_p90_per_station=z_p90, use_c1=c1, use_c2=c2, use_c3=c3, alpha=alpha, seed=seed,
        n_layers=2, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_k, d_ffn=d_model,
        dropout=dropout, batch_size=64, epochs=50, patience=10,
        optimizer=Adam(lr=lr), device="cuda:0", verbose=False,
    )


def eval_pair_layer123(y_true_2d, pred_list, eval_list, tau_vec):
    """Unified single-(train_seed, mask_seed) cell evaluation (strictly excluding zero-peak sites TP+FN==0)."""
    S = y_true_2d.shape[1]
    tp_s = np.zeros(S, dtype=np.int64)
    fp_s = np.zeros(S, dtype=np.int64)
    fn_s = np.zeros(S, dtype=np.int64)
    abs_err_sum = 0.0
    n_pts = 0
    pb_err_sum = 0.0
    n_peaks_tot = 0

    for yp, em in zip(pred_list, eval_list):
        m = em.astype(bool)
        if not np.any(m):
            continue
        diff = yp - y_true_2d
        abs_err_sum += float(np.sum(np.abs(diff[m])))
        n_pts += int(np.sum(m))
        for s in range(S):
            ms = m[:, s]
            if not np.any(ms):
                continue
            yt_s = y_true_2d[ms, s]
            yp_s = yp[ms, s]
            t_pos = yt_s >= tau_vec[s]
            p_pos = yp_s >= tau_vec[s]
            tp_s[s] += int(np.sum(t_pos & p_pos))
            fp_s[s] += int(np.sum((~t_pos) & p_pos))
            fn_s[s] += int(np.sum(t_pos & (~p_pos)))
            if np.any(t_pos):
                pb_err_sum += float(np.sum(yp_s[t_pos] - yt_s[t_pos]))
                n_peaks_tot += int(np.sum(t_pos))

    mae = abs_err_sum / max(1, n_pts)
    tp_all, fp_all, fn_all = int(tp_s.sum()), int(fp_s.sum()), int(fn_s.sum())
    micro_f1 = 2 * tp_all / (2 * tp_all + fp_all + fn_all) if (2 * tp_all + fp_all + fn_all) > 0 else 0.0
    peak_bias = pb_err_sum / n_peaks_tot if n_peaks_tot > 0 else float("nan")

    act_f1s = []
    for s in range(S):
        if tp_s[s] + fn_s[s] > 0:  # strictly active sites only!
            denom = 2 * tp_s[s] + fp_s[s] + fn_s[s]
            act_f1s.append(2 * tp_s[s] / denom if denom > 0 else 0.0)

    if act_f1s:
        act_sorted = sorted(act_f1s)
        macro_f1 = float(np.mean(act_sorted))
        k_w = max(1, math.ceil(0.2 * len(act_sorted)))
        worst20_f1 = float(np.mean(act_sorted[:k_w]))
    else:
        macro_f1 = worst20_f1 = float("nan")

    return {
        "MAE": round(mae, 4),
        "MicroF1": round(micro_f1, 4),
        "MacroF1": round(macro_f1, 4) if not math.isnan(macro_f1) else np.nan,
        "Worst20F1": round(worst20_f1, 4) if not math.isnan(worst20_f1) else np.nan,
        "PeakBias": round(peak_bias, 4) if not math.isnan(peak_bias) else np.nan,
        "N_active": len(act_f1s),
    }


def compute_two_way_variance_decomp(df_cells: pd.DataFrame) -> pd.DataFrame:
    """
    Two-way crossed (TrainSeed x MaskSeed) Sums-of-Squares & Variance Component Decomposition:
      Y_{ij} = mu + alpha_i (train) + beta_j (mask) + eps_{ij} (interaction/residual)
    Reports grand mean, total SD, SD_train_means, SD_mask_means, and % SS shares.
    """
    rows = []
    for (ds, th, model), grp in df_cells.groupby(["dataset", "threshold", "model"]):
        for metric in ["MicroF1", "MacroF1", "MAE", "PeakBias"]:
            piv = grp.pivot(index="train_seed", columns="mask_seed", values=metric)
            mat = piv.to_numpy(dtype=float)
            if np.isnan(mat).any():
                continue
            I, J = mat.shape
            grand = float(mat.mean())
            row_means = mat.mean(axis=1, keepdims=True)
            col_means = mat.mean(axis=0, keepdims=True)

            ss_tot = float(np.sum((mat - grand) ** 2))
            ss_train = float(J * np.sum((row_means - grand) ** 2)) if I > 1 else 0.0
            ss_mask = float(I * np.sum((col_means - grand) ** 2)) if J > 1 else 0.0
            ss_res = max(0.0, ss_tot - ss_train - ss_mask)

            # Method-of-moments ANOVA variance components (truncated at 0)
            if I > 1 and J > 1:
                ms_train = ss_train / (I - 1)
                ms_mask = ss_mask / (J - 1)
                ms_res = ss_res / ((I - 1) * (J - 1))
                var_train = max(0.0, (ms_train - ms_res) / J)
                var_mask = max(0.0, (ms_mask - ms_res) / I)
                var_res = ms_res
            elif I == 1 and J > 1:
                var_train = 0.0
                var_mask = ss_mask / (J - 1)
                var_res = 0.0
            else:
                var_train = var_mask = var_res = 0.0

            var_sum = var_train + var_mask + var_res
            rows.append({
                "dataset": ds,
                "threshold": th,
                "model": model,
                "metric": metric,
                "n_train_seeds": I,
                "n_mask_seeds": J,
                "mean": round(grand, 4),
                "total_sd": round(float(np.std(mat, ddof=1)) if mat.size > 1 else 0.0, 4),
                "sd_across_train_seeds": round(float(np.std(row_means.ravel(), ddof=1)) if I > 1 else 0.0, 4),
                "sd_across_mask_seeds": round(float(np.std(col_means.ravel(), ddof=1)) if J > 1 else 0.0, 4),
                "ss_share_train_%": round(100.0 * ss_train / ss_tot, 2) if ss_tot > 1e-12 else 0.0,
                "ss_share_mask_%": round(100.0 * ss_mask / ss_tot, 2) if ss_tot > 1e-12 else 0.0,
                "ss_share_residual_%": round(100.0 * ss_res / ss_tot, 2) if ss_tot > 1e-12 else 0.0,
                "varcomp_share_train_%": round(100.0 * var_train / var_sum, 2) if var_sum > 1e-12 else 0.0,
                "varcomp_share_mask_%": round(100.0 * var_mask / var_sum, 2) if var_sum > 1e-12 else 0.0,
                "varcomp_share_residual_%": round(100.0 * var_res / var_sum, 2) if var_sum > 1e-12 else 0.0,
            })
    return pd.DataFrame(rows)


def run_dataset_5x10(dataset_name: str):
    print(f"\n================ P1-A (5x10 Decoupled Seeds): {dataset_name} ================", flush=True)
    if dataset_name == "BeijingAir":
        proc = DATA_DIR / "processed"
        d = np.load(proc / "beijing_air_split.npz", allow_pickle=True)
        with open(proc / "beijing_split_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        S, F = 12, 11
        th_cfg = meta["thresholds_prefixed_from_train_only"]
        tau_p90 = np.full(S, float(th_cfg["tau_p90"]), dtype=np.float32)
        tau_p95 = np.full(S, float(th_cfg["tau_p95"]), dtype=np.float32)
        deep_cfgs = [
            ("SAITS_Vanilla", "SAITS", 128, 1e-3, 0.1, False, False, False, 0.0),
            ("SAITS_+C1", "SAITS", 128, 1e-3, 0.1, True, False, False, 0.0),
            ("SAITS_+C1+C2", "SAITS", 128, 1e-3, 0.1, True, True, False, 0.0),
            ("SAITS_+C1+C2+C3", "SAITS", 128, 1e-3, 0.1, True, True, True, ALPHA_STAR),
            ("iTransformer_Vanilla", "iTransformer", 128, 1e-3, 0.1, False, False, False, 0.0),
            ("iTransformer_+C1+C2+C3", "iTransformer", 128, 1e-3, 0.1, True, True, True, ALPHA_STAR),
        ]
    else:
        proc = DATA_DIR / "processed_electricity"
        d = np.load(proc / "electricity_split.npz", allow_pickle=True)
        S, F = 20, 1
        tau_p90 = d["tau_p90"].astype(np.float32)
        tau_p95 = d["tau_p95"].astype(np.float32)
        deep_cfgs = [
            ("SAITS_Vanilla", "SAITS", 128, 1e-3, 0.1, False, False, False, 0.0),
            ("SAITS_+C1+C2", "SAITS", 128, 1e-3, 0.1, True, True, False, 0.0),
            ("SAITS_Tuned", "SAITS", 32, 1e-3, 0.2, False, False, False, 0.0),
            ("SAITS_Tuned_+CS-PeakPlug", "SAITS", 32, 1e-3, 0.2, True, True, True, ALPHA_STAR),
        ]

    train_raw = d["train_raw"].astype(np.float32)
    val_raw = d["val_raw"].astype(np.float32)
    test_raw = d["test_raw"].astype(np.float32)
    train_mean = d["train_mean"].astype(np.float32)
    train_std = d["train_std"].astype(np.float32)

    T_va = (val_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    T_te = (test_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    val_raw_al = val_raw[:T_va]
    test_raw_al = test_raw[:T_te]
    y_true_2d = test_raw_al[:, :, 0]
    obs_te = ~np.isnan(y_true_2d)

    train_norm = (train_raw - train_mean[None]) / train_std[None]
    val_norm_al = (val_raw_al - train_mean[None]) / train_std[None]
    test_norm_al = (test_raw_al - train_mean[None]) / train_std[None]

    mean_t = train_mean[:, 0]
    std_t = train_std[:, 0]
    z_p90 = ((tau_p90 - mean_t) / std_t).astype(np.float32)
    thresholds = {"P95": tau_p95, "P90": tau_p90}

    timestamps = d["timestamps"]
    t_tr_end = int(d["t_train_end"])
    t_va_end = int(d["t_val_end"])
    tr_tf = time_features_from_timestamps(timestamps[:t_tr_end])
    te_tf = time_features_from_timestamps(timestamps[t_va_end : t_va_end + T_te])

    X_train_win = make_windows(train_norm, WINDOW_LEN)
    X_val_ori = make_windows(val_norm_al, WINDOW_LEN)
    train_norm_2d = train_norm.reshape(train_norm.shape[0], S * F)

    # Pre-generate 10 independent strict R3 test mask pairs (L=12, L=24)
    mask_sets = {}
    for m_seed in MASK_SEEDS:
        pair = []
        for L in [12, 24]:
            m2d = gen_strict_r3_mask(T_te, S, L, m_seed * 100 + L)
            mr = test_raw_al.copy()
            mn = test_norm_al.copy()
            for f in range(F):
                mr[:, :, f][m2d] = np.nan
                mn[:, :, f][m2d] = np.nan
            pair.append((m2d, m2d & obs_te, mr, mn))
        mask_sets[m_seed] = pair

    # If BeijingAir, also prepare Part P1-B: 10 empirical natural-outage test masks!
    emp_mask_sets = {}
    emp_stats = None
    if dataset_name == "BeijingAir":
        emp_lengths, emp_k, emp_stats = extract_beijing_empirical_outage_dist(train_raw[:, :, 0])
        with open(OUT_DIR / "20261226_p1b_empirical_outage_stats.json", "w", encoding="utf-8") as f:
            json.dump(emp_stats, f, ensure_ascii=False, indent=2)
        for e_seed in EMP_MASK_SEEDS:
            m2d = gen_empirical_natural_mask(T_te, S, emp_lengths, emp_k, 0.18, e_seed)
            mr = test_raw_al.copy()
            mn = test_norm_al.copy()
            for f in range(F):
                mr[:, :, f][m2d] = np.nan
                mn[:, :, f][m2d] = np.nan
            emp_mask_sets[e_seed] = [(m2d, m2d & obs_te, mr, mn)]

    cells_5x10 = []
    cells_emp = []

    # 1. Deterministic baselines (1 train_seed=0 x 10 mask_seeds)
    for det_name, det_fn in [
        ("Linear", lambda mr, mn: impute_linear(mr[:, :, 0], mean_t)),
        ("LOCF", lambda mr, mn: impute_locf(mr[:, :, 0], mean_t)),
        ("KNN", lambda mr, mn: impute_knn_gpu(train_norm_2d, mn.reshape(T_te, S * F), mean_t, std_t, S, F, k=5)),
    ]:
        for m_seed, pair in mask_sets.items():
            preds = [det_fn(mr, mn) for (_, _, mr, mn) in pair]
            evals = [ev for (_, ev, _, _) in pair]
            for th_name, tvec in thresholds.items():
                res = eval_pair_layer123(y_true_2d, preds, evals, tvec)
                cells_5x10.append({"dataset": dataset_name, "threshold": th_name, "model": det_name,
                                   "train_seed": 0, "mask_seed": m_seed, **res})
        if dataset_name == "BeijingAir":
            for e_seed, pair in emp_mask_sets.items():
                preds = [det_fn(mr, mn) for (_, _, mr, mn) in pair]
                evals = [ev for (_, ev, _, _) in pair]
                for th_name, tvec in thresholds.items():
                    res = eval_pair_layer123(y_true_2d, preds, evals, tvec)
                    cells_emp.append({"dataset": dataset_name, "threshold": th_name, "model": det_name,
                                      "train_seed": 0, "mask_seed": e_seed, **res})

    # 2. Stochastic models: train 5 times, evaluate across all 10 masks (+ 10 empirical masks on Beijing!)
    for t_seed in TRAIN_SEEDS:
        t0 = time.time()
        set_all_seeds(t_seed)
        X_val_mcar = mcar(X_val_ori.copy(), 0.2)
        val_set = {"X": X_val_mcar, "X_ori": X_val_ori}
        train_set = {"X": X_train_win}

        # HGBR
        hgbr = train_hgbr_models(train_raw[:, :, 0], tr_tf, t_seed)
        for m_seed, pair in mask_sets.items():
            preds = [predict_hgbr(hgbr, mr[:, :, 0], te_tf) for (_, _, mr, _) in pair]
            evals = [ev for (_, ev, _, _) in pair]
            for th_name, tvec in thresholds.items():
                res = eval_pair_layer123(y_true_2d, preds, evals, tvec)
                cells_5x10.append({"dataset": dataset_name, "threshold": th_name, "model": "HistGradientBoosting",
                                   "train_seed": t_seed, "mask_seed": m_seed, **res})
        if dataset_name == "BeijingAir":
            for e_seed, pair in emp_mask_sets.items():
                preds = [predict_hgbr(hgbr, mr[:, :, 0], te_tf) for (_, _, mr, _) in pair]
                evals = [ev for (_, ev, _, _) in pair]
                for th_name, tvec in thresholds.items():
                    res = eval_pair_layer123(y_true_2d, preds, evals, tvec)
                    cells_emp.append({"dataset": dataset_name, "threshold": th_name, "model": "HistGradientBoosting",
                                      "train_seed": t_seed, "mask_seed": e_seed, **res})

        # Deep models
        for name, bb, dm, lr, dr, c1, c2, c3, alpha in deep_cfgs:
            m_obj = build_plug_model(bb, S * F, S, F, dm, lr, dr, z_p90, c1, c2, c3, alpha, t_seed)
            m_obj.fit(train_set=train_set, val_set=val_set)

            for m_seed, pair in mask_sets.items():
                preds = []
                for (_, _, _, mn) in pair:
                    imp = m_obj.impute({"X": make_windows(mn, WINDOW_LEN)}).reshape(T_te, S, F)[:, :, 0]
                    preds.append(imp * std_t[None, :] + mean_t[None, :])
                evals = [ev for (_, ev, _, _) in pair]
                for th_name, tvec in thresholds.items():
                    res = eval_pair_layer123(y_true_2d, preds, evals, tvec)
                    cells_5x10.append({"dataset": dataset_name, "threshold": th_name, "model": name,
                                       "train_seed": t_seed, "mask_seed": m_seed, **res})

            if dataset_name == "BeijingAir":
                for e_seed, pair in emp_mask_sets.items():
                    preds = []
                    for (_, _, _, mn) in pair:
                        imp = m_obj.impute({"X": make_windows(mn, WINDOW_LEN)}).reshape(T_te, S, F)[:, :, 0]
                        preds.append(imp * std_t[None, :] + mean_t[None, :])
                    evals = [ev for (_, ev, _, _) in pair]
                    for th_name, tvec in thresholds.items():
                        res = eval_pair_layer123(y_true_2d, preds, evals, tvec)
                        cells_emp.append({"dataset": dataset_name, "threshold": th_name, "model": name,
                                          "train_seed": t_seed, "mask_seed": e_seed, **res})

            del m_obj
            torch.cuda.empty_cache()

        print(f"  [{dataset_name} train_seed={t_seed}] trained & evaluated across 10 masks in {time.time() - t0:.1f}s", flush=True)

    return cells_5x10, cells_emp


def main():
    t_start = time.time()
    bj_5x10, bj_emp = run_dataset_5x10("BeijingAir")
    el_5x10, _ = run_dataset_5x10("Electricity")

    df_5x10 = pd.DataFrame(bj_5x10 + el_5x10)
    df_decomp = compute_two_way_variance_decomp(df_5x10)
    df_emp = pd.DataFrame(bj_emp)
    df_emp_decomp = compute_two_way_variance_decomp(df_emp)

    df_5x10.to_csv(OUT_DIR / "20261226_p1a_5x10_cells.csv", index=False)
    df_decomp.to_csv(OUT_DIR / "20261226_p1a_variance_decomp.csv", index=False)
    df_emp.to_csv(OUT_DIR / "20261226_p1b_beijing_empirical_cells.csv", index=False)
    df_emp_decomp.to_csv(OUT_DIR / "20261226_p1b_beijing_empirical_summary.csv", index=False)

    print("\n=== P1-A: 5x10 Two-Way Variance Decomposition (P95 MicroF1 & MacroF1) ===")
    sub_p = df_decomp[(df_decomp["threshold"] == "P95") & (df_decomp["metric"].isin(["MicroF1", "MacroF1"]))]
    print(sub_p[["dataset", "model", "metric", "mean", "total_sd", "ss_share_train_%", "ss_share_mask_%", "ss_share_residual_%"]].to_string(index=False))

    print("\n=== P1-B: BeijingAir Empirical Natural-Outage Bootstrap (P95, 5x10) ===")
    sub_e = df_emp_decomp[(df_emp_decomp["threshold"] == "P95") & (df_emp_decomp["metric"].isin(["MicroF1", "MacroF1", "MAE", "PeakBias"]))]
    print(sub_e[["model", "metric", "mean", "total_sd", "ss_share_train_%", "ss_share_mask_%"]].to_string(index=False))

    meta = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cs_peak_plug_sha256": hashlib.sha256(PLUG_PATH.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "pypots_version": pypots.__version__,
        "sklearn_version": sklearn.__version__,
        "train_seeds": TRAIN_SEEDS,
        "mask_seeds": MASK_SEEDS,
        "empirical_mask_seeds": EMP_MASK_SEEDS,
        "runtime_sec": round(time.time() - t_start, 2),
    }
    with open(OUT_DIR / "20261226_p1ab_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\nP1-A & P1-B finished in {meta['runtime_sec']}s")


if __name__ == "__main__":
    main()
