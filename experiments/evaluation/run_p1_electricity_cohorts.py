"""
P1 Robustness Suite — Part C (Electricity Expanded Client Cohorts & 60-Client Grid):
Tests whether Electricity site-level disparity (Micro-F1 vs Macro-F1 divergence and
single-client LOSO sensitivity) is an artifact of the initial 20 clients or a general
structural phenomenon across heterogeneous smart-grid loads.

Deterministically ranks active clients strictly on the training split (0:24544) using
the exact same pre-defined rule (nonzero_fraction DESC, client_id ASC) and evaluates:
  1. Cohort_A_1_20   (original locked 20 clients MT_124..MT_190; R3 drops 8-12 clients)
  2. Cohort_B_21_40  (disjoint next 20 active clients; R3 drops 8-12 clients)
  3. Cohort_C_41_60  (disjoint next 20 active clients; R3 drops 8-12 clients)
  4. Expanded_60     (joint 60-client grid; R3 drops 24-36 clients = 40%-60% of 60)

Models evaluated across 3 seeds {42, 123, 2024} at P95 and P90 (unified per-seed mean):
  Linear, LOCF, KNN (k=5), HistGradientBoosting, SAITS_Vanilla,
  SAITS_Tuned (val-only d_model in {32, 64, 128} selected per cohort!),
  SAITS_Tuned_+CS-PeakPlug (alpha=0.1).
Reads LD2011_2014.txt directly without creating 400MB TSDB .pkl cache.
Outputs to 03_代码与实验/results_v6_p1/.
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
from cs_peak_plug import PlugSAITS  # noqa: E402

OUT_DIR = EXP_DIR / "results_v6_p1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLUG_PATH = EXP_DIR / "cs_peak_plug.py"
RAW_TXT = DATA_DIR / ".pypots" / "tsdb" / "electricity_load_diagrams" / "LD2011_2014.txt"

LOCKED_20_CLIENTS = [
    "MT_124", "MT_156", "MT_158", "MT_159", "MT_163",
    "MT_166", "MT_168", "MT_169", "MT_171", "MT_172",
    "MT_174", "MT_175", "MT_176", "MT_180", "MT_182",
    "MT_183", "MT_187", "MT_188", "MT_189", "MT_190",
]
SEEDS = [42, 123, 2024]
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
    return np.stack([
        np.sin(2 * np.pi * dt.hour.to_numpy(dtype=np.float32) / 24.0),
        np.cos(2 * np.pi * dt.hour.to_numpy(dtype=np.float32) / 24.0),
        np.sin(2 * np.pi * dt.day_of_week.to_numpy(dtype=np.float32) / 7.0),
        np.cos(2 * np.pi * dt.day_of_week.to_numpy(dtype=np.float32) / 7.0),
        np.sin(2 * np.pi * dt.month.to_numpy(dtype=np.float32) / 12.0),
        np.cos(2 * np.pi * dt.month.to_numpy(dtype=np.float32) / 12.0),
    ], axis=1).astype(np.float32)


def gen_strict_r3_mask(T: int, S: int, L: int, seed_int: int) -> np.ndarray:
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
def impute_knn_gpu(train_norm_2d, query_masked_norm_2d, mean_t, std_t, S, k=5, chunk_size=256):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tr_obs = (~np.isnan(train_norm_2d)).astype(np.float32)
    tr_val = np.nan_to_num(train_norm_2d, nan=0.0).astype(np.float32)
    tr_val_t = torch.from_numpy(tr_val).to(device)
    tr_obs_t = torch.from_numpy(tr_obs).to(device)
    tr_sq_t = tr_val_t ** 2

    T_q = query_masked_norm_2d.shape[0]
    pred_norm = np.zeros((T_q, S), dtype=np.float32)
    for i0 in range(0, T_q, chunk_size):
        i1 = min(i0 + chunk_size, T_q)
        q_raw = query_masked_norm_2d[i0:i1]
        q_obs = torch.from_numpy((~np.isnan(q_raw)).astype(np.float32)).to(device)
        q_val = torch.from_numpy(np.nan_to_num(q_raw, nan=0.0).astype(np.float32)).to(device)
        q_sq = q_val ** 2

        overlap = q_obs @ tr_obs_t.T
        sq_dist = (q_sq @ tr_obs_t.T) + (q_obs @ tr_sq_t.T) - 2.0 * (q_val @ tr_val_t.T)
        mean_sq_dist = torch.where(overlap > 0, sq_dist / overlap.clamp(min=1.0), torch.tensor(1e9, device=device))

        _, nn_idx = torch.topk(mean_sq_dist, k=k, dim=1, largest=False)
        nn_vals = tr_val_t[nn_idx]
        nn_obs = tr_obs_t[nn_idx]
        est = (nn_vals * nn_obs).sum(dim=1) / nn_obs.sum(dim=1).clamp(min=1.0)
        pred_norm[i0:i1] = est.cpu().numpy()

    pred_phys = pred_norm * std_t[None, :] + mean_t[None, :]
    out = query_masked_norm_2d * std_t[None, :] + mean_t[None, :]
    nan_m = np.isnan(out)
    out[nan_m] = pred_phys[nan_m]
    return out


def train_hgbr_models(train_y, train_tf, seed):
    S = train_y.shape[1]
    models = []
    for s in range(S):
        other = [j for j in range(S) if j != s]
        y = train_y[:, s]
        X = np.concatenate([train_y[:, other], train_tf], axis=1)
        reg = HistGradientBoostingRegressor(max_iter=120, max_depth=6, learning_rate=0.08, random_state=seed + s)
        reg.fit(X, y)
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


def build_saits_plug(S, d_model, lr, dropout, z_p90, c1, c2, c3, alpha, seed):
    set_all_seeds(seed)
    n_heads = 4 if d_model % 4 == 0 else 2
    d_k = d_model // n_heads
    return PlugSAITS(
        n_steps=WINDOW_LEN, d_base=S, n_stations=S, n_feat_per_station=1,
        z_p90_per_station=z_p90, use_c1=c1, use_c2=c2, use_c3=c3, alpha=alpha, seed=seed,
        n_layers=2, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_k, d_ffn=d_model,
        dropout=dropout, batch_size=64, epochs=50, patience=10,
        optimizer=Adam(lr=lr), device="cuda:0", verbose=False,
    )


def eval_seed_per_station_counts(y_true_2d, pred_pair, mask_pair, tau_vec):
    S = y_true_2d.shape[1]
    tp_s = np.zeros(S, dtype=np.int64)
    fp_s = np.zeros(S, dtype=np.int64)
    fn_s = np.zeros(S, dtype=np.int64)
    abs_err = 0.0
    n_pts = 0
    pb_err = 0.0
    n_pk = 0
    for yp, m2d in zip(pred_pair, mask_pair):
        diff = yp - y_true_2d
        abs_err += float(np.sum(np.abs(diff[m2d])))
        n_pts += int(np.sum(m2d))
        for s in range(S):
            ms = m2d[:, s]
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
                pb_err += float(np.sum(yp_s[t_pos] - yt_s[t_pos]))
                n_pk += int(np.sum(t_pos))
    return tp_s, fp_s, fn_s, abs_err / max(1, n_pts), (pb_err / n_pk if n_pk > 0 else float("nan"))


def summarize_cohort_unified(cohort_name, clients, seed_records):
    """Unified per-seed aggregation (matching DSH P0 unified script 100%, including LOSO vs KNN!)."""
    S = len(clients)
    summary_rows = []
    site_rows = []

    for th_name in ["P95", "P90"]:
        models = sorted({r["model"] for r in seed_records if r["threshold"] == th_name})
        # Build per-(model, seed) arrays
        by_ms = {(r["model"], r["seed"]): r for r in seed_records if r["threshold"] == th_name}

        # Per-site mean F1 across active seeds
        site_f1_map = {}
        site_active_map = {}
        for m in models:
            f1_per_s = np.full(S, np.nan)
            act_per_s = np.zeros(S, dtype=bool)
            for s in range(S):
                vals = []
                for sd in SEEDS:
                    rec = by_ms[(m, sd)]
                    tp, fp, fn = rec["tp_s"][s], rec["fp_s"][s], rec["fn_s"][s]
                    if tp + fn > 0:
                        act_per_s[s] = True
                        denom = 2 * tp + fp + fn
                        vals.append(2 * tp / denom if denom > 0 else 0.0)
                if vals:
                    f1_per_s[s] = float(np.mean(vals))
                site_rows.append({
                    "cohort": cohort_name, "threshold": th_name, "model": m,
                    "client": clients[s], "active_any_seed": bool(act_per_s[s]),
                    "F1_mean_over_seeds": round(float(f1_per_s[s]), 4) if not np.isnan(f1_per_s[s]) else np.nan,
                })
            site_f1_map[m] = f1_per_s
            site_active_map[m] = act_per_s

        # Precompute KNN per-seed LOSO Micro-F1 for comparison
        knn_micro_seeds = []
        knn_loso_seeds = np.zeros((len(SEEDS), S))
        for si, sd in enumerate(SEEDS):
            rk = by_ms[("KNN", sd)]
            tp_tot, fp_tot, fn_tot = rk["tp_s"].sum(), rk["fp_s"].sum(), rk["fn_s"].sum()
            knn_micro_seeds.append(2 * tp_tot / (2 * tp_tot + fp_tot + fn_tot) if (2 * tp_tot + fp_tot + fn_tot) > 0 else 0.0)
            for s in range(S):
                tp_l, fp_l, fn_l = tp_tot - rk["tp_s"][s], fp_tot - rk["fp_s"][s], fn_tot - rk["fn_s"][s]
                knn_loso_seeds[si, s] = 2 * tp_l / (2 * tp_l + fp_l + fn_l) if (2 * tp_l + fp_l + fn_l) > 0 else 0.0
        knn_micro_mean = float(np.mean(knn_micro_seeds))
        knn_loso_mean = knn_loso_seeds.mean(axis=0)

        for m in models:
            micros, macros, w20s, maes, pbs = [], [], [], [], []
            m_loso_seeds = np.zeros((len(SEEDS), S))
            for si, sd in enumerate(SEEDS):
                r = by_ms[(m, sd)]
                tp_tot, fp_tot, fn_tot = r["tp_s"].sum(), r["fp_s"].sum(), r["fn_s"].sum()
                micros.append(2 * tp_tot / (2 * tp_tot + fp_tot + fn_tot) if (2 * tp_tot + fp_tot + fn_tot) > 0 else 0.0)
                maes.append(r["mae"])
                pbs.append(r["pb"])

                act_vals = []
                for s in range(S):
                    tp, fp, fn = r["tp_s"][s], r["fp_s"][s], r["fn_s"][s]
                    if tp + fn > 0:
                        denom = 2 * tp + fp + fn
                        act_vals.append(2 * tp / denom if denom > 0 else 0.0)
                    tp_l, fp_l, fn_l = tp_tot - tp, fp_tot - fp, fn_tot - fn
                    m_loso_seeds[si, s] = 2 * tp_l / (2 * tp_l + fp_l + fn_l) if (2 * tp_l + fp_l + fn_l) > 0 else 0.0

                act_sorted = sorted(act_vals)
                macros.append(float(np.mean(act_sorted)) if act_sorted else np.nan)
                kw = max(1, math.ceil(0.2 * len(act_sorted))) if act_sorted else 0
                w20s.append(float(np.mean(act_sorted[:kw])) if kw > 0 else np.nan)

            micro_mean = float(np.mean(micros))
            macro_mean = float(np.nanmean(macros))
            w20_mean = float(np.nanmean(w20s))

            # WTL vs KNN on active sites
            act_mask = site_active_map["KNN"]
            n_act = int(act_mask.sum())
            f_m = site_f1_map[m][act_mask]
            f_k = site_f1_map["KNN"][act_mask]
            wins = int(np.sum(f_m > f_k + 1e-12))
            losses = int(np.sum(f_m < f_k - 1e-12))
            ties = n_act - wins - losses
            zero_f1 = int(np.sum(f_m <= 1e-12))

            # LOSO delta vs KNN
            full_delta = micro_mean - knn_micro_mean
            loso_deltas = m_loso_seeds.mean(axis=0) - knn_loso_mean
            flips = int(np.sum(np.sign(loso_deltas) != np.sign(full_delta))) if abs(full_delta) > 1e-9 else 0

            summary_rows.append({
                "cohort": cohort_name,
                "n_clients": S,
                "n_active": n_act,
                "threshold": th_name,
                "model": m,
                "MicroF1": round(micro_mean, 4),
                "MicroF1_std": round(float(np.std(micros, ddof=1)), 4),
                "MacroF1": round(macro_mean, 4),
                "Worst20F1": round(w20_mean, 4),
                "ZeroF1_active": zero_f1,
                "WTL_vs_KNN": f"{wins}/{ties}/{losses}",
                "delta_vs_KNN_pp": round(100.0 * full_delta, 2),
                "LOSO_delta_min_pp": round(100.0 * float(loso_deltas.min()), 2),
                "LOSO_delta_max_pp": round(100.0 * float(loso_deltas.max()), 2),
                "LOSO_rank_flips_vs_KNN": flips,
                "MAE": round(float(np.mean(maes)), 4),
                "PeakBias": round(float(np.nanmean(pbs)), 4),
            })
    return summary_rows, site_rows


def main():
    t_start = time.time()
    print("Loading LD2011_2014.txt directly...", flush=True)
    raw = pd.read_csv(RAW_TXT, sep=";", decimal=",", index_col=0, parse_dates=True, low_memory=False)
    df_h = raw.resample("1h", closed="right", label="left").mean()
    T_total = len(df_h)
    t_tr_end = int(T_total * 0.70)
    t_va_end = int(T_total * 0.80)

    tr_all = df_h.iloc[:t_tr_end]
    vf = ((tr_all.notna()) & (tr_all > 0)).mean(axis=0)
    st = tr_all.std(axis=0)
    cand = pd.DataFrame({"col": df_h.columns, "nz": vf.values, "std": st.values})
    cand = cand[cand["std"] > 1e-3].sort_values(by=["nz", "col"], ascending=[False, True])
    top60_cols = cand.head(60)["col"].tolist()
    assert top60_cols[:20] == LOCKED_20_CLIENTS, "Cohort A does not match LOCKED_20_CLIENTS!"

    cohorts = [
        ("Cohort_A_1_20", top60_cols[0:20]),
        ("Cohort_B_21_40", top60_cols[20:40]),
        ("Cohort_C_41_60", top60_cols[40:60]),
        ("Expanded_60_1_60", top60_cols[0:60]),
    ]

    all_ts = df_h.index.to_numpy()
    tr_tf = time_features_from_timestamps(all_ts[:t_tr_end])

    all_sum_rows, all_site_rows = [], []
    cohort_hpo_picked = {}

    for cohort_name, cols in cohorts:
        t_c = time.time()
        S = len(cols)
        print(f"\n================ P1-C Electricity Cohort: {cohort_name} (S={S}) ================", flush=True)
        arr = df_h[cols].to_numpy(dtype=np.float32)[:, :, None]  # (T, S, 1)
        tr_raw = arr[:t_tr_end]
        va_raw = arr[t_tr_end:t_va_end]
        te_raw = arr[t_va_end:]

        T_va = (va_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
        T_te = (te_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
        va_raw_al = va_raw[:T_va]
        te_raw_al = te_raw[:T_te]
        te_tf = time_features_from_timestamps(all_ts[t_va_end : t_va_end + T_te])

        tr_mean = np.nanmean(tr_raw, axis=0).astype(np.float32)
        tr_std = np.where(np.nanstd(tr_raw, axis=0) < 1e-6, 1.0, np.nanstd(tr_raw, axis=0)).astype(np.float32)
        mean_t, std_t = tr_mean[:, 0], tr_std[:, 0]

        tau_p90 = np.percentile(tr_raw[:, :, 0], 90, axis=0).astype(np.float32)
        tau_p95 = np.percentile(tr_raw[:, :, 0], 95, axis=0).astype(np.float32)
        z_p90 = ((tau_p90 - mean_t) / std_t).astype(np.float32)
        thresholds = {"P95": tau_p95, "P90": tau_p90}

        tr_norm = (tr_raw - tr_mean[None]) / tr_std[None]
        va_norm_al = (va_raw_al - tr_mean[None]) / tr_std[None]
        te_norm_al = (te_raw_al - tr_mean[None]) / tr_std[None]

        X_tr_win = make_windows(tr_norm, WINDOW_LEN)
        X_va_ori = make_windows(va_norm_al, WINDOW_LEN)
        tr_norm_2d = tr_norm[:, :, 0]
        y_true_2d = te_raw_al[:, :, 0]

        # Validation-only d_model selection in {32, 64, 128} for SAITS_Tuned on this cohort (seed=42)
        set_all_seeds(42)
        X_va_hpo = mcar(X_va_ori.copy(), 0.2)
        va_mask_hpo = np.isnan(X_va_hpo) & (~np.isnan(X_va_ori))
        best_dm, best_vmse = 32, float("inf")
        for dm in [32, 64, 128]:
            m_try = build_saits_plug(S, dm, 1e-3, 0.2, z_p90, False, False, False, 0.0, 42)
            m_try.fit({"X": X_tr_win}, {"X": X_va_hpo, "X_ori": X_va_ori})
            imp_va = m_try.impute({"X": X_va_hpo})
            vmse = float(np.mean((imp_va[va_mask_hpo] - X_va_ori[va_mask_hpo]) ** 2))
            if vmse < best_vmse:
                best_vmse, best_dm = vmse, dm
            del m_try
            torch.cuda.empty_cache()
        cohort_hpo_picked[cohort_name] = {"best_d_model": best_dm, "val_mse": round(best_vmse, 5)}
        print(f"  [{cohort_name}] val-only selected SAITS_Tuned d_model={best_dm} (val_mse={best_vmse:.5f})", flush=True)

        # Load exact saved masks for Cohort_A_1_20 so numbers reconcile 100% with main table; generate strict masks for B/C/60
        saved_mask_dir = DATA_DIR / "processed_electricity" / "masks"
        seed_records = []

        for seed in SEEDS:
            set_all_seeds(seed)
            X_va_mcar = mcar(X_va_ori.copy(), 0.2)
            val_set = {"X": X_va_mcar, "X_ori": X_va_ori}
            train_set = {"X": X_tr_win}

            mask_pair = []
            for L in [12, 24]:
                if cohort_name == "Cohort_A_1_20":
                    m2d = np.load(saved_mask_dir / f"R3_L{L}_seed{seed}.npz")["mask_2d"][:T_te]
                else:
                    m2d = gen_strict_r3_mask(T_te, S, L, seed * 1000 + S * 10 + L)
                mask_pair.append(m2d)

            def record_model(m_name, pred_fn):
                preds = []
                for m2d in mask_pair:
                    mr = te_raw_al[:, :, 0].copy()
                    mn = te_norm_al[:, :, 0].copy()
                    mr[m2d] = np.nan
                    mn[m2d] = np.nan
                    preds.append(pred_fn(mr, mn))
                for th_name, tvec in thresholds.items():
                    tp_s, fp_s, fn_s, mae, pb = eval_seed_per_station_counts(y_true_2d, preds, mask_pair, tvec)
                    seed_records.append({
                        "model": m_name, "seed": seed, "threshold": th_name,
                        "tp_s": tp_s, "fp_s": fp_s, "fn_s": fn_s, "mae": mae, "pb": pb,
                    })

            record_model("Linear", lambda mr, mn: impute_linear(mr, mean_t))
            record_model("LOCF", lambda mr, mn: impute_locf(mr, mean_t))
            record_model("KNN", lambda mr, mn: impute_knn_gpu(tr_norm_2d, mn, mean_t, std_t, S, k=5))
            hgbr = train_hgbr_models(tr_raw[:, :, 0], tr_tf, seed)
            record_model("HistGradientBoosting", lambda mr, mn: predict_hgbr(hgbr, mr, te_tf))

            for m_name, dm, dr, c1, c2, c3, alpha in [
                ("SAITS_Vanilla", 128, 0.1, False, False, False, 0.0),
                ("SAITS_Tuned", best_dm, 0.2, False, False, False, 0.0),
                ("SAITS_Tuned_+CS-PeakPlug", best_dm, 0.2, True, True, True, ALPHA_STAR),
            ]:
                m_obj = build_saits_plug(S, dm, 1e-3, dr, z_p90, c1, c2, c3, alpha, seed)
                m_obj.fit(train_set=train_set, val_set=val_set)

                def _dp(mr, mn, model_obj=m_obj):
                    imp = model_obj.impute({"X": make_windows(mn[:, :, None], WINDOW_LEN)}).reshape(T_te, S)
                    return imp * std_t[None, :] + mean_t[None, :]

                record_model(m_name, _dp)
                del m_obj
                torch.cuda.empty_cache()

        s_rows, st_rows = summarize_cohort_unified(cohort_name, cols, seed_records)
        all_sum_rows.extend(s_rows)
        all_site_rows.extend(st_rows)
        print(f"  [{cohort_name}] finished 3 seeds in {time.time() - t_c:.1f}s", flush=True)

    df_sum = pd.DataFrame(all_sum_rows)
    df_site = pd.DataFrame(all_site_rows)
    df_sum.to_csv(OUT_DIR / "20261226_p1c_electricity_cohorts_summary.csv", index=False)
    df_site.to_csv(OUT_DIR / "20261226_p1c_electricity_cohorts_site_f1.csv", index=False)

    meta = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cohorts": {name: cols for name, cols in cohorts},
        "cohort_val_hpo": cohort_hpo_picked,
        "runtime_sec": round(time.time() - t_start, 2),
    }
    with open(OUT_DIR / "20261226_p1c_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== P1-C: Electricity Multi-Cohort & 60-Client Generalization (P95) ===")
    print(df_sum[df_sum["threshold"] == "P95"][[
        "cohort", "model", "MicroF1", "MacroF1", "ZeroF1_active", "WTL_vs_KNN",
        "delta_vs_KNN_pp", "LOSO_delta_min_pp", "LOSO_delta_max_pp", "LOSO_rank_flips_vs_KNN"
    ]].to_string(index=False))
    print(f"\nP1-C finished in {meta['runtime_sec']}s")


if __name__ == "__main__":
    main()
