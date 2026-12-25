"""
v4 Strict Protocol Experiment Suite:
  Part A: BeijingAir R3 Strict 5-7 Stations (masks_v4_strict_5_7) — Full 9 baselines +
          7-group CS-PeakPlug ablation (Vanilla, +C1, +C2, +C3, +C1+C2, +C1+C3, +C1+C2+C3)
          on SAITS & iTransformer + KNN k in {3, 5, 7, 10} sensitivity (3 seeds).
  Part B: Electricity Pure +C2 & Pure +C3 Ablations (SAITS default, SAITS_Tuned, iTransformer)
          across 3 seeds on existing 8-12 R3 masks (Electricity is unaffected by S=12 bug).
Exports raw CSVs, station_day CSVs (with tp/fp/fn/tn/n_peaks/peak_bias), and v4 metadata JSON
into 03_代码与实验/results_v4/ with zero hardcoded machine paths.
"""

import hashlib
import json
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
from metrics import compute_alert_metrics_from_arrays  # noqa: E402

configure_pypots_home()

import pypots  # noqa: E402
from pygrinder import mcar  # noqa: E402
from pypots.imputation import ImputeFormer, StemGNN  # noqa: E402
from pypots.optim import Adam  # noqa: E402
from cs_peak_plug import PlugSAITS, PlugiTransformer  # noqa: E402

RES_V4 = EXP_DIR / "results_v4"
RES_V4.mkdir(parents=True, exist_ok=True)
PLUG_PATH = EXP_DIR / "cs_peak_plug.py"

SEEDS = [42, 123, 2024]
BLOCK_LENS = [6, 12, 24]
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
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        np.sin(2 * np.pi * month / 12.0),
        np.cos(2 * np.pi * month / 12.0),
    ], axis=1).astype(np.float32)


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
                "station": str(stations[s]),
                "day_idx": d,
                "n_points": n_pts,
                "n_peaks": n_peaks,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "mae": round(float(np.mean(np.abs(yp - yt))), 4),
                "alarm_recall": round(rec, 4) if not np.isnan(rec) else np.nan,
                "alarm_f1": round(f1, 4) if not np.isnan(f1) else np.nan,
                "peak_bias": round(pb, 4) if not np.isnan(pb) else np.nan,
                "fpr": round(fpr, 4) if not np.isnan(fpr) else np.nan,
            })
            rows.append(row)
    return rows


def impute_mean(masked_pm25, train_pm25_mean):
    out = masked_pm25.copy()
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_pm25_mean[s]
    return out


def impute_locf(masked_pm25, train_pm25_mean):
    out = pd.DataFrame(masked_pm25).ffill().to_numpy(dtype=np.float32, copy=True)
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_pm25_mean[s]
    return out


def impute_linear(masked_pm25, train_pm25_mean):
    out = pd.DataFrame(masked_pm25).interpolate(method="linear", axis=0, limit_direction="both").to_numpy(dtype=np.float32, copy=True)
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_pm25_mean[s]
    return out


@torch.no_grad()
def impute_knn_gpu(train_norm_2d, test_masked_norm_2d, train_mean_pm25, train_std_pm25, S, F, k=5, chunk_size=256):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tr_obs = (~np.isnan(train_norm_2d)).astype(np.float32)
    tr_val = np.nan_to_num(train_norm_2d, nan=0.0).astype(np.float32)
    tr_val_t = torch.from_numpy(tr_val).to(device)
    tr_obs_t = torch.from_numpy(tr_obs).to(device)
    tr_sq_t = tr_val_t ** 2

    pm25_cols = [s * F for s in range(S)]
    tr_pm25_val = tr_val_t[:, pm25_cols]
    tr_pm25_obs = tr_obs_t[:, pm25_cols]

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
        nn_vals = tr_pm25_val[nn_idx]
        nn_obs = tr_pm25_obs[nn_idx]
        est = (nn_vals * nn_obs).sum(dim=1) / nn_obs.sum(dim=1).clamp(min=1.0)
        pred_norm[i0:i1] = est.cpu().numpy()

    pred_phys = pred_norm * train_std_pm25[None, :] + train_mean_pm25[None, :]
    out = test_masked_norm_2d[:, pm25_cols] * train_std_pm25[None, :] + train_mean_pm25[None, :]
    nan_m = np.isnan(out)
    out[nan_m] = pred_phys[nan_m]
    return out


def train_hgbr_models(train_pm25, train_time_feat, seed):
    S = train_pm25.shape[1]
    models = []
    for s in range(S):
        other_cols = [j for j in range(S) if j != s]
        y = train_pm25[:, s]
        valid = ~np.isnan(y)
        X = np.concatenate([train_pm25[valid][:, other_cols], train_time_feat[valid]], axis=1)
        reg = HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.08, random_state=seed + s)
        reg.fit(X, y[valid])
        models.append(reg)
    return models


def predict_hgbr(models, masked_pm25, test_time_feat):
    S = masked_pm25.shape[1]
    out = masked_pm25.copy()
    for s in range(S):
        other_cols = [j for j in range(S) if j != s]
        nan_m = np.isnan(out[:, s])
        if np.any(nan_m):
            X = np.concatenate([masked_pm25[nan_m][:, other_cols], test_time_feat[nan_m]], axis=1)
            out[nan_m, s] = models[s].predict(X).astype(np.float32)
    return out


def build_plug_model(backbone, d_base, S, F, d_model, lr, dropout, tau_p90_norm, use_c1, use_c2, use_c3, alpha, seed):
    set_all_seeds(seed)
    n_heads = 4 if d_model % 4 == 0 else 2
    d_k = d_model // n_heads
    cls = PlugSAITS if backbone == "SAITS" else PlugiTransformer
    return cls(
        n_steps=WINDOW_LEN, d_base=d_base, n_stations=S, n_feat_per_station=F,
        z_p90_per_station=tau_p90_norm, use_c1=use_c1, use_c2=use_c2, use_c3=use_c3,
        alpha=alpha, seed=seed,
        n_layers=2, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_k,
        d_ffn=d_model, dropout=dropout,
        batch_size=64, epochs=50, patience=10,
        optimizer=Adam(lr=lr), device="cuda:0", verbose=False,
    )


def eval_predictions_on_masks(
    dataset, model_name, seed, pred_fn, test_raw_al, test_norm_al,
    mean_t, std_t, stations, mask_dir, eval_key, thresholds_dict, raw_rows, sd_rows
):
    T_al, S, F = test_raw_al.shape
    y_true_2d = test_raw_al[:, :, 0]
    for L in BLOCK_LENS:
        m_npz = np.load(mask_dir / f"R3_L{L}_seed{seed}.npz")
        m2d = m_npz["mask_2d"][:T_al]
        eval_2d = m_npz[eval_key][:T_al]

        masked_raw = test_raw_al.copy()
        masked_norm = test_norm_al.copy()
        for f in range(F):
            masked_raw[:, :, f][m2d] = np.nan
            masked_norm[:, :, f][m2d] = np.nan

        y_pred_2d = pred_fn(masked_raw, masked_norm)

        for th_name, tau_vec in thresholds_dict.items():
            m = compute_alert_metrics_from_arrays(y_true_2d, y_pred_2d, eval_2d, tau_vec)
            raw_rows.append({
                "dataset": dataset, "regime": "R3", "block_len": L, "seed": seed,
                "model": model_name, "threshold": th_name,
                "MAE": round(m["MAE"], 4), "RMSE": round(m["RMSE"], 4),
                "alarm_precision": round(m["alarm_precision"], 4),
                "alarm_recall": round(m["alarm_recall"], 4),
                "alarm_f1": round(m["alarm_f1"], 4),
                "peak_bias": round(m["peak_bias"], 4) if not np.isnan(m["peak_bias"]) else np.nan,
                "peak_under_rate": round(m["peak_under_rate"], 4) if not np.isnan(m["peak_under_rate"]) else np.nan,
                "fpr": round(m["fpr"], 4),
                "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"], "n_peaks": m["n_peaks"],
            })
            sd_rows.extend(collect_station_day(
                y_true_2d, y_pred_2d, eval_2d, stations, tau_vec,
                {"dataset": dataset, "regime": "R3", "block_len": L, "seed": seed, "model": model_name, "threshold": th_name}
            ))


def run_part_a_beijing_strict57():
    print("\n================ PART A: BeijingAir Strict 5-7 R3 Full Suite ================")
    proc = DATA_DIR / "processed"
    mask_dir = proc / "masks_v4_strict_5_7"
    d = np.load(proc / "beijing_air_split.npz", allow_pickle=True)
    with open(proc / "beijing_split_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_raw = d["train_raw"].astype(np.float32)  # (T_tr, 12, 11)
    val_raw = d["val_raw"].astype(np.float32)
    test_raw = d["test_raw"].astype(np.float32)
    train_mean = d["train_mean"].astype(np.float32)  # (12, 11)
    train_std = d["train_std"].astype(np.float32)
    stations = [str(s) for s in d["stations"].tolist()]
    S, F = 12, 11

    train_norm = (train_raw - train_mean[None]) / train_std[None]
    val_norm = (val_raw - train_mean[None]) / train_std[None]
    test_norm = (test_raw - train_mean[None]) / train_std[None]

    T_te_al = (test_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    test_raw_al = test_raw[:T_te_al]
    test_norm_al = test_norm[:T_te_al]

    mean_pm25 = train_mean[:, 0]
    std_pm25 = train_std[:, 0]
    th_cfg = meta["thresholds_prefixed_from_train_only"]
    tau_75 = np.full(S, float(th_cfg["tau_main"]), dtype=np.float32)
    tau_p90 = np.full(S, float(th_cfg["tau_p90"]), dtype=np.float32)
    tau_p95 = np.full(S, float(th_cfg["tau_p95"]), dtype=np.float32)
    tau_p90_norm = ((tau_p90 - mean_pm25) / std_pm25).astype(np.float32)
    thresholds = {"75.0": tau_75, "P90": tau_p90, "P95": tau_p95}

    timestamps = d["timestamps"]
    t_train_end = int(d["t_train_end"])
    t_val_end = int(d["t_val_end"])
    tr_ts = time_features_from_timestamps(timestamps[:t_train_end])
    te_ts = time_features_from_timestamps(timestamps[t_val_end : t_val_end + T_te_al])

    X_train_win = make_windows(train_norm, WINDOW_LEN)
    X_val_ori = make_windows(val_norm, WINDOW_LEN)
    train_norm_2d = train_norm.reshape(train_norm.shape[0], S * F)

    raw_rows, sd_rows, knn_rows = [], [], []

    for seed in SEEDS:
        t0 = time.time()
        set_all_seeds(seed)
        X_val_mcar = mcar(X_val_ori.copy(), 0.2)
        val_set = {"X": X_val_mcar, "X_ori": X_val_ori}
        train_set = {"X": X_train_win}

        # 1. Non-deep baselines
        eval_predictions_on_masks("BeijingAir", "Mean", seed, lambda mr, mn: impute_mean(mr[:, :, 0], mean_pm25),
                                  test_raw_al, test_norm_al, mean_pm25, std_pm25, stations, mask_dir, "eval_2d", thresholds, raw_rows, sd_rows)
        eval_predictions_on_masks("BeijingAir", "LOCF", seed, lambda mr, mn: impute_locf(mr[:, :, 0], mean_pm25),
                                  test_raw_al, test_norm_al, mean_pm25, std_pm25, stations, mask_dir, "eval_2d", thresholds, raw_rows, sd_rows)
        eval_predictions_on_masks("BeijingAir", "Linear", seed, lambda mr, mn: impute_linear(mr[:, :, 0], mean_pm25),
                                  test_raw_al, test_norm_al, mean_pm25, std_pm25, stations, mask_dir, "eval_2d", thresholds, raw_rows, sd_rows)

        # KNN k in {3, 5, 7, 10} (k=5 goes into main raw/sd; all k go into knn_rows)
        for k in [3, 5, 7, 10]:
            k_name = "KNN" if k == 5 else f"KNN_k{k}"
            k_raw_tmp, k_sd_tmp = [], []
            eval_predictions_on_masks(
                "BeijingAir", k_name, seed,
                lambda mr, mn, kk=k: impute_knn_gpu(train_norm_2d, mn.reshape(T_te_al, S * F), mean_pm25, std_pm25, S, F, k=kk),
                test_raw_al, test_norm_al, mean_pm25, std_pm25, stations, mask_dir, "eval_2d",
                thresholds if k == 5 else {"P95": tau_p95},
                raw_rows if k == 5 else k_raw_tmp,
                sd_rows if k == 5 else k_sd_tmp,
            )
            if k == 5:
                for r in raw_rows:
                    if r["seed"] == seed and r["model"] == "KNN" and r["threshold"] == "P95":
                        knn_rows.append(dict(r, k=5))
            else:
                for r in k_raw_tmp:
                    knn_rows.append(dict(r, k=k))

        hgbr_models = train_hgbr_models(train_raw[:, :, 0], tr_ts, seed)
        eval_predictions_on_masks("BeijingAir", "HistGradientBoosting", seed,
                                  lambda mr, mn: predict_hgbr(hgbr_models, mr[:, :, 0], te_ts),
                                  test_raw_al, test_norm_al, mean_pm25, std_pm25, stations, mask_dir, "eval_2d", thresholds, raw_rows, sd_rows)

        def make_deep_pred_fn(model_obj):
            def _fn(mr, mn):
                X_win = make_windows(mn, WINDOW_LEN)
                imp = model_obj.impute({"X": X_win}).reshape(T_te_al, S, F)[:, :, 0]
                return imp * std_pm25[None, :] + mean_pm25[None, :]
            return _fn

        # 2. Dedicated spatio-temporal baselines (ImputeFormer, StemGNN)
        set_all_seeds(seed)
        impf = ImputeFormer(
            n_steps=WINDOW_LEN, n_features=S * F, n_layers=2,
            d_input_embed=32, d_learnable_embed=32, d_proj=32, d_ffn=64,
            n_temporal_heads=4, dropout=0.1,
            batch_size=16, epochs=50, patience=10,
            optimizer=Adam(lr=1e-3), device="cuda:0", saving_path=None, verbose=False,
        )
        impf.fit(train_set=train_set, val_set=val_set)
        eval_predictions_on_masks("BeijingAir", "ImputeFormer", seed, make_deep_pred_fn(impf),
                                  test_raw_al, test_norm_al, mean_pm25, std_pm25, stations, mask_dir, "eval_2d", thresholds, raw_rows, sd_rows)
        del impf
        torch.cuda.empty_cache()

        set_all_seeds(seed)
        stem = StemGNN(
            n_steps=WINDOW_LEN, n_features=S * F, n_layers=2, n_stacks=2,
            d_model=64, dropout=0.2, leaky_rate=0.2,
            batch_size=32, epochs=50, patience=10,
            optimizer=Adam(lr=1e-3), device="cuda:0", saving_path=None, verbose=False,
        )
        stem.fit(train_set=train_set, val_set=val_set)
        eval_predictions_on_masks("BeijingAir", "StemGNN", seed, make_deep_pred_fn(stem),
                                  test_raw_al, test_norm_al, mean_pm25, std_pm25, stations, mask_dir, "eval_2d", thresholds, raw_rows, sd_rows)
        del stem
        torch.cuda.empty_cache()

        # 3. 7-group CS-PeakPlug ablation on SAITS & iTransformer (including pure +C2 and pure +C3!)
        ablation_cfgs = [
            ("Vanilla", False, False, False, 0.0),
            ("+C1", True, False, False, 0.0),
            ("+C2", False, True, False, 0.0),
            ("+C3", False, False, True, ALPHA_STAR),
            ("+C1+C2", True, True, False, 0.0),
            ("+C1+C3", True, False, True, ALPHA_STAR),
            ("+C1+C2+C3", True, True, True, ALPHA_STAR),
        ]
        for bb in ["SAITS", "iTransformer"]:
            for suffix, c1, c2, c3, alpha in ablation_cfgs:
                m_obj = build_plug_model(bb, S * F, S, F, 128, 1e-3, 0.1, tau_p90_norm, c1, c2, c3, alpha, seed)
                m_obj.fit(train_set=train_set, val_set=val_set)
                eval_predictions_on_masks(
                    "BeijingAir", f"{bb}_{suffix}", seed, make_deep_pred_fn(m_obj),
                    test_raw_al, test_norm_al, mean_pm25, std_pm25, stations, mask_dir, "eval_2d", thresholds, raw_rows, sd_rows
                )
                del m_obj
                torch.cuda.empty_cache()

        print(f"  [BeijingAir strict 5-7 seed={seed}] all 21 models done in {time.time() - t0:.1f}s")

    pd.DataFrame(raw_rows).to_csv(RES_V4 / "20261224_v4_beijing_strict57_raw.csv", index=False)
    pd.DataFrame(sd_rows).to_csv(RES_V4 / "20261224_v4_beijing_strict57_station_day.csv", index=False)
    pd.DataFrame(knn_rows).to_csv(RES_V4 / "20261224_v4_beijing_knn_k_strict57.csv", index=False)
    return raw_rows


def run_part_b_electricity_pure_ablations():
    print("\n================ PART B: Electricity Pure +C2 & Pure +C3 Ablations ================")
    proc = DATA_DIR / "processed_electricity"
    mask_dir = proc / "masks"
    d = np.load(proc / "electricity_split.npz", allow_pickle=True)

    train_raw = d["train_raw"].astype(np.float32)  # (T_tr, 20, 1)
    val_raw = d["val_raw"].astype(np.float32)
    test_raw = d["test_raw"].astype(np.float32)
    train_mean = d["train_mean"].astype(np.float32)  # (20, 1)
    train_std = d["train_std"].astype(np.float32)
    stations = [str(s) for s in d["stations"].tolist()]
    S, F = 20, 1

    train_norm = (train_raw - train_mean[None]) / train_std[None]
    val_norm = (val_raw - train_mean[None]) / train_std[None]
    test_norm = (test_raw - train_mean[None]) / train_std[None]

    T_te_al = (test_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    test_raw_al = test_raw[:T_te_al]
    test_norm_al = test_norm[:T_te_al]

    mean_t = train_mean[:, 0]
    std_t = train_std[:, 0]
    tau_p90 = d["tau_p90"].astype(np.float32)
    tau_p95 = d["tau_p95"].astype(np.float32)
    tau_p90_norm = ((tau_p90 - mean_t) / std_t).astype(np.float32)
    thresholds = {"P90": tau_p90, "P95": tau_p95}

    X_train_win = make_windows(train_norm, WINDOW_LEN)
    X_val_ori = make_windows(val_norm, WINDOW_LEN)

    raw_rows, sd_rows = [], []
    pure_cfgs = [
        ("SAITS_+C2", "SAITS", 128, 1e-3, 0.1, False, True, False, 0.0),
        ("SAITS_+C3", "SAITS", 128, 1e-3, 0.1, False, False, True, ALPHA_STAR),
        ("SAITS_Tuned_+C2", "SAITS", 32, 1e-3, 0.2, False, True, False, 0.0),
        ("SAITS_Tuned_+C3", "SAITS", 32, 1e-3, 0.2, False, False, True, ALPHA_STAR),
        ("iTransformer_+C2", "iTransformer", 128, 1e-3, 0.1, False, True, False, 0.0),
        ("iTransformer_+C3", "iTransformer", 128, 1e-3, 0.1, False, False, True, ALPHA_STAR),
    ]

    for seed in SEEDS:
        t0 = time.time()
        set_all_seeds(seed)
        X_val_mcar = mcar(X_val_ori.copy(), 0.2)
        val_set = {"X": X_val_mcar, "X_ori": X_val_ori}
        train_set = {"X": X_train_win}

        for name, bb, dm, lr, dr, c1, c2, c3, alpha in pure_cfgs:
            m_obj = build_plug_model(bb, S * F, S, F, dm, lr, dr, tau_p90_norm, c1, c2, c3, alpha, seed)
            m_obj.fit(train_set=train_set, val_set=val_set)

            def _fn(mr, mn, model_obj=m_obj):
                X_win = make_windows(mn, WINDOW_LEN)
                imp = model_obj.impute({"X": X_win}).reshape(T_te_al, S, F)[:, :, 0]
                return imp * std_t[None, :] + mean_t[None, :]

            eval_predictions_on_masks(
                "Electricity", name, seed, _fn,
                test_raw_al, test_norm_al, mean_t, std_t, stations, mask_dir, "eval_mask", thresholds, raw_rows, sd_rows
            )
            del m_obj
            torch.cuda.empty_cache()

        print(f"  [Electricity pure C2/C3 seed={seed}] all 6 models done in {time.time() - t0:.1f}s")

    pd.DataFrame(raw_rows).to_csv(RES_V4 / "20261224_v4_electricity_pure_ablations_raw.csv", index=False)
    pd.DataFrame(sd_rows).to_csv(RES_V4 / "20261224_v4_electricity_pure_ablations_station_day.csv", index=False)
    return raw_rows


def main():
    t_start = time.time()
    plug_sha = hashlib.sha256(PLUG_PATH.read_bytes()).hexdigest()
    bj_rows = run_part_a_beijing_strict57()
    el_rows = run_part_b_electricity_pure_ablations()

    # Quick summary print (R3 P95 L in {12, 24}, 3-seed pooled Micro-F1 & peak-weighted PeakBias)
    from metrics import aggregate_pooled_from_raw

    bj_df = pd.DataFrame(bj_rows)
    bj_main = bj_df[(bj_df["block_len"].isin([12, 24])) & (bj_df["threshold"] == "P95")]
    print("\n=== BeijingAir Strict 5-7 R3 P95 L in {12, 24} (3-seed pooled) ===")
    print(aggregate_pooled_from_raw(bj_main).to_string(index=False))

    el_df = pd.DataFrame(el_rows)
    el_main = el_df[(el_df["block_len"].isin([12, 24])) & (el_df["threshold"] == "P95")]
    print("\n=== Electricity Pure +C2 / +C3 R3 P95 L in {12, 24} (3-seed pooled) ===")
    print(aggregate_pooled_from_raw(el_main).to_string(index=False))

    meta_out = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cs_peak_plug_sha256": plug_sha,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "pypots_version": pypots.__version__,
        "sklearn_version": sklearn.__version__,
        "seeds": SEEDS,
        "beijing_r3_mask_protocol": "v4_strict_5_7 (ceil(0.4*12)=5 to floor(0.6*12)=7)",
        "electricity_r3_mask_protocol": "8-12 (unchanged; floor(0.4*20)=8 to ceil(0.6*20)=12)",
        "total_runtime_sec": round(time.time() - t_start, 2),
    }
    with open(RES_V4 / "20261224_v4_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=2)
    print(f"\nTotal v4 runtime: {meta_out['total_runtime_sec']}s")


if __name__ == "__main__":
    main()
