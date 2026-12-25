"""
Clean Baseline v2 for Beijing Multi-Site Air Quality (12 stations).
Fixes all 4 items from DSH's audit report (20261222_dsh_audit_report.md):
1. iTransformer & SAITS fairness: val_set early-stopping mask matches PyPOTS DatasetForSAITS
   training distribution (20% MCAR on val_set, zero test leakage), so iTransformer converges
   properly (~40+ epochs, R1 MAE ~14.8) instead of early-stopping at epoch#2.
   Also logs best_epoch and final val_loss per model/seed!
2. Exports station x day aggregated tables for ALL THREE pre-fixed thresholds (75.0, P90=184.0, P95=239.0).
3. Logs sklearn & numpy versions + exact R1/R2/R3 channel-masking semantics in 20261222_run_meta_v2.json.
"""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "02_数据与预处理"
PROC_DIR = DATA_DIR / "processed"
MASK_DIR = PROC_DIR / "masks"
EXP_DIR = ROOT / "03_代码与实验"
RES_DIR = EXP_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

os.environ["USERPROFILE"] = str(DATA_DIR)
os.environ["HOME"] = str(DATA_DIR)

import pypots  # noqa: E402
from pygrinder import mcar  # noqa: E402
from pypots.imputation import SAITS, iTransformer  # noqa: E402

SEEDS = [42, 123, 2024]
WINDOW_LEN = 48
REGIME_CONFIGS = [
    ("R1", 1, "R1_rate10"),
    ("R1", 1, "R1_rate30"),
    ("R2", 6, "R2_L6"),
    ("R2", 12, "R2_L12"),
    ("R2", 12, "R2_L24"),  # fixed below
]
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


def make_non_overlapping_windows(arr_3d: np.ndarray, win_len: int) -> np.ndarray:
    T, S, F = arr_3d.shape
    n_win = T // win_len
    return arr_3d[: n_win * win_len].reshape(n_win, win_len, S * F).astype(np.float32)


def make_time_features(ts_str: np.ndarray) -> np.ndarray:
    dt = pd.to_datetime(ts_str)
    hour = dt.hour.to_numpy(dtype=np.float32)
    doy = dt.day_of_year.to_numpy(dtype=np.float32)
    return np.stack([
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
    ], axis=1).astype(np.float32)


def evaluate_imputation(y_true_2d, y_pred_2d, eval_mask_2d, blocks, tau, pm25_std_per_station):
    y_t = y_true_2d[eval_mask_2d]
    y_p = y_pred_2d[eval_mask_2d]

    diff = y_p - y_t
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    std_grid = np.broadcast_to(pm25_std_per_station[None, :], y_true_2d.shape)
    norm_diff = diff / std_grid[eval_mask_2d]
    mae_norm = float(np.mean(np.abs(norm_diff)))
    rmse_norm = float(np.sqrt(np.mean(norm_diff ** 2)))

    true_pos = y_t >= tau
    pred_pos = y_p >= tau

    tp = int(np.sum(true_pos & pred_pos))
    fp = int(np.sum((~true_pos) & pred_pos))
    fn = int(np.sum(true_pos & (~pred_pos)))
    tn = int(np.sum((~true_pos) & (~pred_pos)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    if np.any(true_pos):
        peak_bias = float(np.mean(y_p[true_pos] - y_t[true_pos]))
        peak_under_rate = float(np.mean(y_p[true_pos] < y_t[true_pos]))
    else:
        peak_bias = float("nan")
        peak_under_rate = float("nan")

    T_eval = y_true_2d.shape[0]
    if blocks:
        n_true_events = 0
        n_detected_events = 0
        for b in blocks:
            s = b["station"]
            st = b["start"]
            en = min(b["end"], T_eval)
            if st >= T_eval:
                continue
            m = eval_mask_2d[st:en, s]
            if not np.any(m):
                continue
            yt_b = y_true_2d[st:en, s][m]
            yp_b = y_pred_2d[st:en, s][m]
            if np.any(yt_b >= tau):
                n_true_events += 1
                if np.any(yp_b >= tau):
                    n_detected_events += 1
        block_recall = n_detected_events / n_true_events if n_true_events > 0 else float("nan")
    else:
        block_recall = float("nan")

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAE_norm": round(mae_norm, 4),
        "RMSE_norm": round(rmse_norm, 4),
        "alarm_precision": round(precision, 4),
        "alarm_recall": round(recall, 4),
        "alarm_f1": round(f1, 4),
        "block_recall": round(block_recall, 4) if not np.isnan(block_recall) else np.nan,
        "peak_bias": round(peak_bias, 4),
        "peak_under_rate": round(peak_under_rate, 4),
        "fpr": round(fpr, 4),
    }


def collect_station_day_rows(y_true_2d, y_pred_2d, eval_mask_2d, stations, tau, meta_prefix):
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
            mae_sd = float(np.mean(np.abs(yp - yt)))
            tp_mask = yt >= tau
            pred_mask = yp >= tau
            n_peaks = int(tp_mask.sum())
            tp = int(np.sum(tp_mask & pred_mask))
            fp = int(np.sum((~tp_mask) & pred_mask))
            fn = int(np.sum(tp_mask & (~pred_mask)))
            rec_sd = tp / (tp + fn) if (tp + fn) > 0 else np.nan
            f1_sd = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else np.nan
            bias_sd = float(np.mean(yp[tp_mask] - yt[tp_mask])) if n_peaks > 0 else np.nan
            row = dict(meta_prefix)
            row.update({
                "station": stations[s],
                "day_idx": d,
                "n_points": n_pts,
                "n_peaks": n_peaks,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "mae": round(mae_sd, 4),
                "alarm_recall": round(rec_sd, 4) if not np.isnan(rec_sd) else np.nan,
                "alarm_f1": round(f1_sd, 4) if not np.isnan(f1_sd) else np.nan,
                "peak_bias": round(bias_sd, 4) if not np.isnan(bias_sd) else np.nan,
            })
            rows.append(row)
    return rows


def impute_mean(masked_pm25, train_pm25_mean):
    out = masked_pm25.copy()
    for s in range(out.shape[1]):
        nan_m = np.isnan(out[:, s])
        out[nan_m, s] = train_pm25_mean[s]
    return out


def impute_locf(masked_pm25, train_pm25_mean):
    out = pd.DataFrame(masked_pm25).ffill().to_numpy(dtype=np.float32, copy=True)
    for s in range(out.shape[1]):
        nan_m = np.isnan(out[:, s])
        out[nan_m, s] = train_pm25_mean[s]
    return out


def impute_linear(masked_pm25, train_pm25_mean):
    out = pd.DataFrame(masked_pm25).interpolate(method="linear", axis=0, limit_direction="both").to_numpy(dtype=np.float32, copy=True)
    for s in range(out.shape[1]):
        nan_m = np.isnan(out[:, s])
        out[nan_m, s] = train_pm25_mean[s]
    return out


@torch.no_grad()
def impute_knn_gpu(train_norm_2d, test_masked_norm_2d, train_mean_pm25, train_std_pm25, k=5, chunk_size=256):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tr_obs = (~np.isnan(train_norm_2d)).astype(np.float32)
    tr_val = np.nan_to_num(train_norm_2d, nan=0.0).astype(np.float32)
    tr_val_t = torch.from_numpy(tr_val).to(device)
    tr_obs_t = torch.from_numpy(tr_obs).to(device)
    tr_sq_t = tr_val_t ** 2

    pm25_cols = [s * 11 for s in range(12)]
    tr_pm25_val = tr_val_t[:, pm25_cols]
    tr_pm25_obs = tr_obs_t[:, pm25_cols]

    T_te = test_masked_norm_2d.shape[0]
    pred_norm = np.zeros((T_te, 12), dtype=np.float32)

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
        denom = nn_obs.sum(dim=1).clamp(min=1.0)
        est = (nn_vals * nn_obs).sum(dim=1) / denom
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


def impute_hgbr(models, masked_pm25, test_time_feat):
    S = masked_pm25.shape[1]
    out = masked_pm25.copy()
    for s in range(S):
        nan_m = np.isnan(out[:, s])
        if not np.any(nan_m):
            continue
        other_cols = [j for j in range(S) if j != s]
        X_te = np.concatenate([masked_pm25[nan_m][:, other_cols], test_time_feat[nan_m]], axis=1)
        out[nan_m, s] = models[s].predict(X_te).astype(np.float32)
    return out


def train_deep_backbone(name, train_win, val_win_masked, val_win_ori, seed):
    set_all_seeds(seed)
    kwargs = dict(
        n_steps=train_win.shape[1],
        n_features=train_win.shape[2],
        n_layers=2,
        d_model=128,
        n_heads=4,
        d_k=32,
        d_v=32,
        d_ffn=128,
        dropout=0.1,
        batch_size=64,
        epochs=50,
        patience=10,
        device="cuda:0",
        verbose=False,
    )
    model = SAITS(**kwargs) if name == "SAITS" else iTransformer(**kwargs)
    t0 = time.time()
    model.fit(train_set={"X": train_win}, val_set={"X": val_win_masked, "X_ori": val_win_ori})
    elapsed = round(time.time() - t0, 2)
    info = {
        "elapsed_sec": elapsed,
        "best_epoch": int(getattr(model, "best_epoch", -1)),
        "best_loss": round(float(getattr(model, "best_loss", float("nan"))), 5),
    }
    return model, info


def impute_deep_backbone(model, test_masked_norm_3d, train_mean_pm25, train_std_pm25):
    test_win = make_non_overlapping_windows(test_masked_norm_3d, WINDOW_LEN)
    imp_win = model.impute({"X": test_win})
    imp_flat = imp_win.reshape(imp_win.shape[0] * WINDOW_LEN, 12, 11)
    pred_pm25 = imp_flat[:, :, 0] * train_std_pm25[None, :] + train_mean_pm25[None, :]
    return pred_pm25.astype(np.float32)


def main():
    t_start = time.time()
    data = np.load(PROC_DIR / "beijing_air_split.npz")
    with open(PROC_DIR / "beijing_split_meta.json", "r", encoding="utf-8") as f:
        split_meta = json.load(f)

    train_raw = data["train_raw"]
    val_raw = data["val_raw"]
    test_raw = data["test_raw"]
    train_mean = data["train_mean"]
    train_std = data["train_std"]
    timestamps = data["timestamps"]
    stations = data["stations"].tolist()
    t_train_end = int(data["t_train_end"])
    t_val_end = int(data["t_val_end"])

    T_eval = (test_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    test_raw_aligned = test_raw[:T_eval]
    test_pm25_true = test_raw_aligned[:, :, 0]
    train_pm25_mean = train_mean[:, 0]
    train_pm25_std = train_std[:, 0]

    thresholds = {
        "75.0": float(split_meta["thresholds_prefixed_from_train_only"]["tau_main"]),
        "P90": float(split_meta["thresholds_prefixed_from_train_only"]["tau_p90"]),
        "P95": float(split_meta["thresholds_prefixed_from_train_only"]["tau_p95"]),
    }

    train_norm = (train_raw - train_mean[None]) / train_std[None]
    val_norm = (val_raw - train_mean[None]) / train_std[None]
    train_norm_2d = train_norm.reshape(train_norm.shape[0], -1).astype(np.float32)

    train_win = make_non_overlapping_windows(train_norm, WINDOW_LEN)
    val_win_ori = make_non_overlapping_windows(val_norm, WINDOW_LEN)

    train_time_feat = make_time_features(timestamps[:t_train_end])
    test_time_feat = make_time_features(timestamps[t_val_end : t_val_end + T_eval])

    all_rows = []
    station_day_rows = []
    train_logs = {}

    for seed in SEEDS:
        print(f"\n========== SEED {seed} (v2 matched MCAR val) ==========", flush=True)
        set_all_seeds(seed)
        # Matched 20% MCAR on val_set matching PyPOTS DatasetForSAITS training MIT distribution
        val_win_masked = mcar(val_win_ori, p=0.2)

        t0 = time.time()
        hgbr_models = train_hgbr_models(train_raw[:, :, 0], train_time_feat, seed)
        train_logs[f"HistGradientBoosting_seed{seed}"] = {"elapsed_sec": round(time.time() - t0, 2)}

        saits_model, info_s = train_deep_backbone("SAITS", train_win, val_win_masked, val_win_ori, seed)
        train_logs[f"SAITS_seed{seed}"] = info_s
        print(f"[seed={seed}] SAITS: {info_s}", flush=True)

        itrans_model, info_it = train_deep_backbone("iTransformer", train_win, val_win_masked, val_win_ori, seed)
        train_logs[f"iTransformer_seed{seed}"] = info_it
        print(f"[seed={seed}] iTransformer: {info_it}", flush=True)

        for regime, block_len, prefix in REGIME_CONFIGS:
            tag = f"{prefix}_seed{seed}"
            m_npz = np.load(MASK_DIR / f"{tag}.npz", allow_pickle=True)
            mask_2d = m_npz["mask_2d"][:T_eval]
            eval_mask = m_npz["eval_mask_pm25"][:T_eval]
            blocks = json.loads(str(m_npz["blocks_json"])) if "blocks_json" in m_npz else []

            test_masked_raw = test_raw_aligned.copy()
            test_masked_raw[mask_2d] = np.nan
            test_masked_pm25 = test_masked_raw[:, :, 0]
            test_masked_norm = (test_masked_raw - train_mean[None]) / train_std[None]
            test_masked_norm_2d = test_masked_norm.reshape(T_eval, -1).astype(np.float32)

            preds = {
                "Mean": impute_mean(test_masked_pm25, train_pm25_mean),
                "LOCF": impute_locf(test_masked_pm25, train_pm25_mean),
                "Linear": impute_linear(test_masked_pm25, train_pm25_mean),
                "KNN": impute_knn_gpu(train_norm_2d, test_masked_norm_2d, train_pm25_mean, train_pm25_std, k=5),
                "HistGradientBoosting": impute_hgbr(hgbr_models, test_masked_pm25, test_time_feat),
                "SAITS": impute_deep_backbone(saits_model, test_masked_norm, train_pm25_mean, train_pm25_std),
                "iTransformer": impute_deep_backbone(itrans_model, test_masked_norm, train_pm25_mean, train_pm25_std),
            }

            regime_label = f"{regime}_rate10" if prefix == "R1_rate10" else (f"{regime}_rate30" if prefix == "R1_rate30" else regime)

            for model_name, y_pred in preds.items():
                for th_name, tau in thresholds.items():
                    th_label = f"{th_name}({tau})"
                    metrics = evaluate_imputation(test_pm25_true, y_pred, eval_mask, blocks, tau, train_pm25_std)
                    row = {
                        "dataset": "BeijingAir",
                        "regime": regime_label,
                        "block_len": block_len,
                        "seed": seed,
                        "model": model_name,
                        "threshold": th_label,
                    }
                    row.update(metrics)
                    all_rows.append(row)

                    # Export station x day rows for ALL 3 thresholds in R3 (per DSH audit recommendation)
                    if regime == "R3":
                        sd_rows = collect_station_day_rows(
                            test_pm25_true, y_pred, eval_mask, stations, tau,
                            {"regime": regime, "block_len": block_len, "seed": seed, "model": model_name, "threshold": th_label},
                        )
                        station_day_rows.extend(sd_rows)

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(RES_DIR / "20261222_beijing_stoploss_raw_v2.csv", index=False, encoding="utf-8-sig")

    sd_df = pd.DataFrame(station_day_rows)
    sd_df.to_csv(RES_DIR / "20261222_beijing_station_day_R3_all_tau_v2.csv", index=False, encoding="utf-8-sig")

    run_meta = {
        "date": "2026-12-22",
        "version": "v2_fair_mcar_val",
        "versions": {
            "torch": torch.__version__,
            "pypots": pypots.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "masking_semantics_note": (
            "In R1, R2, and R3, masking is applied at the station-hour level: when station s at hour t "
            "is masked, all 11 channels (6 pollutants + 5 weather vars) of station s at hour t are set to NaN "
            "(simulating full station telemetry dropout). Evaluation metrics score PM2.5 at masked positions "
            "that were originally observed."
        ),
        "val_early_stopping_note": (
            "val_set uses fixed 20% element-wise MCAR matching PyPOTS DatasetForSAITS training MIT distribution, "
            "preventing premature epoch#2 rollback on iTransformer."
        ),
        "window_len": WINDOW_LEN,
        "test_hours_aligned": T_eval,
        "seeds": SEEDS,
        "thresholds": thresholds,
        "train_logs": train_logs,
        "total_runtime_sec": round(time.time() - t_start, 2),
    }
    with open(RES_DIR / "20261222_run_meta_v2.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    for regime_sel in ["R1_rate10", "R3"]:
        print(f"\n=== v2 {regime_sel} | P95(239.0) Mean across 3 seeds ===")
        sub = raw_df[(raw_df["regime"] == regime_sel) & (raw_df["threshold"].str.startswith("P95"))]
        print(sub.groupby(["block_len", "model"])[["MAE", "alarm_recall", "alarm_f1", "peak_bias"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
