"""
7-Model Baseline v2 on Electricity (20 locked clients, per-station train-only P90/P95 thresholds).
Follows 01_文献与查新/20261222_方法线B重新预注册方案_v2_1.md strictly:
- Mean, LOCF, Linear, KNN (GPU exact), HistGradientBoosting, SAITS, iTransformer
- Same V1 MCAR(0.2) validation early-stopping protocol as BeijingAir v2
- Per-station thresholds (P90_s, P95_s) fitted ONLY on training split
- Exports raw CSV + station_day CSV (with tp, fp, fn, tn, fpr!) + meta JSON for DSH audit.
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
PROC_DIR = DATA_DIR / "processed_electricity"
MASK_DIR = PROC_DIR / "masks"
EXP_DIR = ROOT / "03_代码与实验"
RES_DIR = EXP_DIR / "results_electricity"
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


def evaluate_imputation_per_station_tau(
    y_true_2d: np.ndarray,
    y_pred_2d: np.ndarray,
    eval_mask_2d: np.ndarray,
    blocks: list,
    tau_per_station: np.ndarray,
    std_per_station: np.ndarray,
):
    tau_grid = np.broadcast_to(tau_per_station[None, :], y_true_2d.shape)
    std_grid = np.broadcast_to(std_per_station[None, :], y_true_2d.shape)

    y_t = y_true_2d[eval_mask_2d]
    y_p = y_pred_2d[eval_mask_2d]
    tau_m = tau_grid[eval_mask_2d]
    std_m = std_grid[eval_mask_2d]

    diff = y_p - y_t
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    norm_diff = diff / std_m
    mae_norm = float(np.mean(np.abs(norm_diff)))
    rmse_norm = float(np.sqrt(np.mean(norm_diff ** 2)))

    true_pos = y_t >= tau_m
    pred_pos = y_p >= tau_m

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
        peak_bias_norm = float(np.mean((y_p[true_pos] - y_t[true_pos]) / std_m[true_pos]))
        peak_under_rate = float(np.mean(y_p[true_pos] < y_t[true_pos]))
    else:
        peak_bias = float("nan")
        peak_bias_norm = float("nan")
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
            if np.any(yt_b >= tau_per_station[s]):
                n_true_events += 1
                if np.any(yp_b >= tau_per_station[s]):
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
        "peak_bias_norm": round(peak_bias_norm, 4),
        "peak_under_rate": round(peak_under_rate, 4),
        "fpr": round(fpr, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def collect_station_day_rows(y_true_2d, y_pred_2d, eval_mask_2d, stations, tau_per_station, meta_prefix):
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
            tau_s = float(tau_per_station[s])
            mae_sd = float(np.mean(np.abs(yp - yt)))
            tp_mask = yt >= tau_s
            pred_mask = yp >= tau_s
            n_peaks = int(tp_mask.sum())
            tp = int(np.sum(tp_mask & pred_mask))
            fp = int(np.sum((~tp_mask) & pred_mask))
            fn = int(np.sum(tp_mask & (~pred_mask)))
            tn = int(np.sum((~tp_mask) & (~pred_mask)))
            rec_sd = tp / (tp + fn) if (tp + fn) > 0 else np.nan
            f1_sd = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else np.nan
            fpr_sd = fp / (fp + tn) if (fp + tn) > 0 else np.nan
            bias_sd = float(np.mean(yp[tp_mask] - yt[tp_mask])) if n_peaks > 0 else np.nan
            row = dict(meta_prefix)
            row.update({
                "station": stations[s],
                "day_idx": d,
                "n_points": n_pts,
                "n_peaks": n_peaks,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "mae": round(mae_sd, 4),
                "alarm_recall": round(rec_sd, 4) if not np.isnan(rec_sd) else np.nan,
                "alarm_f1": round(f1_sd, 4) if not np.isnan(f1_sd) else np.nan,
                "peak_bias": round(bias_sd, 4) if not np.isnan(bias_sd) else np.nan,
                "fpr": round(fpr_sd, 4) if not np.isnan(fpr_sd) else np.nan,
            })
            rows.append(row)
    return rows


def impute_mean(masked_2d, train_mean_1d):
    out = masked_2d.copy()
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_mean_1d[s]
    return out


def impute_locf(masked_2d, train_mean_1d):
    out = pd.DataFrame(masked_2d).ffill().to_numpy(dtype=np.float32, copy=True)
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_mean_1d[s]
    return out


def impute_linear(masked_2d, train_mean_1d):
    out = pd.DataFrame(masked_2d).interpolate(method="linear", axis=0, limit_direction="both").to_numpy(dtype=np.float32, copy=True)
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_mean_1d[s]
    return out


@torch.no_grad()
def impute_knn_gpu(train_norm_2d, test_masked_norm_2d, train_mean_1d, train_std_1d, k=5, chunk_size=256):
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
        est = (nn_vals * nn_obs).sum(dim=1) / nn_obs.sum(dim=1).clamp(min=1.0)
        pred_norm[i0:i1] = est.cpu().numpy()

    pred_phys = pred_norm * train_std_1d[None, :] + train_mean_1d[None, :]
    out = test_masked_norm_2d * train_std_1d[None, :] + train_mean_1d[None, :]
    nan_m = np.isnan(out)
    out[nan_m] = pred_phys[nan_m]
    return out


def train_hgbr_models(train_2d, train_time_feat, seed):
    S = train_2d.shape[1]
    models = []
    for s in range(S):
        other_cols = [j for j in range(S) if j != s]
        y = train_2d[:, s]
        valid = ~np.isnan(y)
        X = np.concatenate([train_2d[valid][:, other_cols], train_time_feat[valid]], axis=1)
        reg = HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.08, random_state=seed + s)
        reg.fit(X, y[valid])
        models.append(reg)
    return models


def impute_hgbr(models, masked_2d, test_time_feat):
    S = masked_2d.shape[1]
    out = masked_2d.copy()
    for s in range(S):
        nan_m = np.isnan(out[:, s])
        if not np.any(nan_m):
            continue
        other_cols = [j for j in range(S) if j != s]
        X_te = np.concatenate([masked_2d[nan_m][:, other_cols], test_time_feat[nan_m]], axis=1)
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
    return model, {
        "elapsed_sec": round(time.time() - t0, 2),
        "best_epoch": int(getattr(model, "best_epoch", -1)),
        "best_loss": round(float(getattr(model, "best_loss", float("nan"))), 5),
    }


def impute_deep_backbone(model, test_masked_norm_3d, train_mean_1d, train_std_1d):
    test_win = make_non_overlapping_windows(test_masked_norm_3d, WINDOW_LEN)
    imp_win = model.impute({"X": test_win})
    S = len(train_mean_1d)
    imp_2d = imp_win.reshape(-1, S)
    return (imp_2d * train_std_1d[None, :] + train_mean_1d[None, :]).astype(np.float32)


def main():
    t_start = time.time()
    data = np.load(PROC_DIR / "electricity_split.npz", allow_pickle=True)
    train_raw = data["train_raw"]  # (24544, 20, 1)
    val_raw = data["val_raw"]      # (3507, 20, 1)
    test_raw = data["test_raw"]    # (7013, 20, 1)
    train_mean = data["train_mean"]  # (20, 1)
    train_std = data["train_std"]    # (20, 1)
    tau_p90 = data["tau_p90"]        # (20,)
    tau_p95 = data["tau_p95"]        # (20,)
    timestamps = data["timestamps"]
    stations = data["stations"].tolist()
    t_train_end = int(data["t_train_end"])
    t_val_end = int(data["t_val_end"])

    T_eval = (test_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    test_raw_aligned = test_raw[:T_eval]
    test_true_2d = test_raw_aligned[:, :, 0]
    train_mean_1d = train_mean[:, 0]
    train_std_1d = train_std[:, 0]

    thresholds = {"P90": tau_p90, "P95": tau_p95}

    train_norm = (train_raw - train_mean[None]) / train_std[None]
    val_norm = (val_raw - train_mean[None]) / train_std[None]
    train_norm_2d = train_norm[:, :, 0].astype(np.float32)

    train_win = make_non_overlapping_windows(train_norm, WINDOW_LEN)
    val_win_ori = make_non_overlapping_windows(val_norm, WINDOW_LEN)

    train_time_feat = make_time_features(timestamps[:t_train_end])
    test_time_feat = make_time_features(timestamps[t_val_end : t_val_end + T_eval])

    all_rows = []
    station_day_rows = []
    train_logs = {}

    for seed in SEEDS:
        print(f"\n========== ELECTRICITY SEED {seed} ==========", flush=True)
        set_all_seeds(seed)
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
            eval_mask = m_npz["eval_mask"][:T_eval]
            blocks = json.loads(str(m_npz["blocks_json"])) if "blocks_json" in m_npz else []

            test_masked_raw = test_raw_aligned.copy()
            test_masked_raw[mask_2d] = np.nan
            test_masked_2d = test_masked_raw[:, :, 0]
            test_masked_norm = (test_masked_raw - train_mean[None]) / train_std[None]
            test_masked_norm_2d = test_masked_norm[:, :, 0].astype(np.float32)

            preds = {
                "Mean": impute_mean(test_masked_2d, train_mean_1d),
                "LOCF": impute_locf(test_masked_2d, train_mean_1d),
                "Linear": impute_linear(test_masked_2d, train_mean_1d),
                "KNN": impute_knn_gpu(train_norm_2d, test_masked_norm_2d, train_mean_1d, train_std_1d, k=5),
                "HistGradientBoosting": impute_hgbr(hgbr_models, test_masked_2d, test_time_feat),
                "SAITS": impute_deep_backbone(saits_model, test_masked_norm, train_mean_1d, train_std_1d),
                "iTransformer": impute_deep_backbone(itrans_model, test_masked_norm, train_mean_1d, train_std_1d),
            }

            regime_label = f"{regime}_rate10" if prefix == "R1_rate10" else (f"{regime}_rate30" if prefix == "R1_rate30" else regime)

            for model_name, y_pred in preds.items():
                for th_name, tau_vec in thresholds.items():
                    metrics = evaluate_imputation_per_station_tau(
                        test_true_2d, y_pred, eval_mask, blocks, tau_vec, train_std_1d
                    )
                    row = {
                        "dataset": "Electricity",
                        "regime": regime_label,
                        "block_len": block_len,
                        "seed": seed,
                        "model": model_name,
                        "threshold": f"{th_name}(per_station)",
                    }
                    row.update(metrics)
                    all_rows.append(row)

                    if regime == "R3":
                        sd_rows = collect_station_day_rows(
                            test_true_2d, y_pred, eval_mask, stations, tau_vec,
                            {"dataset": "Electricity", "regime": regime, "block_len": block_len,
                             "seed": seed, "model": model_name, "threshold": th_name},
                        )
                        station_day_rows.extend(sd_rows)

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(RES_DIR / "20261222_electricity_baseline_raw_v2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(station_day_rows).to_csv(RES_DIR / "20261222_electricity_station_day_R3_v2.csv", index=False, encoding="utf-8-sig")

    run_meta = {
        "date": "2026-12-22",
        "dataset": "Electricity",
        "version": "v2_fair_mcar_val_per_station_tau",
        "versions": {
            "torch": torch.__version__, "pypots": pypots.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        },
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "window_len": WINDOW_LEN,
        "test_hours_aligned": T_eval,
        "seeds": SEEDS,
        "train_logs": train_logs,
        "total_runtime_sec": round(time.time() - t_start, 2),
    }
    with open(RES_DIR / "20261222_electricity_run_meta_v2.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    print("\n=== Electricity R3 | P95(per_station) Pooled L in {12, 24} (3-seed mean) ===")
    r3_p95 = raw_df[(raw_df["regime"] == "R3") & (raw_df["block_len"].isin([12, 24])) & (raw_df["threshold"].str.startswith("P95"))]
    rows_pool = []
    for model_name, grp in r3_p95.groupby("model"):
        f1s = []
        for s_val, sg in grp.groupby("seed"):
            tp, fp, fn = sg["tp"].sum(), sg["fp"].sum(), sg["fn"].sum()
            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
        rows_pool.append({
            "model": model_name,
            "pooled_P95_F1_mean": round(float(np.mean(f1s)), 4),
            "MAE_mean": round(float(grp["MAE"].mean()), 4),
            "MAE_norm_mean": round(float(grp["MAE_norm"].mean()), 4),
            "peak_bias_mean": round(float(grp["peak_bias"].mean()), 4),
            "fpr_mean": round(float(grp["fpr"].mean()), 4),
        })
    print(pd.DataFrame(rows_pool).sort_values("pooled_P95_F1_mean", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
