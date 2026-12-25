"""
Validation Model-Selection Criterion Experiment (P0/P1 High-Value Addition):
Compares 4 validation selection criteria on a unified candidate model pool:
  1. Val_MCAR_MAE   (standard random point-missing MAE on val)
  2. Val_R3_MAE     (contiguous cross-site block-missing MAE on 5 fixed val_R3 masks)
  3. Val_R3_MicroF1 (pooled Micro-F1 on 5 fixed val_R3 masks)
  4. Val_R3_MacroF1 (active-site Macro-F1 on 5 fixed val_R3 masks)

Each criterion selects a model strictly on val_raw (ZERO test contact) per seed
for both P95 and P90 thresholds, then evaluates the selected model ONCE on the
locked strict test R3 masks (BeijingAir strict 5-7; Electricity 8-12).
Outputs to independent directory 03_代码与实验/results_v5_selection/.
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
from metrics import compute_alert_metrics_from_arrays  # noqa: E402

configure_pypots_home()

import pypots  # noqa: E402
from pygrinder import mcar  # noqa: E402
from pypots.optim import Adam  # noqa: E402
from cs_peak_plug import PlugSAITS, PlugiTransformer  # noqa: E402

OUT_DIR = EXP_DIR / "results_v5_selection"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLUG_PATH = EXP_DIR / "cs_peak_plug.py"

SEEDS = [42, 123, 2024]
WINDOW_LEN = 48
ALPHA_STAR = 0.1
N_VAL_MASKS = 5  # 5 fixed deterministic val_R3 masks to stabilize val Macro-F1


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
    """Strictly ceil(0.4*S)..floor(0.6*S) synchronous stations dropped (5-7 for S=12, 8-12 for S=20)."""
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


def impute_mean(masked_2d, train_mean):
    out = masked_2d.copy()
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_mean[s]
    return out


def impute_locf(masked_2d, train_mean):
    out = pd.DataFrame(masked_2d).ffill().to_numpy(dtype=np.float32, copy=True)
    for s in range(out.shape[1]):
        out[np.isnan(out[:, s]), s] = train_mean[s]
    return out


def impute_linear(masked_2d, train_mean):
    out = pd.DataFrame(masked_2d).interpolate(method="linear", axis=0, limit_direction="both").to_numpy(dtype=np.float32, copy=True)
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
        q_obs = torch.from_numpy((~np.isnan(q_raw)).astype(np.float32)).to(device)
        q_val = torch.from_numpy(np.nan_to_num(q_raw, nan=0.0).astype(np.float32)).to(device)
        q_sq = q_val ** 2

        overlap = q_obs @ tr_obs_t.T
        sq_dist = (q_sq @ tr_obs_t.T) + (q_obs @ tr_sq_t.T) - 2.0 * (q_val @ tr_val_t.T)
        mean_sq_dist = torch.where(overlap > 0, sq_dist / overlap.clamp(min=1.0), torch.tensor(1e9, device=device))

        _, nn_idx = torch.topk(mean_sq_dist, k=k, dim=1, largest=False)
        nn_vals = tr_tgt_val[nn_idx]
        nn_obs = tr_tgt_obs[nn_idx]
        est = (nn_vals * nn_obs).sum(dim=1) / nn_obs.sum(dim=1).clamp(min=1.0)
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


def eval_multi_mask_layer123(y_true_2d, pred_list, eval_mask_list, tau_vec):
    """
    Aggregate across a list of masks (e.g. L in {12, 24} or 5 val_R3 masks):
    Returns MAE, Micro-F1, Active-Site Macro-F1, Worst-20% F1, Peak-Weighted PeakBias.
    """
    S = y_true_2d.shape[1]
    tp_s = np.zeros(S, dtype=np.int64)
    fp_s = np.zeros(S, dtype=np.int64)
    fn_s = np.zeros(S, dtype=np.int64)
    abs_err_sum = 0.0
    n_pts = 0
    pb_err_sum = 0.0
    n_peaks_tot = 0

    for yp, em in zip(pred_list, eval_mask_list):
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

    # Active sites: TP_s + FN_s > 0
    act_f1s = []
    for s in range(S):
        if tp_s[s] + fn_s[s] > 0:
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


def run_dataset(dataset_name: str):
    print(f"\n================ Validation Model Selection: {dataset_name} ================", flush=True)
    if dataset_name == "BeijingAir":
        proc = DATA_DIR / "processed"
        d = np.load(proc / "beijing_air_split.npz", allow_pickle=True)
        with open(proc / "beijing_split_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        S, F = 12, 11
        th_cfg = meta["thresholds_prefixed_from_train_only"]
        tau_p90 = np.full(S, float(th_cfg["tau_p90"]), dtype=np.float32)
        tau_p95 = np.full(S, float(th_cfg["tau_p95"]), dtype=np.float32)
        mask_dir = proc / "masks_v4_strict_5_7"
        eval_key = "eval_2d"
        has_ts = True
    else:
        proc = DATA_DIR / "processed_electricity"
        d = np.load(proc / "electricity_split.npz", allow_pickle=True)
        S, F = 20, 1
        tau_p90 = d["tau_p90"].astype(np.float32)
        tau_p95 = d["tau_p95"].astype(np.float32)
        mask_dir = proc / "masks"
        eval_key = "eval_mask"
        has_ts = True

    train_raw = d["train_raw"].astype(np.float32)
    val_raw = d["val_raw"].astype(np.float32)
    test_raw = d["test_raw"].astype(np.float32)
    train_mean = d["train_mean"].astype(np.float32)
    train_std = d["train_std"].astype(np.float32)

    T_va = (val_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    T_te = (test_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    val_raw_al = val_raw[:T_va]
    test_raw_al = test_raw[:T_te]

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
    va_tf = time_features_from_timestamps(timestamps[t_tr_end : t_tr_end + T_va])
    te_tf = time_features_from_timestamps(timestamps[t_va_end : t_va_end + T_te])

    X_train_win = make_windows(train_norm, WINDOW_LEN)
    X_val_ori = make_windows(val_norm_al, WINDOW_LEN)
    train_norm_2d = train_norm.reshape(train_norm.shape[0], S * F)

    obs_val = ~np.isnan(val_raw_al[:, :, 0])
    # Pre-generate 5 fixed deterministic val_R3 masks (L in {12, 24} -> 10 mask evaluations per model)
    val_r3_masks, val_r3_evals = [], []
    for m_idx in range(N_VAL_MASKS):
        for L in [12, 24]:
            m2d = gen_strict_r3_mask(T_va, S, L, 70000 + m_idx * 100 + L)
            val_r3_masks.append(m2d)
            val_r3_evals.append(m2d & obs_val)

    # Fixed val MCAR(0.2) mask on target station-hour grid
    rng_mcar = np.random.default_rng(55555)
    val_mcar_m2d = rng_mcar.random((T_va, S)) < 0.20
    val_mcar_eval = val_mcar_m2d & obs_val

    cand_rows = []

    for seed in SEEDS:
        t0 = time.time()
        set_all_seeds(seed)
        X_val_mcar = mcar(X_val_ori.copy(), 0.2)
        val_set = {"X": X_val_mcar, "X_ori": X_val_ori}
        train_set = {"X": X_train_win}

        # Load locked strict test R3 masks for L in {12, 24}
        te_masks, te_evals = [], []
        for L in [12, 24]:
            npz = np.load(mask_dir / f"R3_L{L}_seed{seed}.npz")
            te_masks.append(npz["mask_2d"][:T_te])
            te_evals.append(npz[eval_key][:T_te])

        def eval_candidate(model_name: str, pred_fn):
            # 1. Val MCAR MAE
            mr_m = val_raw_al.copy()
            mn_m = val_norm_al.copy()
            for f in range(F):
                mr_m[:, :, f][val_mcar_m2d] = np.nan
                mn_m[:, :, f][val_mcar_m2d] = np.nan
            yp_mcar = pred_fn(mr_m, mn_m, "val")
            val_mcar_mae = float(np.mean(np.abs(yp_mcar[val_mcar_eval] - val_raw_al[:, :, 0][val_mcar_eval])))

            # 2. Val R3 (5 fixed masks x L in {12, 24})
            val_preds = []
            for m2d in val_r3_masks:
                mr = val_raw_al.copy()
                mn = val_norm_al.copy()
                for f in range(F):
                    mr[:, :, f][m2d] = np.nan
                    mn[:, :, f][m2d] = np.nan
                val_preds.append(pred_fn(mr, mn, "val"))

            # 3. Blind Test R3 (L in {12, 24})
            te_preds = []
            for m2d in te_masks:
                mr = test_raw_al.copy()
                mn = test_norm_al.copy()
                for f in range(F):
                    mr[:, :, f][m2d] = np.nan
                    mn[:, :, f][m2d] = np.nan
                te_preds.append(pred_fn(mr, mn, "test"))

            for th_name, tau_vec in thresholds.items():
                vm = eval_multi_mask_layer123(val_raw_al[:, :, 0], val_preds, val_r3_evals, tau_vec)
                tm = eval_multi_mask_layer123(test_raw_al[:, :, 0], te_preds, te_evals, tau_vec)
                cand_rows.append({
                    "dataset": dataset_name, "seed": seed, "threshold": th_name, "model": model_name,
                    "val_MCAR_MAE": round(val_mcar_mae, 4),
                    "val_R3_MAE": vm["MAE"], "val_R3_MicroF1": vm["MicroF1"], "val_R3_MacroF1": vm["MacroF1"],
                    "test_MAE": tm["MAE"], "test_MicroF1": tm["MicroF1"], "test_MacroF1": tm["MacroF1"],
                    "test_Worst20F1": tm["Worst20F1"], "test_PeakBias": tm["PeakBias"],
                })

        # Non-deep candidates
        eval_candidate("Mean", lambda mr, mn, sp: impute_mean(mr[:, :, 0], mean_t))
        eval_candidate("LOCF", lambda mr, mn, sp: impute_locf(mr[:, :, 0], mean_t))
        eval_candidate("Linear", lambda mr, mn, sp: impute_linear(mr[:, :, 0], mean_t))
        for k in [3, 5, 7, 10]:
            eval_candidate(
                f"KNN_k{k}",
                lambda mr, mn, sp, kk=k: impute_knn_gpu(train_norm_2d, mn.reshape(mn.shape[0], S * F), mean_t, std_t, S, F, k=kk),
            )
        hgbr = train_hgbr_models(train_raw[:, :, 0], tr_tf, seed)
        eval_candidate("HistGradientBoosting", lambda mr, mn, sp: predict_hgbr(hgbr, mr[:, :, 0], va_tf if sp == "val" else te_tf))

        # Deep candidates
        deep_cfgs = [
            ("SAITS_Vanilla", "SAITS", 128, 1e-3, 0.1, False, False, False, 0.0),
            ("SAITS_+C1", "SAITS", 128, 1e-3, 0.1, True, False, False, 0.0),
            ("SAITS_+C1+C2", "SAITS", 128, 1e-3, 0.1, True, True, False, 0.0),
            ("SAITS_+C1+C2+C3", "SAITS", 128, 1e-3, 0.1, True, True, True, ALPHA_STAR),
            ("iTransformer_Vanilla", "iTransformer", 128, 1e-3, 0.1, False, False, False, 0.0),
            ("iTransformer_+C1+C2+C3", "iTransformer", 128, 1e-3, 0.1, True, True, True, ALPHA_STAR),
        ]
        if dataset_name == "Electricity":
            deep_cfgs.extend([
                ("SAITS_Tuned", "SAITS", 32, 1e-3, 0.2, False, False, False, 0.0),
                ("SAITS_Tuned_+C1+C2+C3", "SAITS", 32, 1e-3, 0.2, True, True, True, ALPHA_STAR),
            ])

        for name, bb, dm, lr, dr, c1, c2, c3, alpha in deep_cfgs:
            m_obj = build_plug_model(bb, S * F, S, F, dm, lr, dr, z_p90, c1, c2, c3, alpha, seed)
            m_obj.fit(train_set=train_set, val_set=val_set)

            def _deep_pred(mr, mn, sp, model_obj=m_obj):
                T_cur = mn.shape[0]
                imp = model_obj.impute({"X": make_windows(mn, WINDOW_LEN)}).reshape(T_cur, S, F)[:, :, 0]
                return imp * std_t[None, :] + mean_t[None, :]

            eval_candidate(name, _deep_pred)
            del m_obj
            torch.cuda.empty_cache()

        print(f"  [{dataset_name} seed={seed}] evaluated {8 + len(deep_cfgs)} candidates in {time.time() - t0:.1f}s", flush=True)

    return cand_rows


def summarize_selections(df: pd.DataFrame) -> pd.DataFrame:
    criteria = [
        ("Val_MCAR_MAE", "val_MCAR_MAE", True),
        ("Val_R3_MAE", "val_R3_MAE", True),
        ("Val_R3_MicroF1", "val_R3_MicroF1", False),
        ("Val_R3_MacroF1", "val_R3_MacroF1", False),
        ("Oracle_Test_MicroF1", "test_MicroF1", False),
        ("Oracle_Test_MacroF1", "test_MacroF1", False),
    ]
    rows = []
    for (ds, th), grp in df.groupby(["dataset", "threshold"]):
        for crit_name, col, ascending in criteria:
            picked = []
            for seed, sg in grp.groupby("seed"):
                best = sg.sort_values([col, "model"], ascending=[ascending, True]).iloc[0]
                picked.append(best)
            pdf = pd.DataFrame(picked)
            models_chosen = ",".join(pdf["model"].tolist())
            rows.append({
                "dataset": ds,
                "threshold": th,
                "selection_criterion": crit_name,
                "selected_models_by_seed": models_chosen,
                "test_MAE_mean": round(float(pdf["test_MAE"].mean()), 4),
                "test_MicroF1_mean": round(float(pdf["test_MicroF1"].mean()), 4),
                "test_MacroF1_mean": round(float(pdf["test_MacroF1"].mean()), 4),
                "test_Worst20F1_mean": round(float(pdf["test_Worst20F1"].mean()), 4),
                "test_PeakBias_mean": round(float(pdf["test_PeakBias"].mean()), 4),
            })
    return pd.DataFrame(rows)


def main():
    t_start = time.time()
    all_rows = []
    all_rows.extend(run_dataset("BeijingAir"))
    all_rows.extend(run_dataset("Electricity"))

    cand_df = pd.DataFrame(all_rows)
    sum_df = summarize_selections(cand_df)

    cand_df.to_csv(OUT_DIR / "20261225_val_selection_candidates.csv", index=False)
    sum_df.to_csv(OUT_DIR / "20261225_val_selection_summary.csv", index=False)

    meta = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cs_peak_plug_sha256": hashlib.sha256(PLUG_PATH.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "pypots_version": pypots.__version__,
        "sklearn_version": sklearn.__version__,
        "seeds": SEEDS,
        "n_val_r3_masks_per_L": N_VAL_MASKS,
        "runtime_sec": round(time.time() - t_start, 2),
    }
    with open(OUT_DIR / "20261225_val_selection_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== Validation Model-Selection Summary (3-Seed Mean on Blind Test) ===")
    print(sum_df.to_string(index=False))
    print(f"\nDone in {meta['runtime_sec']}s")


if __name__ == "__main__":
    main()
