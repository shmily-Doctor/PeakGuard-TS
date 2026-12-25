"""
Fairness Pack (2026-12-24):
1. Electricity validation-only HPO (strictly by val MCAR(0.2) MSE, seed=42, ZERO test contact) for:
   - ImputeFormer (8 configs: d in {16, 32} x lr in {3e-4, 1e-3} x dropout in {0.1, 0.2})
   - StemGNN (6 configs: d_model in {16, 32, 64} x lr in {3e-4, 1e-3})
   - iTransformer (12 configs: d_model in {32, 64, 128} x lr in {3e-4, 1e-3} x dropout in {0.1, 0.2})
   Then evaluates the val-optimal ImputeFormer_Tuned, StemGNN_Tuned, iTransformer_Tuned,
   and iTransformer_Tuned_+CS-PeakPlug (alpha=0.1) across all 3 seeds {42, 123, 2024} on R1/R2/R3.
2. KNN k in {3, 5, 7, 10} validation-only selection (on val_R3) & test sensitivity on BOTH
   BeijingAir and Electricity (3 seeds).
Outputs to 03_代码与实验/results_fairness_pack/ for DSH independent audit.
"""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "02_数据与预处理"
EXP_DIR = ROOT / "03_代码与实验"
OUT_DIR = EXP_DIR / "results_fairness_pack"
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["USERPROFILE"] = str(DATA_DIR)
os.environ["HOME"] = str(DATA_DIR)

from pygrinder import mcar  # noqa: E402
from pypots.imputation import ImputeFormer, StemGNN, iTransformer  # noqa: E402
from pypots.optim import Adam  # noqa: E402
from cs_peak_plug import PlugiTransformer  # noqa: E402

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


def make_windows(arr_3d: np.ndarray, win_len: int = 48) -> np.ndarray:
    n_win = arr_3d.shape[0] // win_len
    return arr_3d[: n_win * win_len].reshape(n_win, win_len, -1).astype(np.float32)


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

    return {
        "MAE": round(mae, 4), "RMSE": round(rmse, 4),
        "MAE_norm": round(mae_norm, 4), "RMSE_norm": round(rmse_norm, 4),
        "alarm_precision": round(prec, 4), "alarm_recall": round(rec, 4), "alarm_f1": round(f1, 4),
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
            pb = float(np.mean(yp[t_pos] - yt[t_pos])) if n_peaks > 0 else np.nan
            row = dict(meta_prefix)
            row.update({
                "station": stations[s], "day_idx": d,
                "n_points": n_pts, "n_peaks": n_peaks,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "mae": round(float(np.mean(np.abs(yp - yt))), 4),
                "peak_bias": round(pb, 4) if not np.isnan(pb) else np.nan,
            })
            rows.append(row)
    return rows


@torch.no_grad()
def impute_knn_gpu_generic(train_norm_2d, test_masked_norm_2d, train_mean_1d, train_std_1d, S, F, k=5, chunk_size=256):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tr_obs_t = torch.from_numpy((~np.isnan(train_norm_2d)).astype(np.float32)).to(device)
    tr_val_t = torch.from_numpy(np.nan_to_num(train_norm_2d, nan=0.0).astype(np.float32)).to(device)
    tr_sq_t = tr_val_t ** 2
    target_cols = [s * F for s in range(S)]
    tr_t_val = tr_val_t[:, target_cols]
    tr_t_obs = tr_obs_t[:, target_cols]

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
        nn_vals = tr_t_val[nn_idx]
        nn_obs = tr_t_obs[nn_idx]
        pred_norm[i0:i1] = ((nn_vals * nn_obs).sum(dim=1) / nn_obs.sum(dim=1).clamp(min=1.0)).cpu().numpy()

    pred_phys = pred_norm * train_std_1d[None, :] + train_mean_1d[None, :]
    out = test_masked_norm_2d[:, target_cols] * train_std_1d[None, :] + train_mean_1d[None, :]
    nan_m = np.isnan(out)
    out[nan_m] = pred_phys[nan_m]
    return out


def gen_val_r3_mask(T_val: int, S: int, L: int, seed: int):
    rng = np.random.default_rng(seed * 9000 + L)
    mask_2d = np.zeros((T_val, S), dtype=bool)
    stride = L + 1
    n_slots = T_val // stride
    n_windows = min(int(round((0.20 * T_val * S) / (L * (S * 0.5)))), n_slots)
    chosen = np.sort(rng.choice(n_slots, size=n_windows, replace=False))
    min_k, max_k = max(1, int(round(S * 0.4))), min(S, int(round(S * 0.6)))
    for slot in chosen:
        st, en = int(slot * stride), min(int(slot * stride) + L, T_val)
        sts = np.sort(rng.choice(S, size=int(rng.integers(min_k, max_k + 1)), replace=False))
        mask_2d[st:en, sts] = True
    return mask_2d


def main():
    t0 = time.time()

    # ========== PART 1: Electricity Validation-Only HPO for ImputeFormer, StemGNN, iTransformer ========== #
    el = np.load(DATA_DIR / "processed_electricity" / "electricity_split.npz", allow_pickle=True)
    el_tr_raw, el_va_raw, el_te_raw = el["train_raw"], el["val_raw"], el["test_raw"]
    el_mean, el_std = el["train_mean"], el["train_std"]
    el_stations = el["stations"].tolist()
    el_tau_p90, el_tau_p95 = el["tau_p90"].astype(np.float32), el["tau_p95"].astype(np.float32)
    el_thresholds = {"P90": el_tau_p90, "P95": el_tau_p95}
    el_T_eval = (el_te_raw.shape[0] // WINDOW_LEN) * WINDOW_LEN
    el_te_aligned = el_te_raw[:el_T_eval]
    el_tr_norm = (el_tr_raw - el_mean[None]) / el_std[None]
    el_va_norm = (el_va_raw - el_mean[None]) / el_std[None]
    el_tr_win = make_windows(el_tr_norm, WINDOW_LEN)
    el_va_win = make_windows(el_va_norm, WINDOW_LEN)
    z_p90_el = ((el_tau_p90 - el_mean[:, 0]) / el_std[:, 0]).astype(np.float32)

    set_all_seeds(42)
    el_vm42 = mcar(el_va_win, p=0.2)

    hpo_rows = []
    print("=== Electricity HPO: ImputeFormer (8 configs) ===", flush=True)
    for dm in [16, 32]:
        for lr in [3e-4, 1e-3]:
            for dp in [0.1, 0.2]:
                set_all_seeds(42)
                ts = time.time()
                m = ImputeFormer(
                    n_steps=48, n_features=20, n_layers=2,
                    d_input_embed=dm, d_learnable_embed=dm, d_proj=dm, d_ffn=dm * 2,
                    n_temporal_heads=4, dropout=dp, batch_size=32, epochs=50, patience=10,
                    optimizer=Adam(lr=lr), device="cuda:0", verbose=False,
                )
                m.fit({"X": el_tr_win}, {"X": el_vm42, "X_ori": el_va_win})
                hpo_rows.append({"model": "ImputeFormer", "d_model": dm, "lr": lr, "dropout": dp,
                                 "best_epoch": int(m.best_epoch), "val_mse": round(float(m.best_loss), 5),
                                 "elapsed_sec": round(time.time() - ts, 2)})

    print("=== Electricity HPO: StemGNN (6 configs) ===", flush=True)
    for dm in [16, 32, 64]:
        for lr in [3e-4, 1e-3]:
            set_all_seeds(42)
            ts = time.time()
            m = StemGNN(
                n_steps=48, n_features=20, n_layers=2, n_stacks=2, d_model=dm,
                dropout=0.2, leaky_rate=0.2, batch_size=32, epochs=50, patience=10,
                optimizer=Adam(lr=lr), device="cuda:0", verbose=False,
            )
            m.fit({"X": el_tr_win}, {"X": el_vm42, "X_ori": el_va_win})
            hpo_rows.append({"model": "StemGNN", "d_model": dm, "lr": lr, "dropout": 0.2,
                             "best_epoch": int(m.best_epoch), "val_mse": round(float(m.best_loss), 5),
                             "elapsed_sec": round(time.time() - ts, 2)})

    print("=== Electricity HPO: iTransformer (12 configs) ===", flush=True)
    for dm in [32, 64, 128]:
        for lr in [3e-4, 1e-3]:
            for dp in [0.1, 0.2]:
                set_all_seeds(42)
                ts = time.time()
                m = iTransformer(
                    n_steps=48, n_features=20, n_layers=2,
                    d_model=dm, n_heads=4, d_k=dm // 4, d_v=dm // 4, d_ffn=dm,
                    dropout=dp, batch_size=64, epochs=50, patience=10,
                    optimizer=Adam(lr=lr), device="cuda:0", verbose=False,
                )
                m.fit({"X": el_tr_win}, {"X": el_vm42, "X_ori": el_va_win})
                hpo_rows.append({"model": "iTransformer", "d_model": dm, "lr": lr, "dropout": dp,
                                 "best_epoch": int(m.best_epoch), "val_mse": round(float(m.best_loss), 5),
                                 "elapsed_sec": round(time.time() - ts, 2)})

    hpo_df = pd.DataFrame(hpo_rows)
    hpo_df.to_csv(OUT_DIR / "20261224_fairness_hpo_grid.csv", index=False, encoding="utf-8-sig")

    best_cfgs = {}
    for m_name in ["ImputeFormer", "StemGNN", "iTransformer"]:
        best_cfgs[m_name] = hpo_df[hpo_df["model"] == m_name].sort_values("val_mse").iloc[0].to_dict()
        print(f"  >>> Best Electricity {m_name}: {best_cfgs[m_name]}", flush=True)

    # Evaluate val-optimal models across all 3 seeds on Electricity
    el_mask_dir = DATA_DIR / "processed_electricity" / "masks"
    el_masks = {}
    for seed in SEEDS:
        for reg, bl, pref in REGIME_CONFIGS:
            npz = np.load(el_mask_dir / f"{pref}_seed{seed}.npz", allow_pickle=True)
            el_masks[(seed, pref)] = (npz["mask_2d"][:el_T_eval], npz["eval_mask"][:el_T_eval],
                                      json.loads(str(npz["blocks_json"])) if "blocks_json" in npz else [])

    raw_rows, sd_rows = [], []

    def eval_el(model_obj, label, seed):
        for reg, bl, pref in REGIME_CONFIGS:
            m2d, ev, blocks = el_masks[(seed, pref)]
            tm = el_te_aligned.copy(); tm[m2d] = np.nan
            tmn = (tm - el_mean[None]) / el_std[None]
            imp = model_obj.impute({"X": make_windows(tmn, 48)}).reshape(el_T_eval, 20)
            yp = imp * el_std[None, :, 0] + el_mean[None, :, 0]
            reg_lbl = f"{reg}_rate10" if pref == "R1_rate10" else (f"{reg}_rate30" if pref == "R1_rate30" else reg)
            for th_name, tvec in el_thresholds.items():
                met = evaluate_metrics(el_te_aligned[:, :, 0], yp, ev, blocks, tvec, el_std[:, 0])
                row = {"dataset": "Electricity", "regime": reg_lbl, "block_len": bl, "seed": seed, "model": label, "threshold": th_name}
                row.update(met)
                raw_rows.append(row)
                if reg == "R3":
                    sd_rows.extend(collect_station_day(
                        el_te_aligned[:, :, 0], yp, ev, el_stations, tvec,
                        {"dataset": "Electricity", "regime": reg, "block_len": bl, "seed": seed, "model": label, "threshold": th_name},
                    ))

    for seed in SEEDS:
        set_all_seeds(seed)
        vm = mcar(el_va_win, p=0.2)

        # ImputeFormer_Tuned
        c = best_cfgs["ImputeFormer"]
        set_all_seeds(seed)
        m_if = ImputeFormer(
            n_steps=48, n_features=20, n_layers=2,
            d_input_embed=int(c["d_model"]), d_learnable_embed=int(c["d_model"]),
            d_proj=int(c["d_model"]), d_ffn=int(c["d_model"]) * 2,
            n_temporal_heads=4, dropout=float(c["dropout"]), batch_size=32, epochs=50, patience=10,
            optimizer=Adam(lr=float(c["lr"])), device="cuda:0", verbose=False,
        )
        m_if.fit({"X": el_tr_win}, {"X": vm, "X_ori": el_va_win})
        eval_el(m_if, "ImputeFormer_Tuned", seed)

        # StemGNN_Tuned
        c = best_cfgs["StemGNN"]
        set_all_seeds(seed)
        m_sg = StemGNN(
            n_steps=48, n_features=20, n_layers=2, n_stacks=2, d_model=int(c["d_model"]),
            dropout=float(c["dropout"]), leaky_rate=0.2, batch_size=32, epochs=50, patience=10,
            optimizer=Adam(lr=float(c["lr"])), device="cuda:0", verbose=False,
        )
        m_sg.fit({"X": el_tr_win}, {"X": vm, "X_ori": el_va_win})
        eval_el(m_sg, "StemGNN_Tuned", seed)

        # iTransformer_Tuned & iTransformer_Tuned_+CS-PeakPlug
        c = best_cfgs["iTransformer"]
        dm, lr, dp = int(c["d_model"]), float(c["lr"]), float(c["dropout"])
        set_all_seeds(seed)
        m_it = PlugiTransformer(
            n_steps=48, d_base=20, n_stations=20, n_feat_per_station=1,
            z_p90_per_station=z_p90_el, use_c1=False, use_c2=False, use_c3=False, seed=seed,
            n_layers=2, d_model=dm, n_heads=4, d_k=dm // 4, d_v=dm // 4, d_ffn=dm,
            dropout=dp, batch_size=64, epochs=50, patience=10,
            optimizer=Adam(lr=lr), device="cuda:0", verbose=False,
        )
        m_it.fit({"X": el_tr_win}, {"X": vm, "X_ori": el_va_win})
        eval_el(m_it, "iTransformer_Tuned", seed)

        set_all_seeds(seed)
        m_itp = PlugiTransformer(
            n_steps=48, d_base=20, n_stations=20, n_feat_per_station=1,
            z_p90_per_station=z_p90_el, use_c1=True, use_c2=True, use_c3=True, alpha=0.1, seed=seed,
            n_layers=2, d_model=dm, n_heads=4, d_k=dm // 4, d_v=dm // 4, d_ffn=dm,
            dropout=dp, batch_size=64, epochs=50, patience=10,
            optimizer=Adam(lr=lr), device="cuda:0", verbose=False,
        )
        m_itp.fit({"X": el_tr_win}, {"X": vm, "X_ori": el_va_win})
        eval_el(m_itp, "iTransformer_Tuned_+CS-PeakPlug", seed)
        print(f"  [Electricity seed={seed}] evaluated all 4 tuned models", flush=True)

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(OUT_DIR / "20261224_fairness_models_raw.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sd_rows).to_csv(OUT_DIR / "20261224_fairness_models_station_day_R3.csv", index=False, encoding="utf-8-sig")

    # ========== PART 2: KNN k in {3, 5, 7, 10} Val Selection + Test Sensitivity (Both Datasets) ========== #
    print("\n=== KNN k in {3, 5, 7, 10} Sensitivity on BeijingAir & Electricity ===", flush=True)
    bj = np.load(DATA_DIR / "processed" / "beijing_air_split.npz")
    knn_rows = []

    for ds_name, npz_d, mask_dir, eval_key, S, F, tau_p95 in [
        ("BeijingAir", bj, DATA_DIR / "processed" / "masks", "eval_mask_pm25", 12, 11, np.full(12, 239.0, dtype=np.float32)),
        ("Electricity", el, DATA_DIR / "processed_electricity" / "masks", "eval_mask", 20, 1, el_tau_p95),
    ]:
        tr_raw, va_raw, te_raw = npz_d["train_raw"], npz_d["val_raw"], npz_d["test_raw"]
        tr_mean, tr_std = npz_d["train_mean"], npz_d["train_std"]
        tr_norm_2d = ((tr_raw - tr_mean[None]) / tr_std[None]).reshape(tr_raw.shape[0], -1).astype(np.float32)
        T_va = (va_raw.shape[0] // 48) * 48
        va_aligned = va_raw[:T_va]
        T_te = (te_raw.shape[0] // 48) * 48
        te_aligned = te_raw[:T_te]

        # Val R3 MAE for each k (seed=42, L in {12, 24})
        val_maes = {}
        for k_val in [3, 5, 7, 10]:
            errs = []
            for L in [12, 24]:
                vm2d = gen_val_r3_mask(T_va, S, L, 42)
                ev_v = vm2d & (~np.isnan(va_aligned[:, :, 0]))
                vm_raw = va_aligned.copy(); vm_raw[vm2d] = np.nan
                vm_norm_2d = ((vm_raw - tr_mean[None]) / tr_std[None]).reshape(T_va, -1).astype(np.float32)
                yp_v = impute_knn_gpu_generic(tr_norm_2d, vm_norm_2d, tr_mean[:, 0], tr_std[:, 0], S, F, k=k_val)
                errs.append(np.abs(yp_v[ev_v] - va_aligned[:, :, 0][ev_v]))
            val_maes[k_val] = round(float(np.mean(np.concatenate(errs))), 4)

        best_k = min(val_maes, key=val_maes.get)

        # Test R3 L in {12, 24} pooled P95 across 3 seeds
        for k_val in [3, 5, 7, 10]:
            f1s, precs, recs, fprs, maes, pbs = [], [], [], [], [], []
            for seed in SEEDS:
                tp_s = fp_s = fn_s = tn_s = 0
                err_l, pb_l = [], []
                for L in [12, 24]:
                    m_npz = np.load(mask_dir / f"R3_L{L}_seed{seed}.npz")
                    m2d = m_npz["mask_2d"][:T_te]
                    ev = m_npz[eval_key][:T_te]
                    tm = te_aligned.copy(); tm[m2d] = np.nan
                    tmn_2d = ((tm - tr_mean[None]) / tr_std[None]).reshape(T_te, -1).astype(np.float32)
                    yp = impute_knn_gpu_generic(tr_norm_2d, tmn_2d, tr_mean[:, 0], tr_std[:, 0], S, F, k=k_val)
                    yt_e, yp_e = te_aligned[:, :, 0][ev], yp[ev]
                    tg = np.broadcast_to(tau_p95[None, :], (T_te, S))[ev]
                    tp_m, pp_m = yt_e >= tg, yp_e >= tg
                    tp_s += int(np.sum(tp_m & pp_m)); fp_s += int(np.sum((~tp_m) & pp_m))
                    fn_s += int(np.sum(tp_m & (~pp_m))); tn_s += int(np.sum((~tp_m) & (~pp_m)))
                    err_l.append(np.abs(yp_e - yt_e))
                    if np.any(tp_m):
                        pb_l.append(yp_e[tp_m] - yt_e[tp_m])
                f1s.append(2 * tp_s / (2 * tp_s + fp_s + fn_s) if (2 * tp_s + fp_s + fn_s) > 0 else 0.0)
                precs.append(tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0.0)
                recs.append(tp_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0.0)
                fprs.append(fp_s / (fp_s + tn_s) if (fp_s + tn_s) > 0 else 0.0)
                maes.append(float(np.mean(np.concatenate(err_l))))
                pbs.append(float(np.mean(np.concatenate(pb_l))))
            knn_rows.append({
                "dataset": ds_name, "k": k_val, "val_R3_MAE": val_maes[k_val], "val_selected": (k_val == best_k),
                "test_P95_F1": round(float(np.mean(f1s)), 4), "test_Prec": round(float(np.mean(precs)), 4),
                "test_Rec": round(float(np.mean(recs)), 4), "test_FPR": round(float(np.mean(fprs)), 4),
                "test_MAE": round(float(np.mean(maes)), 4), "test_PeakBias": round(float(np.mean(pbs)), 4),
            })

    knn_df = pd.DataFrame(knn_rows)
    knn_df.to_csv(OUT_DIR / "20261224_knn_k_sensitivity.csv", index=False, encoding="utf-8-sig")

    # Summary printouts
    print("\n=== Electricity Tuned Fairness Models (R3 P95 L in {12, 24}, 3-seed mean) ===")
    sub = raw_df[(raw_df["regime"] == "R3") & (raw_df["block_len"].isin([12, 24])) & (raw_df["threshold"] == "P95")]
    s_rows = []
    for m_name, grp in sub.groupby("model"):
        f1s, precs, recs, fprs = [], [], [], []
        for _, sg in grp.groupby("seed"):
            tp, fp, fn, tn = sg["tp"].sum(), sg["fp"].sum(), sg["fn"].sum(), sg["tn"].sum()
            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
            precs.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
            recs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
        s_rows.append({
            "model": m_name, "P95_F1": round(float(np.mean(f1s)), 4),
            "Prec": round(float(np.mean(precs)), 4), "Rec": round(float(np.mean(recs)), 4),
            "FPR": round(float(np.mean(fprs)), 4), "MAE": round(float(grp["MAE"].mean()), 4),
            "PeakBias": round(float(grp["peak_bias"].mean()), 4),
        })
    print(pd.DataFrame(s_rows).sort_values("P95_F1", ascending=False).to_string(index=False))

    print("\n=== KNN k-Sensitivity (Both Datasets, R3 P95 L in {12, 24}, 3-seed mean) ===")
    print(knn_df.to_string(index=False))

    meta = {
        "date": "2026-12-24",
        "best_electricity_hpo_cfgs": best_cfgs,
        "total_runtime_sec": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "20261224_fairness_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\nTotal runtime: {meta['total_runtime_sec']}s")


if __name__ == "__main__":
    main()
