"""
Single source of truth for PeakGuard-TS evaluation metrics (Layers 1-3).
Implements:
  - Layer 1: Overall MAE, RMSE
  - Layer 2: Pooled (Micro) Alarm F1 / Precision / Recall / FPR,
             Peak-weighted Pooled Peak Bias & Peak Under-estimation Rate,
             Offline FN/FP Linear Cost Curve & Breakeven Ratio
  - Layer 3: Site-Level Reliability (Active stations TP+FN>0, Macro-F1,
             Worst-group Bottom-20% F1 + worst single station,
             Station Win Rate, Leave-One-Station-Out Sensitivity)
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def compute_alert_metrics_from_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eval_mask: np.ndarray,
    tau_vec: np.ndarray,
) -> Dict[str, float]:
    """
    Compute exact pointwise Layer 1 & Layer 2 metrics on masked target positions.
    y_true, y_pred, eval_mask: shape (T, S)
    tau_vec: shape (S,) per-station fixed training threshold
    """
    m = eval_mask.astype(bool)
    yt = y_true[m]
    yp = y_pred[m]
    tau_full = np.broadcast_to(tau_vec.reshape(1, -1), y_true.shape)[m]

    diff = yp - yt
    mae = float(np.mean(np.abs(diff))) if yt.size > 0 else float("nan")
    rmse = float(np.sqrt(np.mean(diff ** 2))) if yt.size > 0 else float("nan")

    true_pos = yt >= tau_full
    pred_pos = yp >= tau_full
    tp = int(np.sum(true_pos & pred_pos))
    fp = int(np.sum((~true_pos) & pred_pos))
    fn = int(np.sum(true_pos & (~pred_pos)))
    tn = int(np.sum((~true_pos) & (~pred_pos)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    n_peaks = int(np.sum(true_pos))
    if n_peaks > 0:
        peak_err = yp[true_pos] - yt[true_pos]
        peak_bias = float(np.mean(peak_err))
        peak_under = float(np.mean(yp[true_pos] < yt[true_pos]))
    else:
        peak_bias = float("nan")
        peak_under = float("nan")

    return {
        "MAE": mae,
        "RMSE": rmse,
        "alarm_precision": float(prec),
        "alarm_recall": float(rec),
        "alarm_f1": float(f1),
        "fpr": float(fpr),
        "peak_bias": peak_bias,
        "peak_under_rate": peak_under,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_peaks": n_peaks,
    }


def aggregate_pooled_from_raw(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate raw per-(seed, block_len) rows to 3-seed mean of pooled Micro-F1,
    with peak-weighted pooled PeakBias (n_peaks = tp + fn) to match audit scripts.
    """
    rows = []
    for model_name, grp in df.groupby("model"):
        f1s, precs, recs, fprs, pbs, purs, maes = [], [], [], [], [], [], []
        for _, sg in grp.groupby("seed"):
            tp = float(sg["tp"].sum())
            fp = float(sg["fp"].sum())
            fn = float(sg["fn"].sum())
            tn = float(sg["tn"].sum())
            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
            precs.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
            recs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
            maes.append(float(sg["MAE"].mean()))

            # Peak-weighted pooled PeakBias & PeakUnderRate (weight = n_peaks = tp + fn)
            w = (sg["tp"] + sg["fn"]).astype(float)
            valid = w > 0
            if valid.any():
                pbs.append(float(np.average(sg.loc[valid, "peak_bias"], weights=w[valid])))
                purs.append(float(np.average(sg.loc[valid, "peak_under_rate"], weights=w[valid])))
            else:
                pbs.append(float("nan"))
                purs.append(float("nan"))

        rows.append({
            "model": model_name,
            "Micro_F1": round(float(np.mean(f1s)), 4),
            "F1_std": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0,
            "Precision": round(float(np.mean(precs)), 4),
            "Recall": round(float(np.mean(recs)), 4),
            "FPR": round(float(np.mean(fprs)), 4),
            "MAE": round(float(np.mean(maes)), 4),
            "PeakBias_weighted": round(float(np.nanmean(pbs)), 4),
            "PeakUnderRate_weighted": round(float(np.nanmean(purs)), 4),
            "Total_TP": int(grp["tp"].sum()),
            "Total_FP": int(grp["fp"].sum()),
            "Total_FN": int(grp["fn"].sum()),
        })
    return pd.DataFrame(rows).sort_values("Micro_F1", ascending=False)


def compute_site_level_metrics(station_day_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute Layer-3 site-level reliability metrics from station_day table
    (pooled across seeds & block_lens per station, per frozen Layer-3 plan):
      - Active station: TP_s + FN_s > 0 (zero-peak stations excluded, NOT coded as 0)
      - Micro-F1 (pooled over all stations)
      - Macro-F1 (equal-weight mean across active stations)
      - Worst-group F1: bottom 20% of active stations (k = max(1, ceil(0.2 * N_active)))
      - Worst single active station F1 & name
    Returns (summary_df, per_station_df).
    """
    st_rows = []
    for (model_name, st), g in station_day_df.groupby(["model", "station"]):
        tp = int(g["tp"].sum())
        fp = int(g["fp"].sum())
        fn = int(g["fn"].sum())
        n_peaks = tp + fn
        active = n_peaks > 0
        f1 = (2 * tp / (2 * tp + fp + fn)) if (active and (2 * tp + fp + fn) > 0) else np.nan
        st_rows.append({
            "model": model_name,
            "station": str(st),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "n_peaks": n_peaks,
            "active": active,
            "site_f1": f1,
        })
    per_st = pd.DataFrame(st_rows)

    sum_rows = []
    for model_name, g in per_st.groupby("model"):
        tp_all, fp_all, fn_all = g["tp"].sum(), g["fp"].sum(), g["fn"].sum()
        micro_f1 = 2 * tp_all / (2 * tp_all + fp_all + fn_all) if (2 * tp_all + fp_all + fn_all) > 0 else 0.0
        act = g[g["active"]].sort_values(["site_f1", "station"], ascending=[True, True])
        n_act = len(act)
        if n_act > 0:
            macro_f1 = float(act["site_f1"].mean())
            k_worst = max(1, math.ceil(0.2 * n_act))
            worst_group_f1 = float(act.head(k_worst)["site_f1"].mean())
            worst1_f1 = float(act.iloc[0]["site_f1"])
            worst1_st = str(act.iloc[0]["station"])
        else:
            macro_f1 = worst_group_f1 = worst1_f1 = float("nan")
            k_worst = 0
            worst1_st = ""
        sum_rows.append({
            "model": model_name,
            "Micro_F1": round(micro_f1, 4),
            "Macro_F1": round(macro_f1, 4),
            "Worst20_F1": round(worst_group_f1, 4),
            "Worst1_F1": round(worst1_f1, 4),
            "Worst1_Station": worst1_st,
            "N_active": n_act,
            "K_worst": k_worst,
        })
    return pd.DataFrame(sum_rows).sort_values("Micro_F1", ascending=False), per_st


def compute_cost_breakeven(
    fn_base: int, fp_base: int, fn_cand: int, fp_cand: int
) -> Dict[str, float]:
    """
    Offline linear cost analysis: Cost = C_FN * FN + C_FP * FP.
    Returns delta_fn, delta_fp, and breakeven ratio r* = C_FN / C_FP = delta_fp / (-delta_fn)
    when candidate reduces FN at the expense of extra FP.
    """
    d_fn = fn_cand - fn_base
    d_fp = fp_cand - fp_base
    if d_fn < 0 and d_fp > 0:
        r_star = d_fp / (-d_fn)
    elif d_fn <= 0 and d_fp <= 0:
        r_star = 0.0  # candidate dominates for all positive cost ratios
    else:
        r_star = float("inf")
    return {
        "delta_fn": int(d_fn),
        "delta_fp": int(d_fp),
        "breakeven_ratio_c_fn_over_c_fp": round(float(r_star), 4) if math.isfinite(r_star) else r_star,
    }
