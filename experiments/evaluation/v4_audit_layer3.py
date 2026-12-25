# -*- coding: utf-8 -*-
"""
DSH v4 independent audit + Layer-3 analysis (frozen plan 20261224_layer3_metric_plan.md).

- Audits results_v4 raw vs station_day, mask-corrected Beijing strict 5-7 results,
  Electricity pure +C2/+C3 ablations.
- Computes Layer-1/2/3 metrics on R3, P95, L in {12,24}, 3 seeds pooled:
  Micro-F1, Precision, Recall, FPR, MAE, peak-weighted Peak Bias,
  Macro-F1, Worst-20% F1, Worst-1, Station Win Rate (incl. >=2/3 seed robust),
  LOSO sensitivity, rank correlations, offline FN/FP cost / break-even.
- Day-cluster bootstrap (B=2000) for key contrasts in both datasets.
- Strict 5-7 vs legacy 4-8 (R3-extended) comparison for BeijingAir.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "03_代码与实验"
AUD = Path(__file__).resolve().parent
SEEDS = [42, 123, 2024]
B_BOOT = 2000
RNG_SEED = 20261225

USE = ["dataset", "regime", "block_len", "seed", "model", "threshold", "station", "day_idx",
       "n_points", "n_peaks", "tp", "fp", "fn", "tn", "mae", "peak_bias"]
USE_NO_TN = [c for c in USE if c != "tn"]


def load_sd(path, dataset=None, models=None, ds_filter=None, use_tn=True, threshold="P95"):
    cols = USE if use_tn else USE_NO_TN
    if "beijing_station_day_R3_all_tau_v2" in Path(path).name:
        cols = [c for c in cols if c != "dataset"]
    d = pd.read_csv(path, usecols=cols, encoding="utf-8-sig", dtype={"threshold": str})
    if ds_filter is not None:
        d = d[d["dataset"] == ds_filter]
    if dataset is not None:
        d = d.copy()
        d["dataset"] = dataset
    if models is not None:
        d = d[d["model"].isin(models)]
    thr = d["threshold"].astype(str)
    d = d[(d["regime"] == "R3") & (d["block_len"].isin([12, 24])) & (thr.str.startswith(threshold))].copy()
    if "tn" not in d.columns:
        d["tn"] = d["n_points"] - d["tp"] - d["fp"] - d["fn"]
    d = d[["dataset", "model", "seed", "station", "day_idx", "n_points", "n_peaks", "tp", "fp", "fn", "tn", "mae", "peak_bias"]]
    return d


def add_derived(d):
    d = d.copy()
    d["mae_sum"] = d["mae"] * d["n_points"]
    d["pb_sum"] = d["peak_bias"].fillna(0.0) * d["n_peaks"]
    return d


def main():
    out = {"date": "2026-12-25", "protocol": "R3, P95, L in {12,24}, 3 seeds pooled"}
    # ---------------- source loading ----------------
    bj_v4 = load_sd(RES / "results_v4" / "20261224_v4_beijing_strict57_station_day.csv")
    el_msgs = []

    def add_el(df, name, src):
        df = df.copy()
        df["source"] = src
        el_msgs.append(df)

    d = load_sd(RES / "results_electricity" / "20261222_electricity_station_day_R3_v2.csv",
                models=["Mean", "LOCF", "Linear", "KNN", "HistGradientBoosting"])
    add_el(d, "el_v2", "v2")
    mb_models = ["SAITS_Vanilla", "SAITS_+C1", "SAITS_+C1+C2", "SAITS_+C1+C3", "SAITS_+C1+C2+C3",
                 "iTransformer_Vanilla", "iTransformer_+C1", "iTransformer_+C1+C2", "iTransformer_+C1+C3", "iTransformer_+C1+C2+C3"]
    add_el(load_sd(RES / "results_method_b" / "20261223_method_b_station_day_R3_all.csv",
                   ds_filter="Electricity", models=mb_models), "el_mb", "method_b")
    rev_models = ["SAITS_Tuned", "SAITS_Tuned_+CS-PeakPlug", "ImputeFormer", "StemGNN"]
    add_el(load_sd(RES / "results_revision" / "20261223_revision_st_and_hpo_station_day_R3.csv",
                   ds_filter="Electricity", models=rev_models), "el_rev", "revision")
    fair_models = ["ImputeFormer_Tuned", "StemGNN_Tuned", "iTransformer_Tuned", "iTransformer_Tuned_+CS-PeakPlug"]
    add_el(load_sd(RES / "results_fairness_pack" / "20261224_fairness_models_station_day_R3.csv",
                   ds_filter="Electricity", models=fair_models, use_tn=False), "el_fair", "fairness")
    el_v4_raw = pd.read_csv(RES / "results_v4" / "20261224_v4_electricity_pure_ablations_station_day.csv",
                            usecols=USE, encoding="utf-8-sig", dtype={"threshold": str})
    el_v4 = load_sd(RES / "results_v4" / "20261224_v4_electricity_pure_ablations_station_day.csv")
    add_el(el_v4, "el_v4", "v4_pure")
    el = pd.concat(el_msgs, ignore_index=True)
    # rename Beijing default names for legacy comparison
    bj = bj_v4.copy()
    el = add_derived(el)
    print("Beijing strict57 models:", sorted(bj["model"].unique().tolist()))
    print("Electricity combined models:", sorted(el["model"].unique().tolist()))

    # ---------------- raw-vs-station_day reconstruction for v4 ----------------
    recon = {}
    bj_raw = pd.read_csv(RES / "results_v4" / "20261224_v4_beijing_strict57_raw.csv", encoding="utf-8-sig", dtype={"threshold": str})
    bj_raw = bj_raw[(bj_raw["regime"] == "R3") & (bj_raw["block_len"].isin([12, 24])) & (bj_raw["threshold"].str.startswith("P95"))]
    bj_prim = add_derived(bj)
    # per model seed F1 raw vs sd
    maxd = {}
    for m in bj_raw["model"].unique():
        diffs = []
        for s in SEEDS:
            gr = bj_raw[(bj_raw["model"] == m) & (bj_raw["seed"] == s)]
            TP, FP, FN = gr["tp"].sum(), gr["fp"].sum(), gr["fn"].sum()
            f1r = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else np.nan
            gs = bj_prim[(bj_prim["model"] == m) & (bj_prim["seed"] == s)]
            TP, FP, FN = gs["tp"].sum(), gs["fp"].sum(), gs["fn"].sum()
            f1s = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else np.nan
            diffs.append(abs(f1r - f1s))
        maxd[m] = float(max(diffs))
    recon["beijing_strict57_raw_vs_sd_maxdiff_F1"] = maxd
    # Electricity pure ablation recon
    raw_pure = pd.read_csv(RES / "results_v4" / "20261224_v4_electricity_pure_ablations_raw.csv", encoding="utf-8-sig", dtype={"threshold": str})
    raw_pure = raw_pure[(raw_pure["regime"] == "R3") & (raw_pure["block_len"].isin([12, 24])) & (raw_pure["threshold"].str.startswith("P95"))]
    el_pure_prim = add_derived(el_v4)
    maxd2 = {}
    for m in raw_pure["model"].unique():
        diffs = []
        for s in SEEDS:
            gr = raw_pure[(raw_pure["model"] == m) & (raw_pure["seed"] == s)]
            TP, FP, FN = gr["tp"].sum(), gr["fp"].sum(), gr["fn"].sum()
            f1r = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else np.nan
            gs = el_pure_prim[(el_pure_prim["model"] == m) & (el_pure_prim["seed"] == s)]
            TP, FP, FN = gs["tp"].sum(), gs["fp"].sum(), gs["fn"].sum()
            f1s = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else np.nan
            diffs.append(abs(f1r - f1s))
        maxd2[m] = float(max(diffs))
    recon["electricity_pure_raw_vs_sd_maxdiff_F1"] = maxd2
    out["reconstruction"] = recon

    # ---------------- helper: aggregate per model ----------------
    def build_arrays(df):
        """Returns model -> per-seed arrays on 292 days (for bootstrap) and totals, station tables."""
        g = df.groupby(["model", "seed", "day_idx"], as_index=False).agg(
            tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"), tn=("tn", "sum"),
            n_points=("n_points", "sum"), n_peaks=("n_peaks", "sum"),
            mae_sum=("mae_sum", "sum"), pb_sum=("pb_sum", "sum"))
        arr = {}
        for m, gm in g.groupby("model"):
            seeds = {}
            for s in SEEDS:
                d = gm[gm["seed"] == s].set_index("day_idx").reindex(range(292))[
                    ["tp", "fp", "fn", "tn", "n_points", "n_peaks", "mae_sum", "pb_sum"]].fillna(0.0)
                seeds[s] = d.to_numpy(dtype=np.float64)
            arr[m] = seeds
        return arr

    def summary_metrics(df):
        rows = {}
        for m, g in df.groupby("model"):
            # per-seed micro
            f1s, precs, recs, fprs, maes, pbs = [], [], [], [], [], []
            for s in SEEDS:
                gs = g[g["seed"] == s]
                TP, FP, FN, TN = gs["tp"].sum(), gs["fp"].sum(), gs["fn"].sum(), gs["tn"].sum()
                f1s.append(2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else np.nan)
                precs.append(TP / (TP + FP) if (TP + FP) > 0 else np.nan)
                recs.append(TP / (TP + FN) if (TP + FN) > 0 else np.nan)
                fprs.append(FP / (FP + TN) if (FP + TN) > 0 else np.nan)
                maes.append(gs["mae_sum"].sum() / gs["n_points"].sum())
                pbs.append(gs["pb_sum"].sum() / gs["n_peaks"].sum() if gs["n_peaks"].sum() > 0 else np.nan)
            tot = g.groupby("seed").agg(tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"))
            # station-level pooled
            st = g.groupby("station").agg(tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"),
                                          n_peaks=("n_peaks", "sum"), n_points=("n_points", "sum"))
            st["F1"] = np.where((2 * st["tp"] + st["fp"] + st["fn"]) > 0,
                                2 * st["tp"] / (2 * st["tp"] + st["fp"] + st["fn"]), np.nan)
            f1_tot = 2 * tot["tp"].sum() / (2 * tot["tp"].sum() + tot["fp"].sum() + tot["fn"].sum())
            rows[m] = {
                "MicroF1": float(np.nanmean(f1s)), "F1_std": float(np.nanstd(f1s, ddof=1)),
                "Precision": float(np.nanmean(precs)), "Recall": float(np.nanmean(recs)),
                "FPR": float(np.nanmean(fprs)), "MAE": float(np.nanmean(maes)),
                "PeakBias": float(np.nanmean(pbs)),
                "TP": int(tot["tp"].sum()), "FP": int(tot["fp"].sum()), "FN": int(tot["fn"].sum()),
                "F1_per_seed": {str(s): round(float(f1s[i]), 4) for i, s in enumerate(SEEDS)},
                "station_F1": st["F1"].to_dict(),
                "station_npeaks": st["n_peaks"].to_dict(),
            }
        return rows

    def layer3_from_rows(rows):
        # active stations = union where station_npeaks > 0 (should be same across models)
        all_models = list(rows.keys())
        active_sets = {}
        for m in all_models:
            active_sets[m] = tuple(sorted([s for s, v in rows[m]["station_npeaks"].items() if v > 0]))
        ref_active = active_sets[all_models[0]]
        consistent = all(v == ref_active for v in active_sets.values())
        active = list(ref_active)
        for m, r in rows.items():
            f1s = np.array([r["station_F1"][s] for s in active], dtype=float)
            f1s = f1s[np.isfinite(f1s)]
            k = max(1, math.ceil(0.2 * len(active)))
            order = sorted([(r["station_F1"][s], s) for s in active], key=lambda x: (x[0], x[1]))
            worst20 = float(np.mean([x[0] for x in order[:k]]))
            worst1 = order[0]
            r["N_active"] = len(active)
            r["N_excluded_zero_peak"] = len(r["station_F1"]) - len(active)
            r["MacroF1"] = float(np.nanmean(f1s))
            r["Worst20F1"] = worst20
            r["Worst1_station"] = worst1[1]
            r["Worst1_F1"] = float(worst1[0])
            r["Worst20_k"] = k
            r["ZeroF1_stations_active"] = int(np.sum(f1s <= 1e-12))
        return active, consistent

    arr_bj = build_arrays(bj_prim)
    arr_el = build_arrays(el)
    rows_bj = summary_metrics(bj_prim)
    rows_el = summary_metrics(el)
    active_bj, consistent_bj = layer3_from_rows(rows_bj)
    active_el, consistent_el = layer3_from_rows(rows_el)
    out["active_stations"] = {
        "BeijingAir": {"active": active_bj, "n_active": len(active_bj), "consistent_across_models": consistent_bj,
                       "n_peaks_by_station": rows_bj[list(rows_bj)[0]]["station_npeaks"]},
        "Electricity": {"active": active_el, "n_active": len(active_el), "consistent_across_models": consistent_el,
                        "n_peaks_by_station": rows_el[list(rows_el)[0]]["station_npeaks"]},
    }

    # ---------------- contrasts with bootstrap ----------------
    def day_boot_arrays(arr, m):
        # arr[m][seed] shape (292, 8): tp,fp,fn,tn,n_points,n_peaks,mae_sum,pb_sum
        mat = np.stack([arr[m][s] for s in SEEDS], axis=0)  # (3,292,8)
        return mat

    def make_boot_idx():
        return np.random.default_rng(RNG_SEED).integers(0, 292, size=(B_BOOT, 292))

    BOOT = {"BeijingAir": make_boot_idx(), "Electricity": make_boot_idx()}

    def boot_f1(arr, m, idx):
        mat = day_boot_arrays(arr, m)  # (3,292,8)
        # mat[:, idx, :] -> (3,B,292,8)
        sub = mat[:, idx, :][:, :, :, :4]  # tp fp fn tn
        TP = sub[:, :, :, 0].sum(axis=2)
        FP = sub[:, :, :, 1].sum(axis=2)
        FN = sub[:, :, :, 2].sum(axis=2)
        den = 2 * TP + FP + FN
        fs = np.where(den > 0, 2 * TP / np.where(den > 0, den, 1), np.nan)
        return np.nanmean(fs, axis=0)

    def contrast(ds, A, B, rows, arr, arr_active=None, wins_ref=None):
        ra, rb = rows[A], rows[B]
        diff = (ra["MicroF1"] - rb["MicroF1"]) * 100
        # bootstrap
        if A in arr and B in arr:
            idx = BOOT[ds]
            ba = boot_f1(arr, A, idx)
            bb = boot_f1(arr, B, idx)
            dd = ba - bb
            dd = dd[np.isfinite(dd)]
            ci = [float(np.percentile(dd, 2.5) * 100), float(np.percentile(dd, 97.5) * 100)]
            p = 2 * min((1 + np.sum(dd <= 0)) / (len(dd) + 1), (1 + np.sum(dd >= 0)) / (len(dd) + 1))
            p = float(min(1.0, p))
        else:
            ci, p = [None, None], None
        active = active_bj if ds == "BeijingAir" else active_el
        diffs = np.array([ra["station_F1"][s] - rb["station_F1"][s] for s in active])
        win = int(np.sum(diffs > 1e-12)); tie = int(np.sum(np.abs(diffs) <= 1e-12)); loss = int(np.sum(diffs < -1e-12))
        # robust win per seed requires per-seed station F1; compute from df later
        seed_diffs = [round((ra["F1_per_seed"][str(s)] - rb["F1_per_seed"][str(s)]) * 100, 2) for s in SEEDS]
        seeds_gt = int(sum(x > 0 for x in seed_diffs))
        c = {
            "dataset": ds, "A": A, "B": B, "Micro_diff_pp": round(float(diff), 2),
            "CI95_pp": [round(x, 2) for x in ci] if ci[0] is not None else None,
            "p_boot": round(p, 5) if p is not None else None,
            "seeds_A_gt_B": seeds_gt, "seed_diffs_pp": seed_diffs,
            "station_win_tie_loss": [win, tie, loss],
            "station_win_rate": round(win / max(1, len(active)), 4),
        }
        # LOSO on all stations and active stations (Micro pair)
        sts_all = sorted(ra["station_F1"].keys())
        # need station counts arrays per model: recompute pooled from df per station
        loso = {}
        for scope, sts in [("all", sts_all), ("active", active)]:
            deltas = {}
            for drop in sts:
                keep = [s for s in st_keep_stations(rows) if s != drop] if False else None
            # use station counts stored in aux dict below
        c["_todo"] = True
        return c

    # For LOSO and robust wins we need per-station tp/fp/fn per model per seed; build auxiliary
    def station_counts(df):
        g = df.groupby(["model", "seed", "station"], as_index=False).agg(tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"))
        return g

    sc_bj = station_counts(bj_prim)
    sc_el = station_counts(el)

    def micro_from_counts(dfc, model, drop=None):
        d = dfc[dfc["model"] == model]
        if drop is not None:
            d = d[d["station"] != drop]
        TP, FP, FN = d["tp"].sum(), d["fp"].sum(), d["fn"].sum()
        return 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else np.nan

    def contrast_full(ds, A, B, rows, arr, dfc, active):
        ra, rb = rows[A], rows[B]
        diff = (ra["MicroF1"] - rb["MicroF1"]) * 100
        idx = BOOT[ds]
        ba = boot_f1(arr, A, idx); bb = boot_f1(arr, B, idx)
        dd = ba - bb; dd = dd[np.isfinite(dd)]
        ci = [float(np.percentile(dd, 2.5) * 100), float(np.percentile(dd, 97.5) * 100)]
        p = 2 * min((1 + np.sum(dd <= 0)) / (len(dd) + 1), (1 + np.sum(dd >= 0)) / (len(dd) + 1))
        diffs = np.array([ra["station_F1"][s] - rb["station_F1"][s] for s in active])
        win = int(np.sum(diffs > 1e-12)); tie = int(np.sum(np.abs(diffs) <= 1e-12)); loss = int(np.sum(diffs < -1e-12))
        seed_diffs = [round((ra["F1_per_seed"][str(s)] - rb["F1_per_seed"][str(s)]) * 100, 2) for s in SEEDS]
        # robust win per seed/station
        def per_seed_station_f1(dfc, m, s):
            d = dfc[(dfc["model"] == m) & (dfc["seed"] == s)].groupby("station").agg(tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"))
            vals = np.where((2 * d["tp"] + d["fp"] + d["fn"]) > 0, 2 * d["tp"] / (2 * d["tp"] + d["fp"] + d["fn"]), np.nan)
            return pd.Series(vals, index=d.index)
        robust = {}
        for m in [A, B]:
            robust[m] = {s: per_seed_station_f1(dfc, m, s) for s in SEEDS}
        rob_win = 0
        for s in active:
            wins = 0; valid = 0
            for seed in SEEDS:
                fa = robust[A][seed].get(s, np.nan); fb = robust[B][seed].get(s, np.nan)
                if np.isfinite(fa) and np.isfinite(fb):
                    valid += 1
                    if fa > fb: wins += 1
            if valid >= 2 and wins >= 2: rob_win += 1
        # LOSO
        loso = {}
        for scope, sts in [("all", sorted(ra["station_F1"].keys())), ("active", active)]:
            dels = []
            flips = []
            deltas_map = {}
            for drop in sts:
                aa = micro_from_counts(dfc, A, drop); bbv = micro_from_counts(dfc, B, drop)
                delta = (aa - bbv) * 100
                dels.append(delta)
                deltas_map[drop] = round(float(delta), 2)
                if np.sign(delta) != np.sign(diff): flips.append((drop, round(delta, 2)))
            loso[scope] = {"min_delta_pp": round(float(np.min(dels)), 2), "max_delta_pp": round(float(np.max(dels)), 2),
                           "n_flips": len(flips), "flip_stations": flips[:5], "deltas": deltas_map}
        # cost
        TP_A, FP_A, FN_A = ra["TP"], ra["FP"], ra["FN"]
        TP_B, FP_B, FN_B = rb["TP"], rb["FP"], rb["FN"]
        dFN = FN_A - FN_B; dFP = FP_A - FP_B
        rstar = round(dFP / (-dFN), 3) if (dFN < 0 and dFP > 0) else None
        return {
            "dataset": ds, "A": A, "B": B, "Micro_diff_pp": round(float(diff), 2),
            "CI95_pp": [round(x, 2) for x in ci], "p_boot": round(float(min(1.0, p)), 5),
            "seeds_A_gt_B": int(sum(x > 0 for x in seed_diffs)), "seed_diffs_pp": seed_diffs,
            "station_win_tie_loss": [win, tie, loss],
            "station_win_rate": round(win / max(1, len(active)), 4),
            "robust_win_ge2of3": rob_win,
            "LOSO": loso,
            "counts": {"A": {"TP": TP_A, "FP": FP_A, "FN": FN_A}, "B": {"TP": TP_B, "FP": FP_B, "FN": FN_B}},
            "cost": {"dFN": int(dFN), "dFP": int(dFP), "break_even_r": rstar},
        }

    contrast_pairs = {
        "BeijingAir": [
            ("SAITS_+C1+C2+C3", "SAITS_Vanilla"), ("SAITS_+C1+C2", "SAITS_Vanilla"),
            ("SAITS_+C1", "SAITS_Vanilla"), ("SAITS_+C2", "SAITS_Vanilla"), ("SAITS_+C3", "SAITS_Vanilla"),
            ("SAITS_+C1+C2+C3", "Linear"), ("SAITS_+C1+C2+C3", "ImputeFormer"),
            ("SAITS_+C1+C2+C3", "StemGNN"), ("SAITS_+C1+C2+C3", "SAITS_+C1+C2"),
            ("SAITS_+C1+C2", "Linear"),
            ("SAITS_+C1+C2", "SAITS_+C1"), ("SAITS_+C1+C3", "SAITS_+C1"),
            ("iTransformer_+C1+C2+C3", "iTransformer_Vanilla"),
            ("SAITS_Vanilla", "Linear"),
        ],
        "Electricity": [
            ("SAITS_Tuned_+CS-PeakPlug", "KNN"), ("SAITS_Tuned_+CS-PeakPlug", "SAITS_Tuned"),
            ("SAITS_Tuned", "SAITS_Vanilla"), ("SAITS_Tuned_+CS-PeakPlug", "SAITS_Vanilla"),
            ("SAITS_Tuned_+CS-PeakPlug", "Linear"),
            ("SAITS_+C1", "SAITS_Vanilla"),
            ("SAITS_+C1+C2", "SAITS_Vanilla"), ("KNN", "SAITS_Vanilla"),
            ("SAITS_+C1+C2+C3", "SAITS_Vanilla"), ("SAITS_+C1+C2", "SAITS_+C1"),
            ("SAITS_+C2", "SAITS_Vanilla"), ("SAITS_+C3", "SAITS_Vanilla"),
            ("SAITS_Tuned_+C2", "SAITS_Tuned"), ("SAITS_Tuned_+C3", "SAITS_Tuned"),
            ("iTransformer_+C1+C2+C3", "iTransformer_Vanilla"),
            ("iTransformer_+C2", "iTransformer_Vanilla"), ("iTransformer_+C3", "iTransformer_Vanilla"),
            ("SAITS_+C1+C2", "SAITS_+C2"), ("SAITS_+C1+C2", "SAITS_+C1"),
        ],
    }
    contrasts = {}
    for ds, pairs in contrast_pairs.items():
        rows = rows_bj if ds == "BeijingAir" else rows_el
        arr = arr_bj if ds == "BeijingAir" else arr_el
        dfc = sc_bj if ds == "BeijingAir" else sc_el
        active = active_bj if ds == "BeijingAir" else active_el
        contrasts[ds] = []
        for A, B in pairs:
            if A not in rows or B not in rows:
                print("skip missing contrast", ds, A, B); continue
            contrasts[ds].append(contrast_full(ds, A, B, rows, arr, dfc, active))
    out["contrasts"] = contrasts

    # ---------------- rank correlations on 9 baselines ----------------
    base_bj = ["Mean", "LOCF", "Linear", "KNN", "HistGradientBoosting", "SAITS_Vanilla", "iTransformer_Vanilla", "ImputeFormer", "StemGNN"]
    base_el = ["Mean", "LOCF", "Linear", "KNN", "HistGradientBoosting", "SAITS_Vanilla", "iTransformer_Vanilla", "ImputeFormer_Tuned", "StemGNN_Tuned"]
    rank_out = {}
    for ds, models, rows in [("BeijingAir", base_bj, rows_bj), ("Electricity", base_el, rows_el)]:
        vals = {k: [rows[m][k] for m in models] for k in ["MAE", "MicroF1", "PeakBias"]}
        r = {}
        for a, b in [("MAE", "MicroF1"), ("MAE", "PeakBias"), ("PeakBias", "MicroF1")]:
            sp = stats.spearmanr(vals[a], vals[b]); kt = stats.kendalltau(vals[a], vals[b])
            r[f"{a}_vs_{b}"] = {"spearman_rho": round(float(sp.statistic), 4), "spearman_p": round(float(sp.pvalue), 5),
                                "kendall_tau": round(float(kt.statistic), 4), "kendall_p": round(float(kt.pvalue), 5)}
        r["models"] = models
        rank_out[ds] = r
    out["rank_correlations_baselines"] = rank_out

    # ---------------- strict57 vs legacy 4-8 comparison (Beijing) ----------------
    legacy_parts = []
    legacy_parts.append(load_sd(RES / "results" / "20261222_beijing_station_day_R3_all_tau_v2.csv",
                                dataset="BeijingAir", models=["Mean", "LOCF", "Linear", "KNN", "HistGradientBoosting", "SAITS", "iTransformer"], use_tn=False))
    legacy_parts.append(load_sd(RES / "results_method_b" / "20261223_method_b_station_day_R3_all.csv",
                                ds_filter="BeijingAir",
                                models=["SAITS_Vanilla", "SAITS_+C1", "SAITS_+C1+C2", "SAITS_+C1+C3", "SAITS_+C1+C2+C3",
                                        "iTransformer_Vanilla", "iTransformer_+C1+C2+C3"]))
    legacy_parts.append(load_sd(RES / "results_revision" / "20261223_revision_st_and_hpo_station_day_R3.csv",
                                ds_filter="BeijingAir", models=["ImputeFormer", "StemGNN"]))
    legacy = pd.concat(legacy_parts, ignore_index=True)
    legacy["model"] = legacy["model"].replace({"SAITS": "SAITS_Vanilla", "iTransformer": "iTransformer_Vanilla"})
    legacy = add_derived(legacy)
    rows_leg = summary_metrics(legacy)
    strict_vs_leg = []
    for m in sorted(set(rows_bj.keys()) & set(rows_leg.keys())):
        strict_vs_leg.append({
            "model": m,
            "strict57_MicroF1": round(rows_bj[m]["MicroF1"], 4), "legacy48_MicroF1": round(rows_leg[m]["MicroF1"], 4),
            "delta_MicroF1_pp": round((rows_bj[m]["MicroF1"] - rows_leg[m]["MicroF1"]) * 100, 2),
            "strict57_PeakBias": round(rows_bj[m]["PeakBias"], 2), "legacy48_PeakBias": round(rows_leg[m]["PeakBias"], 2),
            "strict57_MAE": round(rows_bj[m]["MAE"], 2), "legacy48_MAE": round(rows_leg[m]["MAE"], 2),
        })
    out["strict57_vs_legacy48_beijing"] = strict_vs_leg

    # ---------------- save primary tables ----------------
    def flatten_rows(rows, ds):
        out_rows = []
        for m, r in rows.items():
            out_rows.append({
                "dataset": ds, "model": m,
                "MicroF1": round(r["MicroF1"], 4), "F1_std": round(r["F1_std"], 4),
                "Precision": round(r["Precision"], 4) if np.isfinite(r["Precision"]) else np.nan,
                "Recall": round(r["Recall"], 4), "FPR": round(r["FPR"], 4),
                "MAE": round(r["MAE"], 2), "PeakBias": round(r["PeakBias"], 2),
                "MacroF1": round(r["MacroF1"], 4), "Worst20F1": round(r["Worst20F1"], 4),
                "Worst1_station": r["Worst1_station"], "Worst1_F1": round(r["Worst1_F1"], 4),
                "ZeroF1_stations_active": r["ZeroF1_stations_active"],
                "N_active": r["N_active"], "N_excluded": r["N_excluded_zero_peak"],
                "TP": r["TP"], "FP": r["FP"], "FN": r["FN"],
            })
        return pd.DataFrame(out_rows)

    prim_bj = flatten_rows(rows_bj, "BeijingAir")
    prim_el = flatten_rows(rows_el, "Electricity")
    pd.concat([prim_bj, prim_el], ignore_index=True).to_csv(AUD / "20261225_v4_primary_table.csv", index=False, encoding="utf-8-sig")
    # station F1 table
    st_rows = []
    for ds, rows in [("BeijingAir", rows_bj), ("Electricity", rows_el)]:
        for m, r in rows.items():
            for s, f1 in r["station_F1"].items():
                st_rows.append({"dataset": ds, "model": m, "station": s,
                                "n_peaks": int(r["station_npeaks"][s]), "F1": None if not np.isfinite(f1) else round(float(f1), 4)})
    pd.DataFrame(st_rows).to_csv(AUD / "20261225_v4_site_station_f1.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(strict_vs_leg).to_csv(AUD / "20261225_v4_strict_vs_legacy.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([dict(dataset=ds, **v) for ds, rr in rank_out.items() for k, v in rr.items() if k != "models" and isinstance(v, dict)]).to_csv(
        AUD / "20261225_v4_rank_correlations.csv", index=False, encoding="utf-8-sig")

    # cost curves for selected contrasts (relative cost vs r = C_FN/C_FP)
    cost_rows = []
    for ds, pairs in [("BeijingAir", [("SAITS_+C1+C2+C3", "SAITS_Vanilla"), ("SAITS_+C1+C2", "SAITS_Vanilla")]),
                      ("Electricity", [("SAITS_Tuned_+CS-PeakPlug", "KNN"), ("SAITS_Tuned_+CS-PeakPlug", "SAITS_Tuned")])]:
        rows = rows_bj if ds == "BeijingAir" else rows_el
        for A, B in pairs:
            fnA, fpA = rows[A]["FN"], rows[A]["FP"]; fnB, fpB = rows[B]["FN"], rows[B]["FP"]
            for rr in np.logspace(np.log10(0.05), np.log10(20), 80):
                costA = rr * fnA + fpA; costB = rr * fnB + fpB
                cost_rows.append({"dataset": ds, "A": A, "B": B, "r_CFN_over_CFP": round(float(rr), 4),
                                  "cost_A": float(costA), "cost_B": float(costB), "delta_cost_A_minus_B": float(costA - costB)})
    pd.DataFrame(cost_rows).to_csv(AUD / "20261225_v4_cost_curve.csv", index=False, encoding="utf-8-sig")

    out["primary_tables"] = {"BeijingAir": prim_bj.to_dict("records"), "Electricity": prim_el.to_dict("records")}
    # add key metrics summary for print
    (AUD / "20261225_v4_layer3_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # ---------------- print summary ----------------
    print("\n=== recon:", recon)
    print("\n=== ACTIVE:", {k: (v["n_active"], v["consistent_across_models"]) for k, v in out["active_stations"].items()})
    for ds, df in [("BeijingAir", prim_bj), ("Electricity", prim_el)]:
        print(f"\n=== {ds} primary+layer3 (selected) ===")
        cols = ["model", "MicroF1", "Precision", "Recall", "FPR", "MAE", "PeakBias", "MacroF1", "Worst20F1", "Worst1_station"]
        print(df[cols].sort_values("MicroF1", ascending=False).to_string(index=False))
    print("\n=== KEY CONTRASTS ===")
    for ds in ["BeijingAir", "Electricity"]:
        for c in contrasts[ds]:
            print(f"{ds} {c['A']} vs {c['B']}: {c['Micro_diff_pp']:+.2f}pp CI{c['CI95_pp']} p={c['p_boot']} seeds={c['seeds_A_gt_B']}/3 "
                  f"WTL={c['station_win_tie_loss']} robust={c['robust_win_ge2of3']} "
                  f"LOSO_all=[{c['LOSO']['all']['min_delta_pp']},{c['LOSO']['all']['max_delta_pp']}] flips={c['LOSO']['all']['flip_stations']} "
                  f"cost={c['cost']}")
    print("\n=== RANK CORR ===")
    for ds, r in rank_out.items():
        print(ds, {k: v for k, v in r.items() if k != "models"})
    print("\n=== STRICT57 vs LEGACY48 ===")
    print(pd.DataFrame(strict_vs_leg).to_string(index=False))


if __name__ == "__main__":
    main()
