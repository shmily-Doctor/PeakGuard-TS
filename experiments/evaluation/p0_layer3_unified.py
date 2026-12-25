# -*- coding: utf-8 -*-
"""
P0 unified Layer-3 audit (owner-required aggregation convention):
  1) compute every metric per seed first (pooling L in {12,24} within seed),
  2) then average the three seed-level values (mean, std).

Applies to Micro/Macro/Worst-20/station F1/win-rate/LOSO at R3 P95 and P90,
for both datasets. Also re-verifies MT_187 / MT_188, LOSO, robust >=2/3 wins.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "03_代码与实验"
AUD = Path(__file__).resolve().parent
SEEDS = [42, 123, 2024]
B_BOOT = 2000
RNG_SEED = 20261226

COLS = ["dataset", "regime", "block_len", "seed", "model", "threshold", "station", "day_idx",
        "n_points", "n_peaks", "tp", "fp", "fn", "mae", "peak_bias"]


def load(path, dataset=None, models=None, ds_filter=None, has_dataset=True):
    cols = list(COLS)
    if not has_dataset:
        cols.remove("dataset")
    d = pd.read_csv(path, usecols=cols, encoding="utf-8-sig", dtype={"threshold": str})
    if ds_filter is not None:
        d = d[d["dataset"] == ds_filter]
    if dataset is not None:
        d = d.copy(); d["dataset"] = dataset
    if models is not None:
        d = d[d["model"].isin(models)]
    d = d[(d["regime"] == "R3") & (d["block_len"].isin([12, 24]))].copy()
    d["thr_key"] = d["threshold"].astype(str).str.extract(r"(P90|P95|75\.0)")[0]
    d = d[d["thr_key"].isin(["P90", "P95"])].copy()
    d["tn"] = d["n_points"] - d["tp"] - d["fp"] - d["fn"]
    return d[["dataset", "model", "seed", "threshold", "thr_key", "station", "day_idx",
              "n_points", "n_peaks", "tp", "fp", "fn", "tn", "mae", "peak_bias"]]


def derive(d):
    d = d.copy()
    d["mae_sum"] = d["mae"] * d["n_points"]
    d["pb_sum"] = d["peak_bias"].fillna(0.0) * d["n_peaks"]
    return d


def load_all():
    bj = derive(load(RES / "results_v4" / "20261224_v4_beijing_strict57_station_day.csv"))
    parts = []
    parts.append(derive(load(RES / "results_electricity" / "20261222_electricity_station_day_R3_v2.csv",
                              models=["Mean", "LOCF", "Linear", "KNN", "HistGradientBoosting"])))
    parts.append(derive(load(RES / "results_method_b" / "20261223_method_b_station_day_R3_all.csv",
                             ds_filter="Electricity",
                             models=["SAITS_Vanilla", "SAITS_+C1", "SAITS_+C1+C2", "SAITS_+C1+C3",
                                     "SAITS_+C1+C2+C3", "iTransformer_Vanilla", "iTransformer_+C1",
                                     "iTransformer_+C1+C2", "iTransformer_+C1+C3", "iTransformer_+C1+C2+C3"])))
    parts.append(derive(load(RES / "results_revision" / "20261223_revision_st_and_hpo_station_day_R3.csv",
                             ds_filter="Electricity",
                             models=["SAITS_Tuned", "SAITS_Tuned_+CS-PeakPlug", "ImputeFormer", "StemGNN"])))
    parts.append(derive(load(RES / "results_fairness_pack" / "20261224_fairness_models_station_day_R3.csv",
                             ds_filter="Electricity",
                             models=["ImputeFormer_Tuned", "StemGNN_Tuned", "iTransformer_Tuned",
                                     "iTransformer_Tuned_+CS-PeakPlug"], has_dataset=True)))
    parts.append(derive(load(RES / "results_v4" / "20261224_v4_electricity_pure_ablations_station_day.csv",
                             models=["SAITS_+C2", "SAITS_+C3", "SAITS_Tuned_+C2", "SAITS_Tuned_+C3",
                                     "iTransformer_+C2", "iTransformer_+C3"])))
    el = pd.concat(parts, ignore_index=True)
    return bj, el


def station_seed_f1(d):
    g = d.groupby(["model", "seed", "station"], as_index=False).agg(
        tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"), n_peaks=("n_peaks", "sum"))
    g["F1"] = np.where((2 * g["tp"] + g["fp"] + g["fn"]) > 0,
                       2 * g["tp"] / (2 * g["tp"] + g["fp"] + g["fn"]), np.nan)
    return g


def compute(df, thr):
    d = df[df["thr_key"] == thr].copy()
    # per-seed micro
    rows = {}
    for m, gm in d.groupby("model"):
        f1s, precs, recs, fprs, maes, pbs = [], [], [], [], [], []
        for seed in SEEDS:
            gs = gm[gm["seed"] == seed]
            TP, FP, FN, TN = gs["tp"].sum(), gs["fp"].sum(), gs["fn"].sum(), gs["tn"].sum()
            f1s.append(2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else np.nan)
            precs.append(TP / (TP + FP) if (TP + FP) > 0 else np.nan)
            recs.append(TP / (TP + FN) if (TP + FN) > 0 else np.nan)
            fprs.append(FP / (FP + TN) if (FP + TN) > 0 else np.nan)
            maes.append(gs["mae_sum"].sum() / gs["n_points"].sum())
            pbs.append(gs["pb_sum"].sum() / gs["n_peaks"].sum() if gs["n_peaks"].sum() > 0 else np.nan)
        rows[m] = {
            "MicroF1": float(np.nanmean(f1s)), "MicroF1_std": float(np.nanstd(f1s, ddof=1)),
            "Precision": float(np.nanmean(precs)), "Recall": float(np.nanmean(recs)),
            "FPR": float(np.nanmean(fprs)), "MAE": float(np.nanmean(maes)), "PeakBias": float(np.nanmean(pbs)),
            "TP_total": int(gm["tp"].sum()), "FP_total": int(gm["fp"].sum()), "FN_total": int(gm["fn"].sum()),
            "F1_per_seed": [float(x) for x in f1s],
        }
    # station per-seed F1
    g = station_seed_f1(d)
    # active stations = stations with at least one valid seed (TP+FN>0)
    active = sorted(g.groupby("station").apply(lambda x: bool((x["tp"] + x["fn"] > 0).any()), include_groups=False).pipe(lambda s: s[s].index.tolist()))
    # station mean F1 across valid seeds
    st_mean = {}
    st_seed = {}
    for (m, st), sub in g.groupby(["model", "station"]):
        st_mean.setdefault(m, {})[st] = float(np.nanmean(sub["F1"]))
        st_seed.setdefault(m, {})[st] = sub.set_index("seed")["F1"].to_dict()
    # per-seed macro & worst20
    macro_seed = {}
    worst_seed = {}
    for m in rows:
        ms, ws = [], []
        for seed in SEEDS:
            sub = g[(g["model"] == m) & (g["seed"] == seed)]
            # per-seed active sites only: require true peaks in this seed (TP+FN>0)
            sub = sub[(sub["tp"] + sub["fn"]) > 0]
            vals = sub["F1"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            k = max(1, math.ceil(0.2 * len(vals))) if len(vals) else 0
            ms.append(float(np.mean(vals)) if len(vals) else np.nan)
            ws.append(float(np.mean(np.sort(vals)[:k])) if k else np.nan)
        macro_seed[m] = ms; worst_seed[m] = ws
        sm = st_mean[m]
        order = sorted([(sm[s], s) for s in active], key=lambda x: (x[0], x[1]))
        rows[m].update({
            "N_active": len(active),
            "MacroF1": float(np.nanmean(ms)), "MacroF1_std": float(np.nanstd(ms, ddof=1)),
            "Worst20F1": float(np.nanmean(ws)), "Worst20F1_std": float(np.nanstd(ws, ddof=1)),
            "Worst1_station": order[0][1], "Worst1_F1": float(order[0][0]),
            "ZeroF1_stations_active": int(sum(1 for s in active if abs(sm[s]) <= 1e-12)),
            "Macro_per_seed": ms, "Worst20_per_seed": ws,
        })
    # day-level arrays for bootstrap
    gday = d.groupby(["model", "seed", "day_idx"], as_index=False).agg(
        tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"))
    arr = {}
    for m, gm in gday.groupby("model"):
        seeds = {}
        for seed in SEEDS:
            dsub = gm[gm["seed"] == seed].set_index("day_idx").reindex(range(292))[["tp", "fp", "fn"]].fillna(0.0)
            seeds[seed] = dsub.to_numpy(dtype=float)
        arr[m] = seeds
    return rows, active, st_mean, st_seed, g, arr


def boot_f1(arr, m, idx):
    mats = np.stack([arr[m][s] for s in SEEDS], axis=0)  # (3,292,3)
    sub = mats[:, idx, :]
    TP, FP, FN = sub[:, :, :, 0].sum(2), sub[:, :, :, 1].sum(2), sub[:, :, :, 2].sum(2)
    den = 2 * TP + FP + FN
    fs = np.where(den > 0, 2 * TP / np.where(den > 0, den, 1), np.nan)
    return np.nanmean(fs, axis=0)


def loso_unified(g, m, drop=None, seeds=SEEDS):
    """Per-seed pooled F1 excluding a station, averaged across seeds (canonical convention)."""
    vals = []
    for seed in seeds:
        sub = g[(g["model"] == m) & (g["seed"] == seed)]
        if drop is not None:
            sub = sub[sub["station"] != drop]
        TP, FP, FN = sub["tp"].sum(), sub["fp"].sum(), sub["fn"].sum()
        vals.append(2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else np.nan)
    return float(np.nanmean(vals))


def contrasts_for(ds, thr, rows, active, st_mean, st_seed, g, arr, pairs, rng_idx):
    out = {}
    for A, B in pairs:
        if A not in rows or B not in rows:
            continue
        ra, rb = rows[A], rows[B]
        diff = (ra["MicroF1"] - rb["MicroF1"]) * 100
        ba, bb = boot_f1(arr, A, rng_idx), boot_f1(arr, B, rng_idx)
        dd = ba - bb; dd = dd[np.isfinite(dd)]
        ci = [float(np.percentile(dd, 2.5) * 100), float(np.percentile(dd, 97.5) * 100)]
        p = 2 * min((1 + np.sum(dd <= 0)) / (len(dd) + 1), (1 + np.sum(dd >= 0)) / (len(dd) + 1))
        seed_diffs = [round((ra["F1_per_seed"][i] - rb["F1_per_seed"][i]) * 100, 2) for i in range(3)]
        # station-level comparison using per-seed-mean station F1
        diffs = np.array([st_mean[A][s] - st_mean[B][s] for s in active])
        win = int(np.sum(diffs > 1e-12)); tie = int(np.sum(np.abs(diffs) <= 1e-12)); loss = int(np.sum(diffs < -1e-12))
        robust = 0
        for s in active:
            wins, valid = 0, 0
            for seed in SEEDS:
                fa = st_seed[A].get(s, {}).get(seed, np.nan)
                fb = st_seed[B].get(s, {}).get(seed, np.nan)
                if np.isfinite(fa) and np.isfinite(fb):
                    valid += 1
                    if fa > fb:
                        wins += 1
            if valid >= 2 and wins >= 2:
                robust += 1
        # LOSO all stations and active stations
        all_sts = sorted(st_mean[A].keys())
        loso = {}
        for scope, sts in [("all", all_sts), ("active", active)]:
            deltas = {}
            flips = []
            for drop in sts:
                delta = (loso_unified(g, A, drop) - loso_unified(g, B, drop)) * 100
                deltas[drop] = round(float(delta), 2)
                if np.sign(delta) != np.sign(diff):
                    flips.append((drop, round(float(delta), 2)))
            loso[scope] = {"min_delta_pp": min(deltas.values()), "max_delta_pp": max(deltas.values()),
                           "n_flips": len(flips), "flip_stations": flips[:5], "deltas": deltas}
        # cost counts
        dFN = ra["FN_total"] - rb["FN_total"]; dFP = ra["FP_total"] - rb["FP_total"]
        rstar = round(dFP / (-dFN), 3) if (dFN < 0 and dFP > 0) else None
        out["{}|{}|{}|{}".format(ds, thr, A, B)] = {
            "dataset": ds, "threshold": thr, "A": A, "B": B,
            "Micro_diff_pp": round(float(diff), 2),
            "CI95_pp": [round(x, 2) for x in ci], "p_boot": round(float(min(1.0, p)), 5),
            "seeds_A_gt_B": int(sum(x > 0 for x in seed_diffs)), "seed_diffs_pp": seed_diffs,
            "Macro_A": round(ra["MacroF1"], 4), "Macro_B": round(rb["MacroF1"], 4),
            "Macro_diff_pp": round((ra["MacroF1"] - rb["MacroF1"]) * 100, 2),
            "station_win_tie_loss": [win, tie, loss], "robust_win_ge2of3": robust,
            "LOSO": loso,
            "counts": {"A": {"TP": ra["TP_total"], "FP": ra["FP_total"], "FN": ra["FN_total"]},
                       "B": {"TP": rb["TP_total"], "FP": rb["FP_total"], "FN": rb["FN_total"]}},
            "cost": {"dFN": int(dFN), "dFP": int(dFP), "break_even_r": rstar},
        }
    return out


def main():
    bj, el = load_all()
    result = {"date": "2026-12-26", "convention": "per-seed metric first (pool L in {12,24} within seed), then mean over 3 seeds",
              "thresholds": ["P95", "P90"], "datasets": {}}
    rng = np.random.default_rng(RNG_SEED)
    boot_idx = {"P95": rng.integers(0, 292, size=(B_BOOT, 292)),
                "P90": rng.integers(0, 292, size=(B_BOOT, 292))}
    pairs_bj = [("SAITS_+C1+C2+C3", "SAITS_Vanilla"), ("SAITS_+C1+C2", "SAITS_Vanilla"),
                ("SAITS_+C1+C2+C3", "SAITS_+C1+C2"), ("SAITS_+C1+C2+C3", "Linear"),
                ("SAITS_+C1+C2", "Linear"), ("SAITS_+C1", "SAITS_Vanilla"),
                ("SAITS_+C2", "SAITS_Vanilla"), ("SAITS_+C3", "SAITS_Vanilla"),
                ("SAITS_+C1+C2", "SAITS_+C1"), ("iTransformer_+C1+C2+C3", "iTransformer_Vanilla"),
                ("SAITS_Vanilla", "Linear"), ("SAITS_+C1+C2+C3", "ImputeFormer"),
                ("SAITS_+C1+C2+C3", "StemGNN")]
    pairs_el = [("SAITS_Tuned_+CS-PeakPlug", "KNN"), ("SAITS_Tuned_+CS-PeakPlug", "SAITS_Tuned"),
                ("SAITS_Tuned", "SAITS_Vanilla"), ("SAITS_Tuned_+CS-PeakPlug", "SAITS_Vanilla"),
                ("SAITS_Tuned_+CS-PeakPlug", "Linear"), ("SAITS_+C1+C2", "SAITS_Vanilla"),
                ("SAITS_+C1+C2", "SAITS_+C2"), ("SAITS_+C1+C2", "SAITS_+C1"),
                ("SAITS_+C1", "SAITS_Vanilla"), ("SAITS_+C2", "SAITS_Vanilla"),
                ("SAITS_+C3", "SAITS_Vanilla"), ("SAITS_Tuned_+C2", "SAITS_Tuned"),
                ("SAITS_Tuned_+C3", "SAITS_Tuned"), ("SAITS_+C1+C2+C3", "SAITS_Vanilla"),
                ("iTransformer_+C1+C2+C3", "iTransformer_Vanilla"), ("KNN", "SAITS_Vanilla")]
    rows_all = []
    site_rows = []
    for ds, df, pairs in [("BeijingAir", bj, pairs_bj), ("Electricity", el, pairs_el)]:
        result["datasets"][ds] = {}
        for thr in ["P95", "P90"]:
            rows, active, st_mean, st_seed, g, arr = compute(df, thr)
            active_info = {
                "n_active": len(active), "active": active,
                "n_excluded_zero_peak": len(st_mean[list(rows)[0]]) - len(active),
                "excluded": sorted(set(st_mean[list(rows)[0]].keys()) - set(active)),
            }
            result["datasets"][ds][thr] = {
                "active_info": active_info,
                "primary": {m: {k: (round(v, 4) if isinstance(v, float) and k not in ("PeakBias",) else (round(v, 2) if isinstance(v, float) else v))
                                for k, v in r.items() if k not in ("Macro_per_seed", "Worst20_per_seed", "F1_per_seed")}
                            for m, r in rows.items()},
                "contrasts": contrasts_for(ds, thr, rows, active, st_mean, st_seed, g, arr, pairs, boot_idx[thr]),
            }
            for m, r in rows.items():
                rows_all.append({
                    "dataset": ds, "threshold": thr, "model": m,
                    "MicroF1": round(r["MicroF1"], 4), "MicroF1_std": round(r["MicroF1_std"], 4),
                    "Precision": round(r["Precision"], 4) if np.isfinite(r["Precision"]) else np.nan,
                    "Recall": round(r["Recall"], 4), "FPR": round(r["FPR"], 4),
                    "MAE": round(r["MAE"], 2), "PeakBias": round(r["PeakBias"], 2),
                    "MacroF1": round(r["MacroF1"], 4), "MacroF1_std": round(r["MacroF1_std"], 4),
                    "Worst20F1": round(r["Worst20F1"], 4), "Worst20F1_std": round(r["Worst20F1_std"], 4),
                    "Worst1_station": r["Worst1_station"], "Worst1_F1": round(r["Worst1_F1"], 4),
                    "ZeroF1_stations_active": r["ZeroF1_stations_active"],
                    "N_active": r["N_active"], "TP": r["TP_total"], "FP": r["FP_total"], "FN": r["FN_total"],
                })
                for s in st_mean[m]:
                    site_rows.append({
                        "dataset": ds, "threshold": thr, "model": m, "station": s,
                        "n_peaks_total": int(g[(g["model"] == m) & (g["station"] == s)]["n_peaks"].sum()),
                        "F1_mean_over_seeds": None if not np.isfinite(st_mean[m][s]) else round(st_mean[m][s], 4),
                        "F1_s42": None if not np.isfinite(st_seed[m].get(s, {}).get(42, np.nan)) else round(st_seed[m][s][42], 4),
                        "F1_s123": None if not np.isfinite(st_seed[m].get(s, {}).get(123, np.nan)) else round(st_seed[m][s][123], 4),
                        "F1_s2024": None if not np.isfinite(st_seed[m].get(s, {}).get(2024, np.nan)) else round(st_seed[m][s][2024], 4),
                    })
            rng = np.random.default_rng(RNG_SEED)
            boot_idx = {"P95": rng.integers(0, 292, size=(B_BOOT, 292)),
                        "P90": rng.integers(0, 292, size=(B_BOOT, 292))}

    pd.DataFrame(rows_all).to_csv(AUD / "20261226_p0_unified_primary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(site_rows).to_csv(AUD / "20261226_p0_unified_site_f1.csv", index=False, encoding="utf-8-sig")
    (AUD / "20261226_p0_unified_stats.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # compact print for the P0 checks
    for ds in ["BeijingAir", "Electricity"]:
        for thr in ["P95", "P90"]:
            info = result["datasets"][ds][thr]["active_info"]
            print("\n===", ds, thr, "active:", info["n_active"], "excluded:", info["excluded"])
            for m in (["SAITS_Vanilla", "SAITS_+C1", "SAITS_+C2", "SAITS_+C3", "SAITS_+C1+C2", "SAITS_+C1+C2+C3", "Linear", "iTransformer_Vanilla"]
                      if ds == "BeijingAir" else
                      ["KNN", "Linear", "LOCF", "SAITS_Vanilla", "SAITS_+C1", "SAITS_+C2", "SAITS_+C3", "SAITS_+C1+C2", "SAITS_+C1+C2+C3", "SAITS_Tuned", "SAITS_Tuned_+CS-PeakPlug"]):
                if m in result["datasets"][ds][thr]["primary"]:
                    r = result["datasets"][ds][thr]["primary"][m]
                    print("{:24s} Micro={:.4f} Macro={:.4f} W20={:.4f} Zero={} Worst1={}".format(
                        m, r["MicroF1"], r["MacroF1"], r["Worst20F1"], r["ZeroF1_stations_active"], r["Worst1_station"]))
            for k, c in result["datasets"][ds][thr]["contrasts"].items():
                if (ds == "BeijingAir" and c["A"] in ("SAITS_+C1+C2", "SAITS_+C1+C2+C3") and c["B"] in ("SAITS_Vanilla", "Linear")) or \
                   (ds == "Electricity" and c["A"] in ("SAITS_Tuned_+CS-PeakPlug", "SAITS_+C1+C2", "SAITS_Tuned") and c["B"] in ("KNN", "SAITS_Vanilla", "SAITS_Tuned", "Linear")):
                    print("  {} vs {}: Micro{:+.2f} Macro{:+.2f} WTL{} rob{} LOSO[{}..{}] flips{}".format(
                        c["A"], c["B"], c["Micro_diff_pp"], c["Macro_diff_pp"], c["station_win_tie_loss"],
                        c["robust_win_ge2of3"], c["LOSO"]["all"]["min_delta_pp"], c["LOSO"]["all"]["max_delta_pp"],
                        c["LOSO"]["all"]["flip_stations"]))
    # MT_187 check
    st = pd.DataFrame(site_rows)
    print("\nMT_187 check (P95, mean over seeds):")
    print(st[(st["dataset"] == "Electricity") & (st["threshold"] == "P95") & (st["station"].isin(["MT_187", "MT_188"])) &
             (st["model"].isin(["KNN", "SAITS_Tuned_+CS-PeakPlug"]))][["station", "model", "F1_mean_over_seeds", "F1_s42", "F1_s123", "F1_s2024"]].to_string(index=False))


if __name__ == "__main__":
    main()
