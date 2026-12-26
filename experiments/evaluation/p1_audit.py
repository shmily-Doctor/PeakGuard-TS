# -*- coding: utf-8 -*-
"""DSH independent audit of Antigravity's P1 outputs (results_v6_p1)."""
import json, math, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "03_代码与实验"
P1 = RES / "results_v6_p1"
PROC = ROOT / "02_数据与预处理"
AUD = Path(__file__).resolve().parent

def rd(name):
    return pd.read_csv(P1 / name)

def two_way_from_cells(df):
    out = {}
    for (ds, th, m), grp in df.groupby(["dataset", "threshold", "model"]):
        for metric in ["MicroF1", "MacroF1", "MAE", "PeakBias"]:
            piv = grp.pivot(index="train_seed", columns="mask_seed", values=metric)
            mat = piv.to_numpy(float)
            if np.isnan(mat).any():
                continue
            I, J = mat.shape
            grand = mat.mean()
            row = mat.mean(axis=1, keepdims=True); col = mat.mean(axis=0, keepdims=True)
            ss_tot = ((mat-grand)**2).sum()
            ss_tr = J*((row-grand)**2).sum() if I > 1 else 0.0
            ss_mk = I*((col-grand)**2).sum() if J > 1 else 0.0
            ss_res = max(0.0, ss_tot-ss_tr-ss_mk)
            if I > 1 and J > 1:
                ms_tr = ss_tr/(I-1); ms_mk = ss_mk/(J-1); ms_res = ss_res/((I-1)*(J-1))
                v_tr = max(0.0, (ms_tr-ms_res)/J)
                v_mk = max(0.0, (ms_mk-ms_res)/I)
                v_res = ms_res
            elif I == 1 and J > 1:
                v_tr = 0.0; v_mk = ss_mk/(J-1); v_res = 0.0
            else:
                v_tr = v_mk = v_res = 0.0
            vs = v_tr+v_mk+v_res
            out[(ds,th,m,metric)] = dict(n_train_seeds=I,n_mask_seeds=J,mean=grand,total_sd=mat.std(ddof=1),
                ss_share_train=100*ss_tr/ss_tot if ss_tot>1e-12 else 0, ss_share_mask=100*ss_mk/ss_tot if ss_tot>1e-12 else 0,
                varcomp_share_train=100*v_tr/vs if vs>1e-12 else 0, varcomp_share_mask=100*v_mk/vs if vs>1e-12 else 0,
                varcomp_share_res=100*v_res/vs if vs>1e-12 else 0)
    return out

def check_against_decomp(df, cells):
    re = two_way_from_cells(cells)
    maxd = dict(mean=0, sd=0, ss_tr=0, ss_mk=0, vc_tr=0, vc_mk=0, vc_res=0)
    n = 0
    for _, r in df.iterrows():
        k = (r["dataset"], r["threshold"], r["model"], r["metric"])
        if k not in re:
            continue
        q = re[k]; n += 1
        maxd["mean"] = max(maxd["mean"], abs(r["mean"]-q["mean"]))
        maxd["sd"] = max(maxd["sd"], abs(r["total_sd"]-q["total_sd"]))
        maxd["ss_tr"] = max(maxd["ss_tr"], abs(r["ss_share_train_%"]-q["ss_share_train"]))
        maxd["ss_mk"] = max(maxd["ss_mk"], abs(r["ss_share_mask_%"]-q["ss_share_mask"]))
        maxd["vc_tr"] = max(maxd["vc_tr"], abs(r["varcomp_share_train_%"]-q["varcomp_share_train"]))
        maxd["vc_mk"] = max(maxd["vc_mk"], abs(r["varcomp_share_mask_%"]-q["varcomp_share_mask"]))
        maxd["vc_res"] = max(maxd["vc_res"], abs(r["varcomp_share_residual_%"]-q["varcomp_share_res"]))
    return n, {k: round(v,4) for k,v in maxd.items()}

def main():
    res = {"date": "2026-12-26", "auditor": "DSH"}
    # ---------- P1-A / P1-B ----------
    c5 = rd("20261226_p1a_5x10_cells.csv")
    va = rd("20261226_p1a_variance_decomp.csv")
    ce = rd("20261226_p1b_beijing_empirical_cells.csv")
    vb = rd("20261226_p1b_beijing_empirical_summary.csv")
    res["p1a"] = {}
    res["p1a"]["cells_shape"] = list(c5.shape)
    res["p1a"]["seeds_train"] = sorted(c5["train_seed"].unique().tolist())
    res["p1a"]["seeds_mask"] = sorted(c5["mask_seed"].unique().tolist())
    res["p1a"]["n_models"] = int(c5["model"].nunique())
    res["p1a"]["models"] = sorted(c5["model"].unique().tolist())
    res["p1a"]["nan_cells"] = int(c5.isna().sum().sum())
    n, mx = check_against_decomp(va, c5)
    res["p1a"]["variance_recompute_rows"] = n
    res["p1a"]["variance_max_abs_diff"] = mx
    # model x seed structure
    st = c5.groupby("model")["train_seed"].nunique().to_dict()
    res["p1a"]["n_train_seeds_by_model"] = {k:int(v) for k,v in st.items()}
    res["p1a"]["n_active_by_dataset"] = c5.groupby("dataset")["N_active"].agg(["min","max"]).to_dict()
    # MicroF1 key numbers
    key = va[va["metric"]=="MicroF1"]
    res["p1a"]["micro_p95"] = key[key["threshold"]=="P95"][["dataset","model","mean","total_sd","ss_share_train_%","ss_share_mask_%","varcomp_share_train_%","varcomp_share_mask_%"]].round(4).to_dict(orient="records")
    # P1-B
    n2, mx2 = check_against_decomp(vb, ce)
    res["p1b"] = {"cells_shape": list(ce.shape), "n_models": int(ce["model"].nunique()),
                  "seeds_mask": sorted(ce["mask_seed"].unique().tolist()),
                  "variance_recompute_rows": n2, "variance_max_abs_diff": mx2,
                  "micro_p95": vb[(vb.metric=="MicroF1")&(vb.threshold=="P95")][["model","mean","total_sd"]].round(4).to_dict(orient="records"),
                  "macro_p95": vb[(vb.metric=="MacroF1")&(vb.threshold=="P95")][["model","mean","total_sd"]].round(4).to_dict(orient="records"),
                  "mae_p95": vb[(vb.metric=="MAE")&(vb.threshold=="P95")][["model","mean"]].round(2).to_dict(orient="records")}
    # Verify empirical stats from train_raw
    bj = np.load(PROC / "processed" / "beijing_air_split.npz", allow_pickle=True)
    pm = bj["train_raw"][:, :, 0]
    isna = np.isnan(pm)
    runs = []
    for s in range(pm.shape[1]):
        cur = 0
        for v in isna[:, s]:
            if v: cur += 1
            elif cur > 0: runs.append(cur); cur = 0
        if cur > 0: runs.append(cur)
    runs = np.array(runs)
    emp_len = np.clip(runs[runs >= 4], 4, 72)
    sync = isna.sum(axis=1); emp_k = sync[sync >= 2]
    emp_stats = json.loads((P1 / "20261226_p1b_empirical_outage_stats.json").read_text(encoding="utf-8"))
    res["p1b"]["empirical_stats_recomputed"] = dict(
        train_natural_missing_rate=round(float(isna.mean()), 5),
        total_natural_runs=int(len(runs)),
        n_runs_ge4h=int(len(emp_len)),
        run_ge4h_median=float(np.median(emp_len)),
        run_ge4h_mean=round(float(np.mean(emp_len)), 2),
        run_ge4h_p90=float(np.percentile(emp_len, 90)),
        multi_site_hours_ge2=int(len(emp_k)),
        multi_site_k_counts={str(k): int(v) for k, v in zip(*np.unique(emp_k, return_counts=True))},
    )
    res["p1b"]["empirical_stats_given"] = emp_stats
    # P1-B P95 macro gap C1 vs C1+C2
    res["p1b"]["p95_C1_minus_C1C2_micro_pp"] = round(100*(vb[(vb.model=="SAITS_+C1")&(vb.threshold=="P95")&(vb.metric=="MicroF1")]["mean"].iloc[0]
                                                            - vb[(vb.model=="SAITS_+C1+C2")&(vb.threshold=="P95")&(vb.metric=="MicroF1")]["mean"].iloc[0]), 2)
    # ---------- P1-C ----------
    vc = rd("20261226_p1c_electricity_cohorts_summary.csv")
    vs = rd("20261226_p1c_electricity_cohorts_site_f1.csv")
    res["p1c"] = {}
    # internal consistency: WTL, ZeroF1, Macro vs site mean
    err = {"wtl_mismatch": 0, "zero_mismatch": 0, "macro_vs_site_mean_max": 0.0, "n_active_mismatch": 0}
    macro_examples = []
    for (coh, th), grp in vc.groupby(["cohort","threshold"]):
        sub = vs[(vs.cohort==coh)&(vs.threshold==th)]
        knn = sub[sub.model=="KNN"].set_index("client")
        act = knn[knn.active_any_seed].index
        for _, r in grp.iterrows():
            m = r["model"]
            sm = sub[sub.model==m].set_index("client")
            f_m = sm.loc[act, "F1_mean_over_seeds"].to_numpy(float)
            f_k = knn.loc[act, "F1_mean_over_seeds"].to_numpy(float)
            wins = int(np.sum(f_m > f_k + 1e-12)); losses = int(np.sum(f_m < f_k - 1e-12)); ties = len(act)-wins-losses
            wtl = f"{wins}/{ties}/{losses}"
            zero = int(np.sum(f_m <= 1e-12))
            if wtl != r["WTL_vs_KNN"]: err["wtl_mismatch"] += 1
            if zero != int(r["ZeroF1_active"]): err["zero_mismatch"] += 1
            if len(act) != int(r["n_active"]): err["n_active_mismatch"] += 1
            macro_site = float(np.mean(f_m))
            err["macro_vs_site_mean_max"] = max(err["macro_vs_site_mean_max"], abs(macro_site - r["MacroF1"]))
            if abs(macro_site - r["MacroF1"]) > 0.002:
                macro_examples.append((coh, th, m, round(macro_site,4), r["MacroF1"]))
    res["p1c"]["internal_consistency"] = err
    res["p1c"]["macro_mismatch_examples"] = macro_examples[:10]
    # key values
    def pick(coh, th, model, cols):
        r = vc[(vc.cohort==coh)&(vc.threshold==th)&(vc.model==model)]
        return None if not len(r) else {c: r.iloc[0][c] for c in cols}
    cols = ["MicroF1","MicroF1_std","MacroF1","Worst20F1","ZeroF1_active","WTL_vs_KNN","delta_vs_KNN_pp","LOSO_delta_min_pp","LOSO_delta_max_pp","LOSO_rank_flips_vs_KNN","MAE","PeakBias"]
    res["p1c"]["key_rows"] = {}
    for coh, th in [("Cohort_A_1_20","P95"),("Cohort_A_1_20","P90"),("Cohort_B_21_40","P95"),("Cohort_C_41_60","P95"),("Expanded_60_1_60","P95"),("Expanded_60_1_60","P90")]:
        for m in ["KNN","SAITS_Vanilla","SAITS_Tuned","SAITS_Tuned_+CS-PeakPlug","Linear"]:
            q = pick(coh,th,m,cols)
            if q: res["p1c"]["key_rows"][f"{coh}|{th}|{m}"] = q
    # Compare Cohort A P95/P90 with P0 unified table
    upri = pd.read_csv(AUD / "20261226_p0_unified_primary.csv")
    diffs = []
    for th in ["P95","P90"]:
        for m_u, m_p in [("KNN","KNN"),("SAITS_Tuned","SAITS_Tuned"),("SAITS_Tuned_+CS-PeakPlug","SAITS_Tuned_+CS-PeakPlug"),("SAITS_Vanilla","SAITS_Vanilla"),("Linear","Linear")]:
            u = upri[(upri.dataset=="Electricity")&(upri.threshold==th)&(upri.model==m_u)]
            p = vc[(vc.cohort=="Cohort_A_1_20")&(vc.threshold==th)&(vc.model==m_p)]
            if len(u) and len(p):
                u=u.iloc[0]; p=p.iloc[0]
                for col_u, col_p in [("MicroF1","MicroF1"),("MacroF1","MacroF1"),("Worst20F1","Worst20F1"),("MAE","MAE"),("PeakBias","PeakBias")]:
                    diffs.append(abs(float(u[col_u])-float(p[col_p])))
    res["p1c"]["cohortA_vs_p0_max_abs_diff"] = round(max(diffs), 5) if diffs else None
    res["p1c"]["cohortA_vs_p0_n_compared"] = len(diffs)
    # Verify masks strictness & Cohort A mask equality with saved masks; also raw-client ranking if raw available
    raw_path = PROC / ".pypots" / "tsdb" / "electricity_load_diagrams" / "LD2011_2014.txt"
    if raw_path.exists():
        raw = pd.read_csv(raw_path, sep=";", decimal=",", index_col=0, parse_dates=True, low_memory=False)
        df_h = raw.resample("1h", closed="right", label="left").mean()
        T_total = len(df_h); t_tr_end = int(T_total*0.70); t_va_end = int(T_total*0.80)
        tr_all = df_h.iloc[:t_tr_end]
        vf = ((tr_all.notna()) & (tr_all > 0)).mean(axis=0); st = tr_all.std(axis=0)
        cand = pd.DataFrame({"col": df_h.columns, "nz": vf.values, "std": st.values})
        cand = cand[cand["std"] > 1e-3].sort_values(by=["nz","col"], ascending=[False,True])
        top60 = cand.head(60)["col"].tolist()
        locked = json.loads((P1/"20261226_p1c_meta.json").read_text(encoding="utf-8"))
        meta_cohorts = locked["cohorts"]
        res["p1c"]["ranking_check"] = {
            "T_total": int(T_total), "t_tr_end": int(t_tr_end), "t_va_end": int(t_va_end),
            "top20_match": top60[:20] == meta_cohorts["Cohort_A_1_20"],
            "top40_match": top60[:40] == meta_cohorts["Cohort_A_1_20"] + meta_cohorts["Cohort_B_21_40"],
            "top60_match": top60 == meta_cohorts["Expanded_60_1_60"],
            "cohorts_disjoint": len(set(meta_cohorts["Cohort_B_21_40"]) & set(meta_cohorts["Cohort_C_41_60"])) == 0,
            "all60_train_nonzero_frac": round(float(cand.head(60)["nz"].min()), 5),
        }
        # test NaN for top60 and selected period lengths; compare with meta times
        te = df_h[top60].iloc[t_va_end:]
        res["p1c"]["ranking_check"]["top60_test_nan_cells"] = int(te.isna().sum().sum())
        res["p1c"]["ranking_check"]["top60_test_rows"] = int(len(te))
        # thresholds recompute for Cohort A vs split npz
        el = np.load(PROC / "processed_electricity" / "electricity_split.npz", allow_pickle=True)
        res["p1c"]["ranking_check"]["split_keys"] = list(el.keys())
        if "tau_p95" in el.files:
            tau_raw = np.percentile(df_h[meta_cohorts["Cohort_A_1_20"]].iloc[:t_tr_end].to_numpy(float), 95, axis=0)
            res["p1c"]["ranking_check"]["tau_p95_cohortA_max_abs_diff_vs_npz"] = round(float(np.max(np.abs(tau_raw - el["tau_p95"]))), 6)
        # masks for Cohort A saved vs v4? check dimensions & drop counts; regenerate B/C/Expanded masks strictness
        mask_dir = PROC / "processed_electricity" / "masks"
        strict_ok = True; fracs = {}
        for coh_name, S in [("Cohort_B_21_40",20),("Cohort_C_41_60",20),("Expanded_60_1_60",60)]:
            # replicate generator outside
            def gen_mask(T,S,L,seed_int):
                rng = np.random.default_rng(seed_int)
                mask_2d = np.zeros((T,S), dtype=bool)
                stride = L+1; n_slots = T//stride
                n_windows = min(int(round((0.20*T*S)/(L*(S*0.5)))), n_slots)
                chosen = np.sort(rng.choice(n_slots, size=n_windows, replace=False))
                min_k = max(1,int(math.ceil(S*0.4))); max_k = min(S,int(math.floor(S*0.6)))
                for slot in chosen:
                    stt = int(slot*stride); enn = min(stt+L,T)
                    kk = int(rng.integers(min_k, max_k+1))
                    sts = np.sort(rng.choice(S, size=kk, replace=False))
                    mask_2d[stt:enn, sts] = True
                return mask_2d
            # reconstruct T_te from df_h length
            T_te = ((len(df_h)-t_va_end)//48)*48
            for sd in [42,123,2024]:
                for L in [12,24]:
                    m = gen_mask(T_te,S,L,sd*1000+S*10+L)
                    # compute drops per active window (count rows with any mask per slot)
                    stride=L+1
                    drops = []
                    for stt in range(0, T_te-L, stride):
                        block = m[stt:stt+L]
                        if block.any():
                            rowsum = block.sum(axis=1)
                            drops.append(int(rowsum.max()))
                    if drops:
                        lo,hi = min(drops), max(drops)
                        exp_lo, exp_hi = math.ceil(0.4*S), math.floor(0.6*S)
                        if lo < exp_lo or hi > exp_hi: strict_ok = False
                    fracs[f"{coh_name}_L{L}_s{sd}"] = round(float(m.mean()),4)
        res["p1c"]["ranking_check"]["strict_masks_ok"] = strict_ok
        res["p1c"]["ranking_check"]["mask_frac_range"] = [min(fracs.values()), max(fracs.values())]
        res["p1c"]["ranking_check"]["regen_mask_mean_frac"] = round(float(np.mean(list(fracs.values()))),4)
    else:
        res["p1c"]["ranking_check"] = "raw LD2011_2014.txt missing"
    (AUD / "20261226_dsh_p1_audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    # print summary
    print("P1-A:", json.dumps({k: res["p1a"][k] for k in ["cells_shape","seeds_train","seeds_mask","n_models","nan_cells","variance_recompute_rows","variance_max_abs_diff","n_active_by_dataset"]}, ensure_ascii=False))
    print("P1-A n_train_seeds_by_model:", res["p1a"]["n_train_seeds_by_model"])
    print("P1-B:", json.dumps({k: res["p1b"][k] for k in ["cells_shape","n_models","seeds_mask","variance_recompute_rows","variance_max_abs_diff","empirical_stats_recomputed","p95_C1_minus_C1C2_micro_pp"]}, ensure_ascii=False))
    print("P1-C internal:", json.dumps(res["p1c"]["internal_consistency"], ensure_ascii=False), "macro_mismatch_examples:", res["p1c"]["macro_mismatch_examples"][:3])
    print("P1-C cohortA vs P0 diff:", res["p1c"]["cohortA_vs_p0_max_abs_diff"], "n:", res["p1c"]["cohortA_vs_p0_n_compared"])
    print("P1-C ranking/mask check:", json.dumps(res["p1c"]["ranking_check"], ensure_ascii=False))

if __name__ == "__main__":
    main()
