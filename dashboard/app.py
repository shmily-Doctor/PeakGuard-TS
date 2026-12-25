"""
PeakGuard-TS V2.0: Interactive Multi-Site Time-Series Missingness, Peak Alerting,
and Site-Level Reliability Diagnostic Suite.
Launch:
  streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from metrics import aggregate_pooled_from_raw, compute_cost_breakeven  # noqa: E402
from project_config import DASHBOARD_DIR, RESULTS_DIR  # noqa: E402

RES_BJ = RESULTS_DIR / "beijing"
RES_EL = RESULTS_DIR / "electricity"
RES_V4 = RESULTS_DIR / "v4_audited"
DEMO_CSV = DASHBOARD_DIR / "demo.csv"

st.set_page_config(
    page_title="PeakGuard-TS V2.0 | Multi-Site Imputation & Alerting Diagnostic Suite",
    page_icon="📈",
    layout="wide",
)

plt.rcParams["axes.unicode_minus"] = False


def detect_missing_blocks(df_num: pd.DataFrame, sync_min_sites: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Detect per-site contiguous missing blocks and synchronous cross-site outage windows."""
    is_na = df_num.isna().to_numpy()
    T, _ = is_na.shape
    site_rows = []
    for s_idx, col in enumerate(df_num.columns):
        m = is_na[:, s_idx]
        n_miss = int(m.sum())
        max_run = n_blocks = cur = 0
        for v in m:
            if v:
                cur += 1
            elif cur > 0:
                n_blocks += 1
                max_run = max(max_run, cur)
                cur = 0
        if cur > 0:
            n_blocks += 1
            max_run = max(max_run, cur)
        site_rows.append({
            "Site": str(col),
            "Missing_Pts": n_miss,
            "Missing_Rate_%": round(100.0 * n_miss / max(1, T), 2),
            "Contiguous_Blocks": n_blocks,
            "Max_Block_Len": max_run,
            "Observed_P95": round(float(np.nanpercentile(df_num[col].to_numpy(dtype=float), 95)), 2) if n_miss < T else np.nan,
        })

    drop_counts = is_na.sum(axis=1)
    sync_flag = drop_counts >= sync_min_sites
    win_rows = []
    start = None
    for t in range(T):
        if sync_flag[t] and start is None:
            start = t
        elif not sync_flag[t] and start is not None:
            seg = drop_counts[start:t]
            win_rows.append({
                "Start_Idx": start,
                "End_Idx": t - 1,
                "Duration_Steps": t - start,
                "Max_Dropped_Sites": int(seg.max()),
                "Mean_Dropped_Sites": round(float(seg.mean()), 2),
            })
            start = None
    if start is not None:
        seg = drop_counts[start:T]
        win_rows.append({
            "Start_Idx": start,
            "End_Idx": T - 1,
            "Duration_Steps": T - start,
            "Max_Dropped_Sites": int(seg.max()),
            "Mean_Dropped_Sites": round(float(seg.mean()), 2),
        })
    return pd.DataFrame(site_rows), pd.DataFrame(win_rows)


def run_online_imputers(df_num: pd.DataFrame, methods: List[str], knn_k: int = 5) -> Dict[str, pd.DataFrame]:
    """Run fast CPU-friendly imputers directly on user-uploaded wide multi-site DataFrame."""
    results: Dict[str, pd.DataFrame] = {}
    col_means = df_num.mean(axis=0)
    if "Linear" in methods:
        results["Linear"] = df_num.interpolate(method="linear", axis=0, limit_direction="both").fillna(col_means)
    if "LOCF" in methods:
        results["LOCF"] = df_num.ffill().bfill().fillna(col_means)
    if "Mean" in methods:
        results["Mean"] = df_num.fillna(col_means)
    if "Cross-Site KNN" in methods:
        vals = df_num.to_numpy(dtype=np.float64, copy=True)
        mu = np.nanmean(vals, axis=0)
        sd = np.nanstd(vals, axis=0)
        sd = np.where((sd < 1e-6) | np.isnan(sd), 1.0, sd)
        norm = (vals - mu[None, :]) / sd[None, :]
        obs = (~np.isnan(norm)).astype(np.float64)
        z = np.nan_to_num(norm, nan=0.0)
        overlap = obs @ obs.T
        sq = (z ** 2) @ obs.T + obs @ (z ** 2).T - 2.0 * (z @ z.T)
        dist = np.where(overlap > 0, sq / np.maximum(overlap, 1.0), 1e9)
        np.fill_diagonal(dist, 1e9)
        k_eff = max(1, min(knn_k, len(df_num) - 1))
        nn_idx = np.argpartition(dist, k_eff, axis=1)[:, :k_eff]
        imp_norm = norm.copy()
        for t in range(vals.shape[0]):
            miss_cols = np.where(np.isnan(norm[t]))[0]
            if miss_cols.size == 0:
                continue
            nbr_vals = norm[nn_idx[t]][:, miss_cols]
            valid_cnt = np.sum(~np.isnan(nbr_vals), axis=0)
            est = np.where(valid_cnt > 0, np.nansum(nbr_vals, axis=0) / np.maximum(valid_cnt, 1), 0.0)
            imp_norm[t, miss_cols] = est
        imp_phys = imp_norm * sd[None, :] + mu[None, :]
        results["Cross-Site KNN"] = pd.DataFrame(imp_phys, index=df_num.index, columns=df_num.columns)
    return results


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([header, sep] + rows)


def build_diagnostic_markdown(
    file_label: str,
    site_df: pd.DataFrame,
    sync_df: pd.DataFrame,
    selected_site: str,
    tau: float,
    imp_dict: Dict[str, pd.DataFrame],
    raw_series: pd.Series,
) -> str:
    lines = [
        "# PeakGuard-TS V2.0 Multi-Site Missingness & Peak Alerting Diagnostic Report",
        f"- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Source**: `{file_label}`",
        f"- **Sites**: {len(site_df)} | **Mean Missing Rate**: {site_df['Missing_Rate_%'].mean():.2f}%",
        f"- **Synchronous Outage Windows**: {len(sync_df)}" + (
            f" (Max duration: {int(sync_df['Duration_Steps'].max())} steps)" if not sync_df.empty else " (None)"
        ),
        "",
        "## 1. Per-Site Missingness Summary",
        _df_to_md(site_df),
        "",
        f"## 2. Offline Alert Reconstruction on `{selected_site}` (Threshold τ = {tau:.2f})",
    ]
    miss_mask = raw_series.isna().to_numpy()
    n_miss = int(miss_mask.sum())
    lines.append(f"- Missing points on `{selected_site}`: {n_miss}")
    for m_name, df_imp in imp_dict.items():
        s_imp = df_imp[selected_site].to_numpy()
        n_alert_miss = int(np.sum(s_imp[miss_mask] >= tau)) if n_miss > 0 else 0
        max_miss = float(np.max(s_imp[miss_mask])) if n_miss > 0 else float("nan")
        lines.append(f"- **{m_name}**: Reconstructed alerts in missing intervals = `{n_alert_miss}`, Max reconstructed value = `{max_miss:.2f}`")
    lines.append("\n> Note: Reconstructed alerts reflect offline missing-interval recovery, not causal real-time alerting.")
    return "\n".join(lines)


@st.cache_data
def load_benchmark_tables(use_strict_v4: bool = True):
    parts = []
    for p in [
        RES_BJ / "20261222_beijing_stoploss_raw_v2.csv",
        RES_EL / "20261222_electricity_baseline_raw_v2.csv",
        RES_V4 / "20261223_method_b_raw_all.csv",
        RES_EL / "20261223_revision_st_and_hpo_raw.csv",
        RES_EL / "20261224_fairness_models_raw.csv",
        RES_EL / "20261224_v4_electricity_pure_ablations_raw.csv",
    ]:
        if p.exists():
            df_p = pd.read_csv(p)
            if "tn" not in df_p.columns:
                df_p["tn"] = 0
            parts.append(df_p)

    mb_raw = pd.concat(parts, ignore_index=True)
    bj_v4 = RES_BJ / "20261224_v4_beijing_strict57_raw.csv"
    if use_strict_v4 and bj_v4.exists():
        mb_raw = mb_raw[~((mb_raw["dataset"] == "BeijingAir") & (mb_raw["regime"] == "R3"))]
        mb_raw = pd.concat([mb_raw, pd.read_csv(bj_v4)], ignore_index=True)

    mb_raw = mb_raw.drop_duplicates(
        subset=["dataset", "regime", "block_len", "seed", "model", "threshold"], keep="last"
    )

    with open(RES_V4 / "20261224_v4_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    def _maybe_csv(path: Path):
        return pd.read_csv(path) if path.exists() else None

    return {
        "mb_raw": mb_raw,
        "meta": meta,
        "v4_primary": _maybe_csv(RES_V4 / "20261226_p0_unified_primary.csv") or _maybe_csv(RES_V4 / "20261225_v4_primary_table.csv"),
        "v4_site_f1": _maybe_csv(RES_V4 / "20261226_p0_unified_site_f1.csv") or _maybe_csv(RES_V4 / "20261225_v4_site_station_f1.csv"),
        "v4_strict_vs_legacy": _maybe_csv(RES_V4 / "20261225_v4_strict_vs_legacy.csv"),
        "knn_sens": _maybe_csv(RES_EL / "20261224_knn_k_sensitivity.csv"),
        "hpo_grid": _maybe_csv(RES_EL / "20261224_fairness_hpo_grid.csv"),
        "val_sel": _maybe_csv(RESULTS_DIR / "v5_selection" / "20261225_val_selection_summary.csv"),
    }


def main():
    st.title("📈 PeakGuard-TS V2.0: Multi-Site Missingness, Peak Alerting & Site Reliability Suite")
    st.caption(
        "Three-Layer Reliability Benchmark (Global MAE → Extreme Peak & Offline Cost → Site-Level Disparity) | "
        "Standalone Custom CSV Upload, Synchronous Outage Detection & Online Imputation"
    )

    with st.sidebar:
        st.header("Benchmark Controls")
        use_strict_v4 = st.checkbox("Use Beijing Strict 5–7 Protocol (v4)", value=True)
        bundle = load_benchmark_tables(use_strict_v4)
        mb_raw = bundle["mb_raw"]
        meta = bundle["meta"]

        dataset = st.selectbox("Dataset", ["BeijingAir", "Electricity"])
        regime = st.selectbox("Missingness Regime", ["R3", "R2", "R1_rate10", "R1_rate30"], index=0)
        avail_th = sorted(mb_raw[mb_raw["dataset"] == dataset]["threshold"].dropna().unique().tolist())
        default_th_idx = avail_th.index("P95") if "P95" in avail_th else 0
        threshold = st.selectbox("Pre-Fixed Threshold", avail_th, index=default_th_idx)
        if regime in ["R2", "R3"]:
            block_lens = st.multiselect("Block Length L (hours)", [6, 12, 24], default=[12, 24])
            if not block_lens:
                block_lens = [12, 24]
        else:
            block_lens = [1]

        st.divider()
        st.markdown("**Integrity Fingerprint**")
        st.code(
            f"Plugin SHA-256:\n{meta['cs_peak_plug_sha256'][:16]}...\n"
            f"Beijing R3: {'Strict 5-7 (v4)' if use_strict_v4 else 'Extended 4-8'}\n"
            f"Electricity R3: 8-12 clients\n"
            f"Seeds: {meta['seeds']}",
            language="text",
        )

    sub = mb_raw[
        (mb_raw["dataset"] == dataset)
        & (mb_raw["regime"] == regime)
        & (mb_raw["block_len"].isin(block_lens))
        & (mb_raw["threshold"] == threshold)
    ]
    agg_df = aggregate_pooled_from_raw(sub)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. 🧪 Custom CSV Diagnostic Lab",
        "2. 📊 Three-Layer Pareto & Ranking",
        "3. 📈 5–7 vs 4–8 & Block Degradation",
        "4. 🔬 7-Group Ablation & HPO/KNN",
        "5. ⚖️ Layer-3 Site Disparity & Cost",
    ])

    with tab1:
        st.subheader("Upload Any Multi-Site Wide CSV: Auto Outage Detection + Online Imputation + Report Export")
        up_col, demo_col = st.columns([3, 1])
        uploaded = up_col.file_uploader("Upload wide-format CSV (each numeric column = one site/sensor)", type=["csv"])
        use_demo = demo_col.checkbox("Load built-in demo CSV", value=(uploaded is None))

        df_user = None
        file_label = ""
        if uploaded is not None:
            df_user = pd.read_csv(uploaded)
            file_label = uploaded.name
        elif use_demo and DEMO_CSV.exists():
            df_user = pd.read_csv(DEMO_CSV)
            file_label = DEMO_CSV.name

        if df_user is not None:
            num_cols = df_user.select_dtypes(include=[np.number]).columns.tolist()
            if len(num_cols) < 2:
                st.warning("Please provide a CSV with at least 2 numeric site columns.")
            else:
                df_num = df_user[num_cols].copy()
                c_a, c_b, c_c = st.columns(3)
                sync_k = c_a.slider("Synchronous Outage Threshold (sites dropped ≥ k)", 2, len(num_cols), max(2, len(num_cols) // 2))
                methods = c_b.multiselect("Online Imputers", ["Linear", "LOCF", "Mean", "Cross-Site KNN"], default=["Linear", "Cross-Site KNN", "LOCF"])
                selected_site = c_c.selectbox("Inspect Site", num_cols, index=0)

                site_df, sync_df = detect_missing_blocks(df_num, sync_min_sites=sync_k)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Sites × Steps", f"{len(num_cols)} × {len(df_num)}")
                m2.metric("Mean Missing Rate", f"{site_df['Missing_Rate_%'].mean():.2f}%")
                m3.metric("Sync Outage Windows", f"{len(sync_df)}")
                m4.metric("Max Site Block Len", f"{int(site_df['Max_Block_Len'].max())} steps")

                col_h1, col_h2 = st.columns([1.3, 1.0])
                with col_h1:
                    fig_h, ax_h = plt.subplots(figsize=(7.2, 3.2))
                    ax_h.imshow(df_num.isna().to_numpy().T, aspect="auto", cmap="Reds", interpolation="nearest")
                    ax_h.set_yticks(range(len(num_cols)))
                    ax_h.set_yticklabels(num_cols, fontsize=8)
                    ax_h.set_xlabel("Time Step")
                    ax_h.set_title("Missingness Heatmap (Red = Missing)")
                    st.pyplot(fig_h)
                    plt.close(fig_h)
                with col_h2:
                    st.dataframe(site_df, use_container_width=True, hide_index=True, height=220)

                if methods:
                    imp_dict = run_online_imputers(df_num, methods, knn_k=5)
                    obs_vals = df_num[selected_site].dropna().to_numpy(dtype=float)
                    default_tau = float(np.percentile(obs_vals, 95)) if obs_vals.size > 0 else 100.0
                    tau = st.number_input(f"Alert Threshold τ for `{selected_site}` (default observed P95)", value=round(default_tau, 2), step=5.0)

                    fig_w, ax_w = plt.subplots(figsize=(11.5, 3.8))
                    x = np.arange(len(df_num))
                    raw_s = df_num[selected_site]
                    miss_m = raw_s.isna().to_numpy()
                    for t_idx in np.where(miss_m)[0]:
                        ax_w.axvspan(t_idx - 0.5, t_idx + 0.5, color="#fee0d2", alpha=0.55)
                    ax_w.plot(x, raw_s.to_numpy(), color="black", linewidth=1.6, label="Observed")
                    palette = {"Linear": "#1f77b4", "Cross-Site KNN": "#d62728", "LOCF": "#2ca02c", "Mean": "#9467bd"}
                    for m_name, df_imp in imp_dict.items():
                        y_imp = df_imp[selected_site].to_numpy()
                        ax_w.plot(x[miss_m], y_imp[miss_m], linestyle="--", marker="o", markersize=3.2,
                                  color=palette.get(m_name, None), label=f"{m_name} (imputed)")
                    ax_w.axhline(tau, color="#e6550d", linestyle=":", linewidth=1.5, label=f"τ={tau:.1f}")
                    ax_w.set_title(f"`{selected_site}`: Raw vs Online Imputed Waveform")
                    ax_w.grid(True, linestyle="--", alpha=0.3)
                    ax_w.legend(loc="upper right", fontsize=8, ncol=3)
                    st.pyplot(fig_w)
                    plt.close(fig_w)

                    md_report = build_diagnostic_markdown(file_label, site_df, sync_df, selected_site, tau, imp_dict, raw_s)
                    st.download_button(
                        label="📥 Download Markdown Diagnostic Report",
                        data=md_report.encode("utf-8"),
                        file_name=f"PeakGuard_Diagnostic_{selected_site}.md",
                        mime="text/markdown",
                    )

    with tab2:
        c1, c2, c3, c4 = st.columns(4)
        best_row = agg_df.iloc[0]
        c1.metric("Best Micro-F1", f"{best_row['Micro_F1']:.4f}", best_row["model"])
        min_mae_row = agg_df.loc[agg_df["MAE"].idxmin()]
        c2.metric("Lowest MAE", f"{min_mae_row['MAE']:.2f}", min_mae_row["model"])
        min_pb_row = agg_df.loc[agg_df["PeakBias_weighted"].abs().idxmin()]
        c3.metric("Smallest Peak Bias", f"{min_pb_row['PeakBias_weighted']:.2f}", min_pb_row["model"])
        c4.metric("Configuration", f"{dataset} / {regime}", f"τ={threshold}, L={block_lens}")
        st.dataframe(agg_df, use_container_width=True, hide_index=True)

    with tab3:
        if bundle["v4_strict_vs_legacy"] is not None:
            st.subheader("BeijingAir Missingness-Severity Generalization: Strict 5–7 vs R3-Extended 4–8")
            st.dataframe(bundle["v4_strict_vs_legacy"], use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("7-Group Ablation (Vanilla / +C1 / +C2 / +C3 / +C1+C2 / +C1+C3 / +C1+C2+C3)")
        bb = st.radio("Backbone", ["SAITS", "iTransformer"], horizontal=True)
        ab_order = [f"{bb}_Vanilla", f"{bb}_+C1", f"{bb}_+C2", f"{bb}_+C3", f"{bb}_+C1+C2", f"{bb}_+C1+C3", f"{bb}_+C1+C2+C3"]
        ab_df = agg_df[agg_df["model"].isin(ab_order)].copy()
        if not ab_df.empty:
            ab_df["sort_idx"] = ab_df["model"].apply(lambda x: ab_order.index(x))
            st.dataframe(ab_df.sort_values("sort_idx").drop(columns=["sort_idx"]), use_container_width=True, hide_index=True)
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            if bundle["knn_sens"] is not None:
                st.subheader("KNN k∈{3,5,7,10} Sensitivity")
                st.dataframe(bundle["knn_sens"][bundle["knn_sens"]["dataset"] == dataset], use_container_width=True, hide_index=True)
        with col_f2:
            if bundle["hpo_grid"] is not None:
                st.subheader("Electricity Validation-Only HPO Grid (26 Configs)")
                st.dataframe(bundle["hpo_grid"], use_container_width=True, hide_index=True)

    with tab5:
        if bundle["v4_primary"] is not None:
            p_df = bundle["v4_primary"]
            th_sel = threshold if ("threshold" in p_df.columns and threshold in p_df["threshold"].unique()) else "P95"
            p_sub = p_df[(p_df["dataset"] == dataset) & (p_df["threshold"] == th_sel)] if "threshold" in p_df.columns else p_df[p_df["dataset"] == dataset]
            p_sub = p_sub.sort_values("MicroF1", ascending=False)
            st.subheader(f"Layer-3 Site-Level Reliability (Unified Per-Seed Mean: {dataset} / R3 / {th_sel})")
            show_cols = [c for c in ["model", "MicroF1", "MacroF1", "Worst20F1", "Worst1_station", "Worst1_F1", "ZeroF1_stations_active", "N_active", "MAE", "PeakBias"] if c in p_sub.columns]
            st.dataframe(p_sub[show_cols], use_container_width=True, hide_index=True)
            if bundle["v4_site_f1"] is not None:
                sf_all = bundle["v4_site_f1"]
                sf = sf_all[(sf_all["dataset"] == dataset) & (sf_all["threshold"] == th_sel)] if "threshold" in sf_all.columns else sf_all[sf_all["dataset"] == dataset]
                val_col = "F1_mean_over_seeds" if "F1_mean_over_seeds" in sf.columns else "F1"
                avail_m = sorted(sf["model"].unique().tolist())
                def_m = ["SAITS_+C1+C2", "SAITS_Vanilla", "Linear"] if dataset == "BeijingAir" else ["SAITS_Tuned_+CS-PeakPlug", "KNN", "Linear"]
                pick_m = st.multiselect("Per-Site F1 Comparison Models", avail_m, default=[m for m in def_m if m in avail_m])
                if pick_m:
                    st.bar_chart(sf[sf["model"].isin(pick_m)].pivot(index="station", columns="model", values=val_col))

        if bundle.get("val_sel") is not None:
            st.divider()
            st.subheader("Validation Model-Selection Criteria Comparison (Blind Test R3)")
            vs = bundle["val_sel"]
            st.dataframe(vs[vs["dataset"] == dataset], use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Offline Alerting Linear Cost Analysis: Cost = C_FN × FN + C_FP × FP")
        models_list = agg_df["model"].tolist()
        if len(models_list) >= 2:
            c_m1, c_m2, c_r = st.columns([2, 2, 2])
            m_base = c_m1.selectbox("Baseline Model", models_list, index=min(1, len(models_list) - 1))
            m_cand = c_m2.selectbox("Candidate Model", models_list, index=0)
            ratio = c_r.slider("Cost Ratio (C_FN / C_FP)", 0.2, 5.0, 2.0, 0.1)
            r_b = agg_df[agg_df["model"] == m_base].iloc[0]
            r_c = agg_df[agg_df["model"] == m_cand].iloc[0]
            cb = compute_cost_breakeven(int(r_b["Total_FN"]), int(r_b["Total_FP"]), int(r_c["Total_FN"]), int(r_c["Total_FP"]))
            st.info(
                f"**{m_cand} vs {m_base}**: ΔFN = {cb['delta_fn']:+d}, ΔFP = {cb['delta_fp']:+d} | "
                f"Breakeven r* = {cb['breakeven_ratio_c_fn_over_c_fp']}"
            )


if __name__ == "__main__":
    main()
