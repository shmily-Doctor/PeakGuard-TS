# -*- coding: utf-8 -*-
"""v4 (strict 5-7 Beijing + pure C2/C3) publication figures from audited CSVs/JSON."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FIG_DIR = Path(__file__).resolve().parent
PAPER_DIR = FIG_DIR.parent
ROOT = PAPER_DIR.parent
AUD = PAPER_DIR / "audit"
RES_V4 = ROOT / "03_代码与实验" / "results_v4"

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
    "font.size": 7.6, "axes.titlesize": 8.4, "axes.labelsize": 7.4,
    "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "legend.fontsize": 6.2,
})
INFO = "#222222"; BLUE = "#0072B2"; SKY = "#56B4E9"; VERM = "#D55E00"
ORANGE = "#E69F00"; GREEN = "#009E73"; PURPLE = "#6A51A3"; PINK = "#CC79A7"; GREY = "#6E6E6E"

prim = pd.read_csv(AUD / "20261225_v4_primary_table.csv")
stats = json.loads((AUD / "20261225_v4_layer3_stats.json").read_text(encoding="utf-8"))
site = pd.read_csv(AUD / "20261225_v4_site_station_f1.csv")
cost = pd.read_csv(AUD / "20261225_v4_cost_curve.csv")


def save(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=600)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    plt.close(fig)
    print("saved", stem)


def P(ds, model, col):
    r = prim[(prim["dataset"] == ds) & (prim["model"] == model)]
    if len(r) == 0:
        return np.nan
    return float(r.iloc[0][col])


# ================= Fig 1: v4 case study waveform ================= #
def make_fig1_case():
    wf = pd.read_csv(RES_V4 / "20261225_v4_case_study_waveform.csv")
    cm = json.loads((RES_V4 / "20261225_v4_case_meta.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.2, 2.9), layout="constrained")
    x = wf["rel_hour"].to_numpy()
    m = wf["is_masked"].to_numpy() == 1
    ax.fill_between(x, 0, 610, where=m, color="#EFEFEF", zorder=0, label="12 h simulated outage (R3)")
    ax.fill_between(x, wf["online_neighbor_mean"], wf["online_neighbor_max"], color=SKY, alpha=0.16, zorder=1,
                    label="online-neighbour min–max")
    ax.axhline(239.0, color=VERM, ls=":", lw=1.2, zorder=2, label="pre-fixed P95 threshold (239)")
    ax.plot(x, wf["y_true"], color="black", lw=1.9, zorder=5, label="ground truth PM2.5")
    series = [
        ("SAITS_+C1+C2+C3", "SAITS + C1+C2+C3", VERM, "-", 1.9),
        ("SAITS_+C1+C2", "SAITS + C1+C2", GREEN, "--", 1.3),
        ("SAITS_Vanilla", "SAITS Vanilla", BLUE, "-", 1.4),
        ("ImputeFormer", "ImputeFormer", ORANGE, "-.", 1.2),
        ("iTransformer_Vanilla", "iTransformer Vanilla", PINK, "--", 1.1),
    ]
    for col, lbl, c, ls, lw in series:
        ax.plot(x, wf[col], color=c, ls=ls, lw=lw, zorder=4, label=lbl)
    # masked peak annotation
    mm = wf[m]
    idx = mm["y_true"].idxmax()
    ax.annotate(f"masked peak {cm['masked_max_true']:.0f}", xy=(wf.loc[idx, "rel_hour"], wf.loc[idx, "y_true"]),
                xytext=(wf.loc[idx, "rel_hour"] - 10, cm["masked_max_true"] + 120),
                fontsize=6.0, arrowprops=dict(arrowstyle="->", lw=0.7, color=INFO))
    ax.text(1.5, 246, "threshold 239", fontsize=5.8, color=VERM, va="bottom")
    ax.set_xlabel("Relative time (hours)")
    ax.set_ylabel("PM2.5 ($\\mu$g/m$^3$)")
    ax.set_xlim(0, 47)
    ax.set_ylim(0, 610)
    ax.set_title(f"Real severe-haze episode with simulated 12-h outage ({cm['station']}, {cm['time_first']} to {cm['time_last']})")
    ax.grid(True, axis="y", ls="--", alpha=0.22)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=5.2, frameon=True,
               edgecolor="#CCCCCC", columnspacing=0.8, handlelength=1.6)
    save(fig, "fig1_case_study_v4")


# ================= Fig 2: Layer 1/2 pareto + rank + offline cost ================= #
def scatter_panel(ax, ds, models, annots, title, rho_text, xlim, ylim):
    base_colors = ["Mean", "LOCF", "Linear", "KNN", "HistGradientBoosting", "SAITS_Vanilla",
                   "iTransformer_Vanilla", "ImputeFormer", "StemGNN", "ImputeFormer_Tuned", "StemGNN_Tuned"]
    for m in models:
        x = P(ds, m, "MAE"); y = P(ds, m, "MicroF1")
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        if m in base_colors:
            ax.scatter(x, y, s=24, marker="s", color="#B8B8B8", edgecolor="#555555", lw=0.5, zorder=3)
        elif m == "SAITS_Tuned_+CS-PeakPlug" or m == "SAITS_+C1+C2+C3":
            ax.scatter(x, y, s=80, marker="*", color=VERM, edgecolor="black", lw=0.5, zorder=6)
        elif m == "SAITS_+C1+C2" or m == "SAITS_Tuned":
            ax.scatter(x, y, s=46, marker="o", color=ORANGE if m == "SAITS_Tuned" else GREEN, edgecolor="black", lw=0.5, zorder=5)
        else:
            ax.scatter(x, y, s=30, marker="D", color=BLUE, edgecolor="black", lw=0.4, zorder=4)
    for m, txt, (tx, ty), arrow in annots:
        x = P(ds, m, "MAE"); y = P(ds, m, "MicroF1")
        if np.isfinite(x) and np.isfinite(y):
            ax.annotate(txt, (x, y), xytext=(tx, ty), fontsize=5.2, ha="left", va="center", color=INFO,
                        arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555") if arrow else None, zorder=7)
    ax.set_xlabel("Overall MAE ($\\downarrow$)")
    ax.set_ylabel("Micro-F1 (R3 P95 $\\uparrow$)")
    ax.set_title(title)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(title + "\n" + rho_text, fontsize=7.4)
    ax.grid(True, ls="--", alpha=0.22)


def make_fig2_layer12():
    fig = plt.figure(figsize=(7.4, 2.75), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.2])
    ax1 = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[0, 1]); ax3 = fig.add_subplot(gs[0, 2])
    bj_models = ["Mean", "LOCF", "Linear", "KNN", "HistGradientBoosting", "SAITS_Vanilla", "iTransformer_Vanilla",
                 "ImputeFormer", "StemGNN", "SAITS_+C1", "SAITS_+C2", "SAITS_+C3", "SAITS_+C1+C2", "SAITS_+C1+C3", "SAITS_+C1+C2+C3"]
    el_models = ["Mean", "LOCF", "Linear", "KNN", "HistGradientBoosting", "SAITS_Vanilla", "iTransformer_Vanilla",
                 "ImputeFormer_Tuned", "StemGNN_Tuned", "SAITS_+C1+C2", "SAITS_Tuned", "SAITS_Tuned_+CS-PeakPlug"]
    rho_bj = stats["rank_correlations_baselines"]["BeijingAir"]["MAE_vs_MicroF1"]["spearman_rho"]
    p_bj = stats["rank_correlations_baselines"]["BeijingAir"]["MAE_vs_MicroF1"]["spearman_p"]
    rho_el = stats["rank_correlations_baselines"]["Electricity"]["MAE_vs_MicroF1"]["spearman_rho"]
    p_el = stats["rank_correlations_baselines"]["Electricity"]["MAE_vs_MicroF1"]["spearman_p"]
    scatter_panel(ax1, "BeijingAir", bj_models,
                  [("SAITS_+C1+C2", "SAITS+C1+C2 (best .804)", (23, 0.855), True),
                   ("SAITS_+C1+C2+C3", "Full .790", (12.2, 0.745), True),
                   ("SAITS_Vanilla", "SAITS Vanilla .751", (22.5, 0.675), True),
                   ("Linear", "Linear .703", (26.5, 0.735), False),
                   ("StemGNN", "StemGNN .461", (32.2, 0.430), False),
                   ("ImputeFormer", "ImputeFormer .370", (38.5, 0.335), False),
                   ("iTransformer_Vanilla", "iTransformer .047", (44.0, 0.095), False),
                   ("KNN", "KNN .184", (31.8, 0.150), False)],
                  "(a) BeijingAir (strict 5–7)", f"rank $\\rho$ = {rho_bj:.2f} (p={p_bj:.4f})",
                  xlim=(11, 70), ylim=(-0.03, 0.90))
    scatter_panel(ax2, "Electricity", el_models,
                  [("SAITS_Tuned_+CS-PeakPlug", "Tuned+Plug .321", (42.2, 0.340), False),
                   ("KNN", "KNN .298", (33.8, 0.278), True),
                   ("Linear", "Linear .282", (62.0, 0.292), False),
                   ("SAITS_Tuned", "Tuned .245", (42.0, 0.258), False),
                   ("SAITS_+C1+C2", "C1+C2 .212", (48.0, 0.228), True),
                   ("SAITS_Vanilla", "SAITS Van. .102", (44.0, 0.130), True),
                   ("ImputeFormer_Tuned", "ImputeFormer .000", (46.5, 0.022), True),
                   ("StemGNN_Tuned", "StemGNN .000", (61.5, 0.030), True)],
                  "(b) Electricity (8–12)", f"rank $\\rho$ = {rho_el:.2f} (p={p_el:.3f}, n.s.)",
                  xlim=(32, 82), ylim=(-0.02, 0.36))
    # cost curves
    colors = [VERM, GREEN, BLUE, PURPLE]
    for i, ((ds, A, B), g) in enumerate(cost.groupby(["dataset", "A", "B"])):
        g = g.sort_values("r_CFN_over_CFP")
        lbl = f"{ds[:2]}: {A.replace('SAITS_','').replace('_+CS-PeakPlug','+Plug')} vs {B.replace('SAITS_','')}"
        ax3.plot(g["r_CFN_over_CFP"], g["delta_cost_A_minus_B"], color=colors[i], lw=1.2, label=lbl)
    ax3.axhline(0, color="black", lw=0.7, ls="--")
    ax3.set_xscale("log")
    ax3.set_xlabel("cost ratio $C_{FN}/C_{FP}$")
    ax3.set_ylabel("$\\Delta$cost ($A-B$), offline counts")
    ax3.set_title("(c) Offline FN/FP cost")
    ax3.grid(True, ls="--", alpha=0.22)
    ax3.legend(fontsize=4.8, frameon=True, edgecolor="#CCCCCC", loc="upper left")
    save(fig, "fig2_layer12_pareto_cost")


# ================= Fig 3: Layer-3 site reliability ================= #
def lollipop(ax, ds, A, B, highlight, xlabel, title, annotate_text, top=19):
    dfa = site[(site["dataset"] == ds) & (site["model"] == A)].set_index("station")["F1"]
    dfb = site[(site["dataset"] == ds) & (site["model"] == B)].set_index("station")["F1"]
    df = pd.DataFrame({"A": dfa, "B": dfb}).dropna()
    df["diff"] = df["A"] - df["B"]
    df = df.sort_values("diff")
    if len(df) > top:
        df = df.iloc[-top:]
    y = np.arange(len(df))
    for i, (st, row) in enumerate(df.iterrows()):
        c = VERM if st in highlight else ("#BBBBBB")
        ax.plot([row["B"], row["A"]], [i, i], color=c, lw=1.0, alpha=0.9, zorder=2)
        ax.scatter(row["B"], i, s=14, color="#9E9E9E", edgecolor="black", lw=0.3, zorder=3)
        ax.scatter(row["A"], i, s=18 if st not in highlight else 30, color=VERM if st in highlight else BLUE,
                   marker="o", edgecolor="black", lw=0.35, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([s if s in highlight else "" for s in df.index], fontsize=5.3)
    ax.set_xlabel(xlabel)
    ax.set_title(title + "\n" + annotate_text.replace("\n", " · "), fontsize=6.3)
    ax.grid(True, axis="x", ls="--", alpha=0.2)


def make_fig3_site():
    fig = plt.figure(figsize=(7.4, 3.0), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 1.05])
    ax1 = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[0, 1]); ax3 = fig.add_subplot(gs[0, 2])
    lollipop(ax1, "Electricity", "SAITS_Tuned_+CS-PeakPlug", "KNN", {"MT_187", "MT_188", "MT_174", "MT_176", "MT_156", "MT_169"},
             "Client F1 (R3 P95 pooled)", "(a) Electricity: KNN vs Tuned+Plug",
             "Micro +2.36pp (n.s.) · Macro .088 vs .140")
    lollipop(ax2, "BeijingAir", "SAITS_+C1+C2", "SAITS_Vanilla",
             {"Wanshouxigong", "Dingling", "Changping", "Huairou", "Dongsi"},
             "Station F1", "(b) BeijingAir: Vanilla vs +C1+C2",
             "Micro +5.32pp · Macro .700→.777")
    # LOSO panel (Electricity Tuned+Plug vs KNN)
    c = None
    for cc in stats["contrasts"]["Electricity"]:
        if cc["A"] == "SAITS_Tuned_+CS-PeakPlug" and cc["B"] == "KNN":
            c = cc; break
    deltas = c["LOSO"]["all"]["deltas"]
    sd = pd.Series(deltas).sort_values()
    ax3.barh(np.arange(len(sd)), sd.to_numpy(), color=[VERM if v < 0 else SKY for v in sd], edgecolor="black", lw=0.3)
    ax3.axvline(0, color="black", lw=0.7)
    ax3.axvline(c["Micro_diff_pp"], color=GREY, lw=0.8, ls="--")
    ax3.set_yticks(np.arange(len(sd)))
    ax3.set_yticklabels([s if s in ("MT_187", "MT_188", "MT_174") else "" for s in sd.index], fontsize=5.2)
    ax3.set_xlabel("LOSO $\\Delta$Micro-F1 (pp)")
    ax3.set_title(f"(c) LOSO (Tuned+Plug − KNN)\nfull {c['Micro_diff_pp']:+.2f}pp · drop MT_187 → {deltas['MT_187']:+.2f}pp", fontsize=6.3)
    ax3.grid(True, axis="x", ls="--", alpha=0.2)
    legend = [Line2D([], [], marker="o", ls="", markerfacecolor=BLUE, markeredgecolor="black", markersize=4, label="mitigation"),
              Line2D([], [], marker="o", ls="", markerfacecolor="#9E9E9E", markeredgecolor="black", markersize=3.5, label="reference")]
    fig.legend(handles=legend, loc="outside lower center", ncol=2, frameon=True, edgecolor="#CCCCCC", fontsize=5.6)
    save(fig, "fig3_site_reliability_v4")


# ================= Fig 4: v4 ablation ladder ================= #
def make_fig4_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.85), layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.35]})
    bj_models = ["SAITS_Vanilla", "SAITS_+C1", "SAITS_+C2", "SAITS_+C3", "SAITS_+C1+C2", "SAITS_+C1+C3", "SAITS_+C1+C2+C3"]
    bj_lbl = ["Vanilla", "+C1", "+C2", "+C3", "+C1+C2", "+C1+C3", "+C1+C2+C3"]
    bj_cols = [BLUE, GREEN, GREEN, GREEN, ORANGE, ORANGE, VERM]
    for ax, ds, models, lbls, cols, xlim, title in [
        (axes[0], "BeijingAir", bj_models, bj_lbl, bj_cols, (0.70, 0.86), "(a) BeijingAir (strict 5–7)"),
        (axes[1], "Electricity",
         ["SAITS_Vanilla", "SAITS_+C1", "SAITS_+C2", "SAITS_+C3", "SAITS_+C1+C2", "SAITS_+C1+C2+C3",
          "SAITS_Tuned", "SAITS_Tuned_+C2", "SAITS_Tuned_+C3", "SAITS_Tuned_+CS-PeakPlug"],
         ["Vanilla", "+C1", "+C2", "+C3", "+C1+C2", "Full", "Tuned", "Tuned+C2", "Tuned+C3", "Tuned+Plug"],
         [BLUE, GREEN, GREEN, GREEN, ORANGE, VERM, PURPLE, PURPLE, PURPLE, "#8E44AD"], (0.0, 0.40), "(b) Electricity (8–12)")]:
        y = np.arange(len(models))[::-1]
        vals = [P(ds, m, "MicroF1") for m in models]
        stds = [P(ds, m, "F1_std") for m in models]
        ax.barh(y, vals, xerr=stds, color=cols, alpha=0.88, edgecolor="black", lw=0.45, height=0.68, capsize=1.6,
                error_kw={"lw": 0.5, "ecolor": "#333333"})
        for yy, v, s in zip(y, vals, stds):
            ax.text(v + s + xlim[1] * 0.012, yy, f"{v:.3f}", va="center", fontsize=5.1, color=INFO)
        ax.set_yticks(y); ax.set_yticklabels(lbls, fontsize=5.5)
        ax.set_xlim(*xlim); ax.set_xlabel("Micro-F1 (R3 P95, 3-seed mean $\\pm$ sd)")
        ax.set_title(title, fontsize=7.5)
        ax.grid(True, axis="x", ls="--", alpha=0.2)
    save(fig, "fig4_ablation_v4")


# ================= Supplement figures ================= #
def make_figS1_heatmap():
    d = pd.read_csv(RES_V4 / "20261224_v4_beijing_strict57_station_day.csv",
                    usecols=["model", "regime", "block_len", "threshold", "station", "peak_bias", "n_peaks"],
                    dtype={"threshold": str})
    d = d[(d["regime"] == "R3") & (d["block_len"].isin([12, 24])) & (d["threshold"].str.startswith("P95"))]
    d["pb_sum"] = d["peak_bias"].fillna(0.0) * d["n_peaks"]
    models = [("SAITS_+C1+C2+C3", "SAITS+Full"), ("SAITS_+C1+C2", "SAITS+C1+C2"), ("SAITS_Vanilla", "SAITS (Van.)"),
              ("Linear", "Linear"), ("StemGNN", "StemGNN"), ("ImputeFormer", "ImputeFormer"),
              ("iTransformer_Vanilla", "iTransform.")]
    stations = sorted(d["station"].unique().tolist())
    mat = np.full((len(models), len(stations)), np.nan)
    for i, (mk, _) in enumerate(models):
        for j, st in enumerate(stations):
            s = d[(d["model"] == mk) & (d["station"] == st)]
            if s["n_peaks"].sum() > 0:
                mat[i, j] = s["pb_sum"].sum() / s["n_peaks"].sum()
    fig = plt.figure(figsize=(7.6, 3.9), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[4.3, 1.15])
    ax = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1], sharey=ax)
    norm = mpl.colors.TwoSlopeNorm(vmin=-230, vcenter=0, vmax=30)
    cmap = mpl.colormaps["RdBu_r"].with_extremes(bad="#DDDDDD")
    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(stations))); ax.set_xticklabels(stations, rotation=40, ha="right", fontsize=6.0)
    ax.set_yticks(range(len(models))); ax.set_yticklabels([lbl for _, lbl in models])
    ax.set_title("Per-Station P95 Peak Bias (strict 5–7, R3 L∈{12,24}, 3-seed mean)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=6.2,
                        color="white" if mat[i, j] < -115 else "black")
    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.20, fraction=0.06)
    cbar.set_label("Peak Bias = E[ŷ − y | y ≥ 239] (0 = unbiased; negative = flattening)")
    row_means = np.nanmean(mat, axis=1)
    axb.barh(np.arange(len(models)), row_means, color=[VERM if i == 0 else BLUE for i in range(len(models))], alpha=0.85, edgecolor="black", lw=0.5)
    axb.axvline(0, color="black", lw=0.7); axb.set_xlabel("Station-mean bias"); axb.set_title("Station mean")
    axb.set_xlim(-245, 25); plt.setp(axb.get_yticklabels(), visible=False)
    for i, v in enumerate(row_means):
        axb.text(v - 4, i, f"{v:.1f}", va="center", ha="right", fontsize=6.6)
    save(fig, "figS1_heatmap_v4")


def make_figS2_residuals():
    res = pd.read_csv(RES_V4 / "20261225_v4_p95_residuals.csv")
    order = [("SAITS_+C1+C2+C3", "SAITS+C1+C2+C3"), ("SAITS_+C1+C2", "SAITS+C1+C2"), ("Linear", "Linear"),
             ("SAITS_Vanilla", "SAITS Vanilla"), ("ImputeFormer", "ImputeFormer"), ("iTransformer_Vanilla", "iTransformer")]
    data = [res[res["model"] == m]["residual"].to_numpy() for m, _ in order]
    fig, ax = plt.subplots(figsize=(7.0, 2.8), layout="constrained")
    parts = ax.violinplot(data, showextrema=False, widths=0.78)
    cols = [VERM, ORANGE, "#9E9E9E", BLUE, GREEN, PINK]
    for pc, c in zip(parts["bodies"], cols):
        pc.set_facecolor(c); pc.set_edgecolor("black"); pc.set_alpha(0.55); pc.set_linewidth(0.5)
    bp = ax.boxplot(data, widths=0.16, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("white"); patch.set_edgecolor("black"); patch.set_linewidth(0.6)
    for i, d in enumerate(data, 1):
        med = float(np.median(d))
        ax.text(i, 115, f"med {med:.0f}", ha="center", va="bottom", fontsize=5.6)
    ax.axhline(0, color="black", ls="--", lw=0.7)
    ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels([lbl for _, lbl in order], fontsize=6.0)
    ax.set_ylabel("Pointwise residual $\\hat y-y$ ($\\mu$g/m$^3$)")
    ax.set_title("Pointwise P95 peak errors (strict 5–7, R3 $L\\in\\{12,24\\}$, seed 42)")
    ax.set_ylim(-360, 140)
    ax.grid(True, axis="y", ls="--", alpha=0.2)
    save(fig, "figS2_residual_v4")


def main():
    make_fig1_case()
    make_fig2_layer12()
    make_fig3_site()
    make_fig4_ablation()
    make_figS1_heatmap()
    make_figS2_residuals()
    print("ALL v4 FIGURES GENERATED")


if __name__ == "__main__":
    main()
