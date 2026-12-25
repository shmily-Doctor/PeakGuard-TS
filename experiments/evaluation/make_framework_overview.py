# -*- coding: utf-8 -*-
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
BLUE="#0072B2"; ORANGE="#E69F00"; VERM="#D55E00"; GREEN="#009E73"; GREY="#5A5A5A"; PURPLE="#6A51A3"

fig, ax = plt.subplots(figsize=(7.2, 2.95))
ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

def box(x, y, w, h, fc, ec, lw=0.9, r=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.25,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=2))
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=0.9, color="#333333", zorder=3))

# Left: streams
box(0.6, 5.2, 22.4, 33.2, "#E6F2FA", BLUE)
ax.text(11.8, 36.4, "Multi-site sensor streams", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#0B3A5C")
for r in range(4):
    for c in range(5):
        x0 = 3.3 + c * 3.4; y0 = 21.5 + r * 2.9
        fc = "#FFE1B8" if c in (2, 3) else "#CFE8F6"
        ax.add_patch(Rectangle((x0, y0), 2.5, 1.95, facecolor=fc, edgecolor="#7A8B99", lw=0.45, zorder=4))
ax.add_patch(Rectangle((10.0, 21.1), 6.9, 12.1, facecolor=VERM, alpha=0.14, edgecolor=VERM, lw=0.8, ls="--", zorder=3))
ax.text(11.8, 18.8, "synchronous outage (R3)", ha="center", va="center", fontsize=5.0, color=VERM)
ax.text(11.8, 16.2, "R1 point: 10% / 30%", ha="center", va="center", fontsize=5.2, color="#222222")
ax.text(11.8, 14.0, "R2 single-station blocks", ha="center", va="center", fontsize=5.2, color="#222222")
ax.text(11.8, 11.8, "R3 cross-station blocks", ha="center", va="center", fontsize=5.2, color="#222222")
ax.text(11.8, 9.7, "Beijing 5–7 / Electricity 8–12", ha="center", va="center", fontsize=4.9, color="#222222")
ax.text(11.8, 7.6, "L∈{6,12,24} h; 3 seeds", ha="center", va="center", fontsize=4.9, color="#222222")

# Middle top: backbones
box(27.6, 23.0, 29.4, 15.4, "#E8F6F1", GREEN)
ax.text(42.3, 36.4, "PyPOTS backbones", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0B4A37")
ax.text(42.3, 33.7, "SAITS (time-step attention)", ha="center", va="center", fontsize=5.2)
ax.text(42.3, 31.6, "iTransformer (variate-token)", ha="center", va="center", fontsize=5.2)
ax.text(42.3, 29.5, "ImputeFormer / StemGNN (baselines)", ha="center", va="center", fontsize=5.2)
ax.text(42.3, 27.1, "48 h windows; V1 MCAR(0.2) early stop", ha="center", va="center", fontsize=4.9, color="#444444")

# Middle bottom: plug-in
box(27.6, 5.0, 29.4, 14.8, "#FFF4E0", ORANGE)
ax.text(42.3, 18.0, "CS-PeakPlug (plug-in)", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#7A4A00")
ax.text(42.3, 15.9, "lightweight training / input / loss hooks", ha="center", va="center", fontsize=4.9, color="#555555")
for tag, desc, yy in [("C1", "block-aware cross-site MIT training", 13.3),
                      ("C2", "online cross-site extreme context", 11.0),
                      ("C3", "asymmetric tail-preserving MIT loss", 8.7)]:
    ax.text(29.0, yy, tag, ha="left", va="center", fontsize=5.4, fontweight="bold", color=VERM)
    ax.text(31.1, yy, desc, ha="left", va="center", fontsize=5.2, color="#222222")
ax.text(42.3, 6.4, "C1 × C2 synergy on Electricity", ha="center", va="center", fontsize=4.9, color=VERM, style="italic")

# Right: three-layer evaluation
box(60.4, 5.2, 39.0, 33.2, "#F5F1FA", PURPLE)
ax.text(79.9, 36.4, "Three-layer reliability evaluation", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#3D2B63")
layers = [
    ("Layer 1", "Overall reconstruction: MAE / RMSE", 33.1),
    ("Layer 2", "Peak & alert: Peak Bias, Micro-F1,", 29.5),
    ("", "Precision, Recall, FPR, offline FN/FP cost", 27.3),
    ("Layer 3", "Site reliability: Macro-F1, Worst-20%,", 23.7),
    ("", "site win rate, LOSO, zero-F1 clients", 21.5),
]
for tag, txt, yy in layers:
    if tag:
        ax.text(62.3, yy, tag, ha="left", va="center", fontsize=5.3, fontweight="bold", color=PURPLE)
        ax.text(68.0, yy, txt, ha="left", va="center", fontsize=5.1, color="#222222")
    else:
        ax.text(68.0, yy, txt, ha="left", va="center", fontsize=5.1, color="#222222")
ax.plot([62.3, 97.5], [18.6, 18.6], color="#BBBBBB", lw=0.6)
ax.text(62.3, 16.7, "• Fixed thresholds (train-only): 75 / P90 / P95", ha="left", va="center", fontsize=5.0, color="#222222")
ax.text(62.3, 14.4, "• 292-day cluster bootstrap; station Wilcoxon; Holm", ha="left", va="center", fontsize=5.0, color="#222222")
box(63.2, 7.4, 34.4, 3.2, "#FFFFFF", PURPLE, lw=0.55, r=0.7)
ax.text(80.4, 9.0, "PeakGuard-TS: interactive diagnostic dashboard", ha="center", va="center", fontsize=5.1, color="#3D2B63")

# arrows
arrow(23.3, 31.0, 27.4, 31.0)
arrow(23.3, 11.8, 27.4, 11.8)
arrow(42.3, 22.8, 42.3, 20.2)
arrow(57.2, 30.5, 60.2, 30.5)
arrow(57.2, 11.8, 60.2, 11.8)

# Bottom protocol band
box(0.6, 0.6, 98.8, 3.4, "#EFEFEF", GREY, lw=0.7, r=0.7)
ax.text(50.0, 2.3, "Leak-free predefined protocol: chronological 70/10/20 · train-only scaler & thresholds · fixed test masks · offline retrospective alerting · frozen SHA-256 · 3 seeds",
        ha="center", va="center", fontsize=4.8, color="#222222")

fig.savefig(OUT / "fig0_framework_overview.pdf", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "fig0_framework_overview.png", dpi=600, bbox_inches="tight")
plt.close(fig)
print("Saved fig0_framework_overview.pdf/.png")
