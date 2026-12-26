#!/usr/bin/env python3
"""Draw the review's Fig. 6 and Fig. 7 from validation/data as SVG.

    python3 validation/scripts/plot_reference.py docs/src/assets

Writes review_titration.svg (degree of ionization against pH) and
review_profiles.svg (segment concentration against distance from the wall).
Needs matplotlib.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/src/assets")
OUT.mkdir(parents=True, exist_ok=True)

SERIES = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": "white",
    "axes.facecolor": "white", "svg.fonttype": "none", "legend.frameon": False,
})
GRAFTS = [("0.1975", "0.79 chains/nm²"), ("0.01975", "0.079 chains/nm²")]


def cols(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        head = next(r)
        rows = [[float(x) for x in row] for row in r]
    return head, list(zip(*rows))


# Fig. 6: titration
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, (g, title) in zip(axes, GRAFTS):
    for color, salt in zip(SERIES, ["0.05", "5", "500"]):
        t = DATA / "titration"
        _, (ph, _, a) = cols(t / f"idft_with_Fch_graft{g}_salt{salt}mM.csv")
        ax.plot(ph, a, color=color, lw=2, solid_capstyle="round")
        wo = t / f"idft_without_Fch_graft{g}_salt{salt}mM.csv"
        if wo.exists():
            _, (ph, _, a) = cols(wo)
            ax.plot(ph, a, color=color, lw=1.6, ls=(0, (3, 2.5)))
        _, (ph, a) = cols(t / f"grxmc_graft{g}_salt{salt}mM.csv")
        ax.plot(ph, a, ls="none", marker="o", ms=5.5, mfc=color, mec="white", mew=1.2)
    ax.set_xlim(2, 10)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("pH")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
axes[0].set_ylabel("Degree of ionization")
from matplotlib.lines import Line2D
salt_handles = [Line2D([], [], color=c, lw=2, label=f"{s} mM") for c, s in zip(SERIES, ["0.05", "5.0", "500"])]
kind_handles = [Line2D([], [], color=INK2, lw=2, label="iDFT with $F^{ch}$"),
                Line2D([], [], color=INK2, lw=1.6, ls=(0, (3, 2.5)), label="iDFT without $F^{ch}$"),
                Line2D([], [], color=INK2, ls="none", marker="o", ms=5.5, mec="white", label="GRxMC")]
fig.legend(handles=salt_handles + kind_handles, loc="lower center", ncol=6, fontsize=9,
           bbox_to_anchor=(0.5, -0.01), handlelength=2.2, columnspacing=1.4)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / "review_titration.svg")
plt.close(fig)

# Fig. 7: density profiles at 5 mM
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, (g, title) in zip(axes, GRAFTS):
    p = DATA / "profiles"
    _, d = cols(p / f"idft_with_Fch_graft{g}_salt5mM.csv")
    _, m = cols(p / f"grxmc_graft{g}_salt5mM.csv")
    for k, (color, ph) in enumerate(zip(SERIES, ["2.0", "6.5", "11.0"]), start=1):
        ax.plot(d[0], d[k], color=color, lw=2)
        ax.plot(m[0], m[k], ls="none", marker="o", ms=5, mfc=color, mec="white", mew=1.1)
    ax.set_xlim(0, 8 if g == "0.1975" else 6)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Distance from the wall, z (nm)")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
axes[0].set_ylabel("Segment concentration (M)")
ph_handles = [Line2D([], [], color=c, lw=2, label=f"pH {s}") for c, s in zip(SERIES, ["2.0", "6.5", "11.0"])]
kind_handles = [Line2D([], [], color=INK2, lw=2, label="iDFT with $F^{ch}$"),
                Line2D([], [], color=INK2, ls="none", marker="o", ms=5, mec="white", label="GRxMC")]
fig.legend(handles=ph_handles + kind_handles, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / "review_profiles.svg")
plt.close(fig)
print("wrote", OUT / "review_titration.svg", "and", OUT / "review_profiles.svg")
