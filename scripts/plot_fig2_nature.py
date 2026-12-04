#!/usr/bin/env python3
"""Clean, bold Figure 2: 50-epoch BioSNAP cluster test AUROC and validation curves.

Reads committed 50-epoch runs from results/runs_planb/biosnap_cluster/.
"""
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.weight": "bold",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.labelweight": "bold",
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#1F2933",
    "axes.labelcolor": "#111827",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 7.0,
    "xtick.color": "#1F2933",
    "ytick.color": "#1F2933",
    "xtick.major.size": 3.0,
    "xtick.major.width": 0.85,
    "xtick.major.pad": 3.0,
    "ytick.major.size": 3.0,
    "ytick.major.width": 0.85,
    "ytick.major.pad": 3.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 6.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/runs_planb/biosnap_cluster"
if not RUNS.exists():
    RUNS = ROOT / "runs_planb/biosnap_cluster"
OUT_DIR = ROOT / "report/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INK = "#111827"
GRID = "#E5E8EC"
MM = 1.0 / 25.4

BAR_ARMS = [
    ("drugban_matched",            "DrugBAN\n2D",           "#7b9fd4"),
    ("drugban_matched_maskednorm", "DrugBAN\nmasked",       "#5880bd"),
    ("full",                       "E3DTI\nfull",           "#e08a7d"),
    ("no_3d",                      "E3DTI\nw/o 3D",         "#e3b476"),
    ("shuffled_coords",            "E3DTI\nshuf.\ncoords",  "#b9b2d9"),
    ("shuffled_topology",          "E3DTI\nshuf.\ntopo.",   "#8cb8a4"),
]

CURVE_ARMS = [
    ("drugban_matched_maskednorm", "DrugBAN masked (2D)", "#5880bd"),
    ("full",                       "E3DTI full (3D)",     "#e08a7d"),
    ("shuffled_coords",            "E3DTI shuf. coords",  "#b9b2d9"),
]


def load_history(path):
    with open(path) as f:
        return np.array([float(r["val_auroc"]) for r in csv.DictReader(f)])


def main():
    fig = plt.figure(figsize=(183 * MM, 68 * MM), facecolor="white")
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.18, 1.0],
        left=0.085, right=0.985, top=0.85, bottom=0.22, wspace=0.26,
    )

    # Panel a: Held-out test AUROC
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("white")

    xs = np.arange(len(BAR_ARMS))
    for i, (arm, label, color) in enumerate(BAR_ARMS):
        vals = np.array([
            json.loads((RUNS / arm / f"seed_{s}/results.json").read_text())["test"]["auroc"]
            for s in (1, 2, 3)
        ])
        m, s = vals.mean(), vals.std(ddof=1)
        ax1.bar(i, m, width=0.60, color=color, edgecolor="none", zorder=2)
        ax1.errorbar(i, m, yerr=s, fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.8, capthick=1.0, zorder=3)
        ax1.plot(np.full(3, i) + np.linspace(-0.13, 0.13, 3), vals, "o", ms=3.4, color=INK, alpha=0.65, zorder=4)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([x[1] for x in BAR_ARMS], fontweight="bold")
    ax1.set_xlim(-0.55, len(BAR_ARMS) - 0.45)
    ax1.set_ylim(0.60, 0.81)
    ax1.spines["left"].set_bounds(0.60, 0.80)
    ax1.spines["bottom"].set_bounds(0, len(BAR_ARMS) - 1)
    ax1.yaxis.set_major_locator(FixedLocator([0.60, 0.65, 0.70, 0.75, 0.80]))
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax1.yaxis.grid(True, color=GRID, lw=0.6, ls="-", zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_ylabel("Test AUROC", labelpad=5, fontweight="bold")
    ax1.set_title("Held-out test, BioSNAP cluster", loc="left", pad=9, color=INK, fontweight="bold")
    ax1.annotate("a", xy=(0, 1), xycoords="axes fraction", xytext=(-36, 8),
                 textcoords="offset points", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color=INK)

    # Panel b: Validation curves over 50 epochs
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("white")

    for arm, label, color in CURVE_ARMS:
        hs = [load_history(RUNS / arm / f"seed_{s}/history.csv") for s in (1, 2, 3)]
        min_len = min(len(h) for h in hs)
        mat = np.vstack([h[:min_len] for h in hs])
        ep = np.arange(1, min_len + 1)
        ax2.plot(ep, mat.mean(0), lw=1.8, color=color, label=label, zorder=3)
        ax2.fill_between(ep, mat.min(0), mat.max(0), color=color, alpha=0.18, lw=0, zorder=2)

    ax2.set_xlim(1, 50)
    ax2.set_ylim(0.65, 0.935)
    ax2.spines["left"].set_bounds(0.65, 0.92)
    ax2.spines["bottom"].set_bounds(1, 50)
    ax2.xaxis.set_major_locator(FixedLocator([1, 10, 20, 30, 40, 50]))
    ax2.yaxis.set_major_locator(FixedLocator([0.65, 0.70, 0.75, 0.80, 0.85, 0.90]))
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.yaxis.grid(True, color=GRID, lw=0.6, ls="-", zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("Epoch", labelpad=5, fontweight="bold")
    ax2.set_ylabel("Validation AUROC", labelpad=5, fontweight="bold")
    ax2.set_title("Validation curves (3 seeds)", loc="left", pad=9, color=INK, fontweight="bold")
    leg = ax2.legend(frameon=False, loc="lower right", handlelength=1.8)
    for t in leg.get_texts():
        t.set_fontweight("bold")
    ax2.annotate("b", xy=(0, 1), xycoords="axes fraction", xytext=(-36, 8),
                 textcoords="offset points", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color=INK)

    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig2_results_nature.{ext}"
        fig.savefig(out_path, dpi=600, facecolor="white")
        print(f"wrote {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
