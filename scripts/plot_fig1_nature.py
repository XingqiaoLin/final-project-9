#!/usr/bin/env python3
"""Clean, bold Figure 1: benchmark entity overlap and 2D baseline OOD drop.

Reads 50-epoch masked-normalization 2D DrugBAN runs from
results/runs_planb/biosnap_cluster/drugban_matched_maskednorm (seeds 1-3)
and overlap statistics from report/numbers.json (when present).
"""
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
    "xtick.labelsize": 7.0,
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
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/runs_planb/biosnap_cluster/drugban_matched_maskednorm"
if not RUNS.exists():
    RUNS = ROOT / "runs_planb/biosnap_cluster/drugban_matched_maskednorm"
NUMBERS_PATH = ROOT / "report/numbers.json"
OUT_DIR = ROOT / "report/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORAL = "#e08a7d"
BLUE = "#7b9fd4"
INK = "#111827"
GRID = "#E5E8EC"
MM = 1.0 / 25.4

DISPLAY_NAME = {
    ("biosnap", "cluster"): "BioSNAP cluster",
    ("bindingdb", "cluster"): "BindingDB cluster",
    ("human", "cold"): "Human cold",
    ("human", "random"): "Human random",
    ("bindingdb", "random"): "BindingDB random",
    ("biosnap", "random"): "BioSNAP random",
}


def load_overlap():
    if NUMBERS_PATH.exists():
        raw = json.loads(NUMBERS_PATH.read_text()).get("overlap", [])
        if raw:
            lookup = {
                DISPLAY_NAME[(r["dataset"], r["split"])]: float(r["both_seen"]) * 100.0
                for r in raw
            }
            order = [
                "BioSNAP cluster",
                "BindingDB cluster",
                "Human cold",
                "Human random",
                "BindingDB random",
                "BioSNAP random",
            ]
            return [(name, lookup[name]) for name in order]
    return [
        ("BioSNAP cluster", 0.0),
        ("BindingDB cluster", 0.0),
        ("Human cold", 0.0),
        ("Human random", 49.5),
        ("BindingDB random", 86.9),
        ("BioSNAP random", 97.4),
    ]


def main():
    overlap = load_overlap()
    val_scores, test_scores = [], []
    for seed in (1, 2, 3):
        d = json.loads((RUNS / f"seed_{seed}/results.json").read_text())
        val_scores.append(d["validation"]["auroc"])
        test_scores.append(d["test"]["auroc"])

    fig = plt.figure(figsize=(183 * MM, 64 * MM), facecolor="white")
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.35, 1.0],
        left=0.155, right=0.965, top=0.845, bottom=0.205, wspace=0.32,
    )

    # Panel a: Entity overlap
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("white")

    names = [x[0] for x in overlap]
    vals = [x[1] for x in overlap]
    ys = np.arange(len(overlap))
    colors = [CORAL if v >= 80 else BLUE for v in vals]

    ax1.barh(ys, vals, height=0.60, color=colors, edgecolor="none", zorder=3)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(names, fontweight="bold")
    ax1.set_xlim(0, 105)
    ax1.set_ylim(-0.55, 5.55)
    ax1.spines["bottom"].set_bounds(0, 100)
    ax1.spines["left"].set_bounds(0, 5)
    ax1.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    ax1.xaxis.grid(True, color=GRID, lw=0.6, ls="-", zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Test pairs with both entities in training (%)", labelpad=5, fontweight="bold")
    ax1.set_title("Entity overlap across splits", loc="left", pad=9, color=INK, fontweight="bold")
    ax1.annotate("a", xy=(0, 1), xycoords="axes fraction", xytext=(-62, 8),
                 textcoords="offset points", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color=INK)

    # Panel b: 2D baseline OOD drop
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("white")

    for v, t in zip(val_scores, test_scores):
        ax2.plot([0, 1], [v, t], "-o", color=BLUE, lw=1.8, ms=5.0, alpha=0.88, zorder=3)

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Validation\n(in-domain)", "Test\n(unseen drug & target)"], fontweight="bold")
    ax2.set_xlim(-0.32, 1.32)
    ax2.set_ylim(0.58, 0.94)
    ax2.spines["left"].set_bounds(0.60, 0.92)
    ax2.spines["bottom"].set_bounds(0, 1)
    ax2.yaxis.set_major_locator(FixedLocator([0.60, 0.70, 0.80, 0.90]))
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.yaxis.grid(True, color=GRID, lw=0.6, ls="-", zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_ylabel("AUROC", labelpad=5, fontweight="bold")
    ax2.set_title("2D baseline, BioSNAP cluster", loc="left", pad=9, color=INK, fontweight="bold")
    ax2.annotate("b", xy=(0, 1), xycoords="axes fraction", xytext=(-35, 8),
                 textcoords="offset points", fontsize=10.0, fontweight="bold", ha="left", va="bottom", color=INK)

    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig1_split_audit_nature.{ext}"
        fig.savefig(out_path, dpi=600, facecolor="white")
        print(f"wrote {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
