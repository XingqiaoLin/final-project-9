#!/usr/bin/env python3
"""Nature-style Figure 1: benchmark entity overlap and 2D baseline OOD drop.

Preserves the original color palette (#e08a7d coral, #7b9fd4 blue) while
upgrading typography, layout, error representation, and 600-dpi / vector output.
Reads committed 50-epoch masked-normalization 2D DrugBAN runs from
results/runs_planb/biosnap_cluster/drugban_matched_maskednorm (seeds 1-3)
and overlap statistics from report/numbers.json (when present).
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.0,
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.5,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#262626",
    "axes.labelcolor": "#1A1A1A",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.color": "#262626",
    "ytick.color": "#262626",
    "xtick.major.size": 2.5,
    "xtick.major.width": 0.65,
    "xtick.major.pad": 2.5,
    "ytick.major.size": 2.5,
    "ytick.major.width": 0.65,
    "ytick.major.pad": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 6.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/runs_planb/biosnap_cluster/drugban_matched_maskednorm"
NUMBERS_PATH = ROOT / "report/numbers.json"
OUT_DIR = ROOT / "report/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORAL = "#e08a7d"
CORAL_EDGE = "#a65c52"
BLUE = "#7b9fd4"
BLUE_EDGE = "#466899"
INK = "#1A1A1A"
MUTED = "#5C6670"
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
            rows = [
                (DISPLAY_NAME[(r["dataset"], r["split"])], float(r["both_seen"]) * 100.0)
                for r in raw
            ]
            # Sort ascending so highest overlap sits at top of horizontal bar plot.
            order = [
                "BioSNAP cluster",
                "BindingDB cluster",
                "Human cold",
                "Human random",
                "BindingDB random",
                "BioSNAP random",
            ]
            lookup = dict(rows)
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

    val_scores = np.array(val_scores)
    test_scores = np.array(test_scores)
    mv, sv = val_scores.mean(), val_scores.std(ddof=1)
    mt, st = test_scores.mean(), test_scores.std(ddof=1)
    drop = mv - mt

    fig = plt.figure(figsize=(183 * MM, 64 * MM), facecolor="white")
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.38, 1.0],
        left=0.145, right=0.985, top=0.845, bottom=0.195, wspace=0.33,
    )

    # Panel a: Entity overlap
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("white")

    names = [x[0] for x in overlap]
    vals = [x[1] for x in overlap]
    ys = np.arange(len(overlap))

    for y, val in zip(ys, vals):
        fc, ec = (CORAL, CORAL_EDGE) if val >= 80 else (BLUE, BLUE_EDGE)
        if val > 0:
            ax1.barh(y, val, height=0.56, color=fc, edgecolor=ec, linewidth=0.65, zorder=3)
            ax1.text(val + 2.0, y, f"{val:.1f}%", va="center", ha="left", fontsize=6.5, color=INK)
        else:
            ax1.text(2.2, y, "0.0%", va="center", ha="left", fontsize=6.5, color=MUTED)

    ax1.plot([0, 100], [2.5, 2.5], color="#CBD5E1", lw=0.65, ls="--", zorder=2)
    ax1.text(100, 2.72, "In-domain", ha="right", va="bottom", fontsize=5.8, color=MUTED, style="italic")
    ax1.text(100, 2.26, "Unseen drug & target", ha="right", va="top", fontsize=5.8, color=MUTED, style="italic")

    ax1.set_yticks(ys)
    ax1.set_yticklabels(names)
    ax1.set_xlim(0, 112)
    ax1.set_ylim(-0.55, 5.55)
    ax1.spines["bottom"].set_bounds(0, 100)
    ax1.spines["left"].set_bounds(0, 5)
    ax1.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    ax1.xaxis.grid(True, color=GRID, lw=0.55, ls="-", zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Test pairs with both drug and protein seen in training (%)", labelpad=4)
    ax1.xaxis.set_label_coords(50 / 112, -0.175)
    ax1.set_title("Entity overlap across benchmark splits", loc="left", pad=8, color=INK)
    ax1.annotate("a", xy=(0, 1), xycoords="axes fraction", xytext=(-59, 7),
                 textcoords="offset points", fontsize=9.5, fontweight="bold", ha="left", va="bottom", color=INK)

    # Panel b: 2D baseline collapse
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("white")

    for v, t in zip(val_scores, test_scores):
        ax2.plot([0, 1], [v, t], "-", color=BLUE, alpha=0.45, lw=1.05, zorder=2)
        ax2.plot([0, 1], [v, t], "o", color=BLUE, ms=3.5, mec="white", mew=0.55, alpha=0.85, zorder=3)

    ax2.plot([0, 1], [mv, mt], "-", color=BLUE_EDGE, lw=2.0, zorder=4)
    ax2.errorbar(
        [0, 1], [mv, mt], yerr=[sv, st],
        fmt="o", color=BLUE, mec=BLUE_EDGE, mew=0.95, ms=5.0,
        ecolor=BLUE_EDGE, elinewidth=1.0, capsize=2.6, capthick=0.85, zorder=5,
    )

    ax2.text(0.0, mv + 0.018, f"{mv:.3f} ± {sv:.3f}", ha="center", va="bottom",
             fontsize=6.5, color=INK, fontweight="bold")
    ax2.text(1.07, mt, f"{mt:.3f}\n± {st:.3f}", ha="left", va="center",
             fontsize=6.5, color=INK, fontweight="bold", linespacing=1.15)

    ax2.annotate(
        f"Δ = −{drop:.3f} AUROC",
        xy=(0.50, (mv + mt) / 2 + 0.005),
        xytext=(0.74, 0.855),
        ha="center", va="center",
        fontsize=6.7, fontweight="bold", color=CORAL_EDGE,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FDF4F3", edgecolor=CORAL, linewidth=0.65),
        arrowprops=dict(arrowstyle="-|>", color=CORAL_EDGE, lw=0.75, mutation_scale=7,
                        connectionstyle="arc3,rad=0.15"),
        zorder=6,
    )

    handles = [
        Line2D([0], [0], color=BLUE_EDGE, lw=1.8, marker="o", ms=4.5, mfc=BLUE, mec=BLUE_EDGE, mew=0.85, label="Mean ± s.d."),
        Line2D([0], [0], color=BLUE, alpha=0.55, lw=1.0, marker="o", ms=3.3, mfc=BLUE, mec="white", mew=0.5, label="Seeds (n = 3)"),
    ]
    ax2.legend(handles=handles, loc="lower left", frameon=False, handlelength=1.8,
               borderaxespad=0.3, handletextpad=0.5, labelspacing=0.35)

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Validation\n(in-domain)", "Test\n(unseen drug & target)"])
    ax2.set_xlim(-0.28, 1.44)
    ax2.set_ylim(0.58, 0.96)
    ax2.spines["left"].set_bounds(0.60, 0.95)
    ax2.spines["bottom"].set_bounds(0, 1)
    ax2.yaxis.set_major_locator(FixedLocator([0.60, 0.70, 0.80, 0.90]))
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.yaxis.grid(True, color=GRID, lw=0.55, ls="-", zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_ylabel("AUROC", labelpad=4)
    ax2.set_title("2D baseline drop on BioSNAP cluster", loc="left", pad=8, color=INK)
    ax2.annotate("b", xy=(0, 1), xycoords="axes fraction", xytext=(-34, 7),
                 textcoords="offset points", fontsize=9.5, fontweight="bold", ha="left", va="bottom", color=INK)

    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig1_split_audit_nature.{ext}"
        fig.savefig(out_path, dpi=600, facecolor="white")
        print(f"wrote {out_path.relative_to(ROOT)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
