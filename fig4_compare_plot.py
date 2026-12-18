#!/usr/bin/env python
"""4-panel comparison of 5mC-target vs 5hmC-target three-brain pilot.

Reads fig4_compare_data.tsv (long format: panel, x, series, value) and writes
fig4m_compare.{png,pdf,svg} into the directory given by --out (default: here).
Panel a,b: delta-MAE per arm (candidate windows). Panel c: pairwise sign
concordance (E / swap-other / swap-both / majority-sign baseline). Panel d:
extreme-brain accuracy (E / swap-other / swap-both / majority baseline).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent

INK = "#203344"
ORANGE = "#BC502B"
BLUE = "#12698F"
PEACH = "#E4A790"
LBLUE = "#8FB0C4"
LIGHT = "#C9D2D9"
GRAY = "#687985"

MM = 1 / 25.4
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 6.5,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "savefig.facecolor": "white",
    }
)

ARMS = ["A", "C", "D", "E", "F", "swap_both"]
ARM_LABELS = ["DNA\nonly", "+ATAC", "+flank\nother", "matched", "+full\nother", "swap\nboth"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "fig4_compare_data.tsv"))
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args()
    d = pd.read_csv(args.data, sep="\t")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(180 * MM, 122 * MM))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.985,
        top=0.905,
        bottom=0.115,
        hspace=0.46,
        wspace=0.28,
    )
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])

    # ---- top: delta MAE per arm ----
    for ax, smp, title, nlab, letter in [
        (axa, "MW51E", "MW51E", "n = 14 (5mC) / 27 (5hmC)", "a"),
        (axb, "MC39B", "MC39B", "n = 7 (5mC) / 16 (5hmC)", "b"),
    ]:
        x = np.arange(len(ARMS))
        w = 0.34
        for k, (tg, col) in enumerate([("5mC", ORANGE), ("5hmC", BLUE)]):
            vals = []
            for a in ARMS:
                row = d[(d.panel == "dmae") & (d.x == f"{smp}|{a}") & (d.series == tg)]
                vals.append(float(row.value.iloc[0]) if len(row) else np.nan)
            off = (k - 0.5) * w
            ax.bar(x + off, vals, w * 0.92, color=col, edgecolor="white", linewidth=0.4, zorder=3)
            for xi, v in zip(x + off, vals):
                ax.text(xi, v + 0.30, f"{v:.1f}", ha="center", va="bottom", fontsize=5.0, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(ARM_LABELS, fontsize=5.4)
        ax.set_ylabel("ΔMAE (pp, lower = better)", fontsize=6.3)
        ax.set_ylim(0, 19.5)
        ax.set_title(f"{title}  ({nlab})", fontsize=6.8, color=INK, pad=4)
        ax.axhline(0, color=INK, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=5.6)
        ax.text(-0.13, 1.05, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)
    # target legend for top row
    axb.legend(
        handles=[
            Patch(facecolor=ORANGE, edgecolor="white", label="5mC target"),
            Patch(facecolor=BLUE, edgecolor="white", label="5hmC target"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        fontsize=5.6,
        handlelength=1.2,
        borderaxespad=0.0,
    )

    # ---- bottom: direction metrics ----
    groups = [("5mC", "MW51E"), ("5mC", "MC39B"), ("5hmC", "MW51E"), ("5hmC", "MC39B")]
    glabels = ["5mC\nMW51E", "5mC\nMC39B", "5hmC\nMW51E", "5hmC\nMC39B"]
    arms_b = ["E", "swap_other", "swap_both", "majority"]
    leg = ["matched (E)", "swap other mark", "swap both", "majority baseline"]
    x = np.arange(len(groups))
    w = 0.19
    for ax, panel, ylabel, chance, letter, ylim in [
        (axc, "conc", "Pairwise sign concordance", 0.5, "c", (0, 1.06)),
        (axd, "acc", "Extreme-brain accuracy", 1 / 3, "d", (0, 1.06)),
    ]:
        for k, a in enumerate(arms_b):
            vals = []
            for tg, smp in groups:
                row = d[(d.panel == panel) & (d.x == smp) & (d.series == f"{tg}|{a}")]
                vals.append(float(row.value.iloc[0]) if len(row) else np.nan)
            for gi, ((tg, smp), v) in enumerate(zip(groups, vals)):
                if a == "E":
                    col = ORANGE if tg == "5mC" else BLUE
                elif a == "swap_other":
                    col = PEACH if tg == "5mC" else LBLUE
                elif a == "swap_both":
                    col = LIGHT
                else:
                    col = GRAY
                xi = x[gi] + (k - 1.5) * w
                ax.bar(xi, v, w * 0.92, color=col, edgecolor="white", linewidth=0.4, zorder=3,
                       hatch="///" if a == "majority" and False else None)
        ax.axhline(chance, color=GRAY, lw=0.7, ls=(0, (3, 2)), zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(glabels, fontsize=5.6)
        ax.set_xlim(-0.62, 3.62)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=6.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=5.6)
        ax.text(-0.13, 1.05, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)
    fig.legend(
        handles=[
            Patch(facecolor=GRAY, edgecolor="white", label=leg[3]),
            Patch(facecolor=LIGHT, edgecolor="white", label=leg[2]),
            Patch(facecolor=PEACH, edgecolor="white", label="swap other (5mC target)"),
            Patch(facecolor=LBLUE, edgecolor="white", label="swap other (5hmC target)"),
            Patch(facecolor=ORANGE, edgecolor="white", label="matched (5mC target)"),
            Patch(facecolor=BLUE, edgecolor="white", label="matched (5hmC target)"),
        ],
        loc="center",
        bbox_to_anchor=(0.535, 0.502),
        frameon=False,
        fontsize=5.0,
        handlelength=1.1,
        labelspacing=0.25,
        ncol=3,
        columnspacing=1.0,
    )

    fig.text(
        0.085,
        0.012,
        "Candidate windows only; ΔMAE = mean absolute error of the three pairwise brain-region differences.\n"
        "Dashed lines: chance (0.50 sign, 0.33 accuracy). Majority baselines: sign = majority pairwise sign; accuracy = always AMY.",
        fontsize=4.9,
        color=GRAY,
        ha="left",
        va="bottom",
        linespacing=1.5,
    )
    for ext, dpi in [("png", 600), ("pdf", None), ("svg", None)]:
        fig.savefig(out / f"fig4m_compare.{ext}", dpi=dpi)
    plt.close(fig)
    print("wrote", out / "fig4m_compare.png")


if __name__ == "__main__":
    main()
