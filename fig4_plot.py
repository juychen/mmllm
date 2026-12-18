"""Render an audited MW51E pilot figure from the frozen POOL6 results."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pysam
from audit_panel_alignment import require_matplotlib_panel_alignment

from fig4_screen import BRAINS, FLANK, LABELS, WIDTH

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.5,
    "xtick.major.width": .5, "ytick.major.width": .5, "legend.frameon": False,
    "text.color": "#203344", "axes.labelcolor": "#203344", "axes.edgecolor": "#617283",
    "xtick.color": "#394D5E", "ytick.color": "#394D5E", "savefig.facecolor": "white",
})
INK, BLUE, ORANGE, GRAY = "#203344", "#12698F", "#BC502B", "#687985"
WIDTH_MM = 180
W, H = WIDTH_MM * 72 / 25.4, 646  # points
ORDER = ["A", "C", "D", "E", "F", "swap_ATAC", "swap_5mC", "swap_both"]
NAMES = ["DNA only", "ATAC", "Flanking 5mC", "Matched", "Full 5mC + ATAC",
         "Swap ATAC", "Swap 5mC", "Swap both"]


def text(fig, x, y, s, **kwargs):
    fig.text(x/W, 1-y/H, s, va="center", **kwargs)


def header(fig, y, code, title):
    text(fig, 7, y, code, weight="bold", fontsize=11)
    text(fig, 23, y, title, weight="bold", fontsize=8.7)


def axis(fig, name, x, y, w, h):
    return fig.add_axes([x/W, 1-(y+h)/H, w/W, h/H], label=name)


def tracks(fig, folder, regions, sites):
    rep = regions[regions.representative].set_index("brain").loc[list(BRAINS)]
    row = rep.iloc[0]
    start = row.start0
    points = sites[(sites.chrom == row.chrom) & (sites.start0 == start)]
    header(fig, 12, "f", f"MW51E    {row.chrom}:{start:,}–{row.end0:,}    ·    {row.n_cpg} shared CpGs")
    m, a = np.load(folder / "tracks.npz")[f"MW51E_{start}"]
    ref = json.loads((folder / "inference.json").read_text())["genome"]
    with pysam.FastaFile(ref) as fasta:
        seq = fasta.fetch(row.chrom, start-250, start+751).upper()
    positions = [i-250 for i in range(1000) if seq[i:i+2] == "CG"]
    x = np.arange(-250, 750)
    ix = x + FLANK
    axes = []
    text(fig, 73, 31, "DNA  /  CpG", ha="right", fontsize=6.5)
    refax = axis(fig, "dna", 83, 27, 333, 8)
    refax.set(xlim=(-250, 750), ylim=(0, 1))
    refax.axhline(.5, color=GRAY, lw=.6)
    refax.vlines(positions, .1, .9, color=INK, lw=.7)
    refax.set_axis_off()
    text(fig, 462, 30, "Mean 5hmC (%)", ha="center", weight="bold")
    handles = [Line2D([], [], marker="o", color=INK, markersize=3.1, ls="none", label="Observed"),
               Line2D([], [], marker="o", color=ORANGE, mfc="none", markersize=4.3, ls="none", label="Matched")]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.99, 1-12/H),
               ncol=2, handletextpad=.1, columnspacing=.8)
    for i, brain in enumerate(BRAINS):
        y = 40 + i*62
        text(fig, 8, y+26, brain, fontsize=8, weight="bold")
        for k, (label, offset, height, limit) in enumerate([
                ("ATAC", 0, 11, (0, 1.02)), ("5mC", 14, 11, (0, 100)), ("5hmC", 28, 26, (-3, 33))]):
            ax = axis(fig, f"f{i}{k}", 83, y+offset, 333, height)
            axes.append(ax)
            text(fig, 68, y+offset+height/2, label if k == 0 else label+" (%)", ha="right", fontsize=6.5)
            if k < 2:
                ax.set_yticks([0, 1 if k == 0 else 100])
                ax.tick_params(axis="y", length=0, labelsize=5.5, pad=1)
            ax.set(xlim=(-250, 750), ylim=limit, xticks=[], yticks=[])
            ax.axvspan(0, WIDTH, color="#EDF3F7", lw=0, zorder=-5)
            ax.spines[["bottom", "left"]].set_visible(False)
            ax.axhline(0, lw=.4, color="#BBC6CD", zorder=-2)
            if k == 0:
                ax.fill_between(x, a[i, ix], step="mid", lw=0, color=BLUE)
            elif k == 1:
                keep = ((x < 0) | (x >= WIDTH)) & (m[i, ix] > 0)
                ax.vlines(x[keep], 0, m[i, ix][keep], lw=.85, color=GRAY)
                ax.text(250, 52, "Masked", fontsize=6, color=GRAY, ha="center", va="center")
            else:
                group = points[points.brain == brain]
                at = group.pos0 - start
                ax.scatter(at, group.obs, s=8, c=INK, edgecolors="none", zorder=3)
                ax.scatter(at, group.E, s=17, facecolors="none", edgecolors=ORANGE, lw=.85, zorder=4)
                ax.set_yticks([0, 30], ["0", "30"])
                ax.tick_params(axis="y", length=0, labelsize=5.5, pad=1)
                if i == 2:
                    ax.set_xticks([-250, 0, 250, 500, 750])
                    ax.tick_params(axis="x", labelsize=6.5, pad=2, length=2)
                    ax.set_xlabel("Position relative to the start of the 500 bp target (bp)", labelpad=2)
        for j, (col, color) in enumerate([("obs", INK), ("E", ORANGE)]):
            text(fig, 442+j*39, y+40, f"{rep.loc[brain, col]:.2f}", ha="center", color=color, weight="bold")
    return axes


def heatmaps(fig, folder, regions):
    header(fig, 256, "g", "Brain-region differences on the same reference sequence")
    text(fig, 502, 256, "MW51E   ·   discovery order", ha="right", fontsize=7, color=GRAY)
    pilot = pd.read_csv(folder.parent / "pilot.tsv", sep="\t")
    order = pilot[pilot.pilot.isin(["candidate", "stable"])].copy()
    order["rank"] = order.label.map({v: i for i, v in enumerate((*LABELS, "stable"))})
    order = order.sort_values(["rank", "effect", "chrom", "start0"], ascending=[True, False, True, True])
    index = pd.MultiIndex.from_frame(order[["chrom", "start0"]])
    cmap = LinearSegmentedColormap.from_list("deviation", ["#185387", "#F8F8F6", "#B63C20"])
    axes, export = [], order[["chrom", "start0", "label"]].copy()
    top, height = 292, 133
    categories = order.label.value_counts(sort=False)
    for j, (arm, title) in enumerate([("obs", "Observed"), ("A", "DNA only"),
                                      ("E", "Matched"), ("swap_both_1", "Both swapped")]):
        mat = regions.pivot(index=["chrom", "start0"], columns="brain", values=arm).loc[index, list(BRAINS)]
        values = mat.to_numpy()
        centered = values - values.mean(axis=1, keepdims=True)
        if not np.isfinite(centered).all() or np.abs(centered).max() > 18:
            raise ValueError("Missing heatmap rows or inadequate color limits")
        export[[f"{arm}_{b}" for b in BRAINS]] = centered
        left = 66 + 95*j
        ax = axis(fig, f"g{j}", left, top, 83, height)
        axes.append(ax)
        text(fig, left+41.5, 273, title, ha="center", fontsize=7.5, weight="bold")
        ax.pcolormesh(centered, cmap=cmap, vmin=-18, vmax=18, shading="flat", edgecolors="none")
        ax.set(xticks=np.arange(3)+.5, xticklabels=BRAINS, yticks=[], ylim=(len(order), 0))
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=6.5, pad=2)
        ax.spines[:].set_visible(False)
        for p in categories.cumsum().iloc[:-1]:
            ax.axhline(p, color="#8899A6", lw=.5)
    # Keep single-row discovery strata intact and group their labels to avoid overlap.
    sizes = [categories.get("AMY_high", 0), len(order)-categories.get("AMY_high", 0)-categories["stable"],
             categories["stable"]]
    for k, (size, name) in enumerate(zip(sizes, ["AMY high", "Other hits", "Stable in screen"])):
        text(fig, 61, top+height*(sum(sizes[:k])+size/2)/len(order), f"{name} ({size})", fontsize=6.5, ha="right")
    cax = axis(fig, "scale", 454, top+8, 7, height-16)
    bar = fig.colorbar(axes[-1].collections[0], cax=cax, ticks=[-18, -9, 0, 9, 18])
    bar.ax.tick_params(length=2, pad=2, labelsize=6)
    bar.outline.set_visible(False)
    bar.set_label("5hmC minus row mean (pp)", labelpad=4)
    export.to_csv(folder / "heatmap.tsv", sep="\t", index=False, float_format="%.8g")
    return axes


def contrasts(fig, folder):
    stats = pd.read_csv(folder / "metrics.tsv", sep="\t")
    stats = stats[stats["sample"] == "MW51E"].set_index(["subset", "arm"])
    header(fig, 446, "h", "Error in pairwise 5hmC differences")
    text(fig, 502, 446, "Means and 95% genomic block intervals", color=GRAY, ha="right")
    ax = axis(fig, "h0", 87, 483, 188, 126)
    paired = axis(fig, "h1", 310, 483, 188, 126)
    y = np.arange(len(ORDER))
    for panel in (ax, paired):
        panel.set_ylim(len(ORDER)-.5, -.5)
        panel.set_yticks(y)
        panel.tick_params(axis="y", length=0, pad=4)
        panel.tick_params(axis="x", length=2, pad=2)
        panel.spines["left"].set_visible(False)
        panel.axhspan(2.5, 3.5, lw=0, color="#EDF3F7", zorder=-3)
        panel.grid(axis="x", color="#DDE4E9", lw=.45, zorder=-2)
        panel.set_axisbelow(True)
    ax.set_yticklabels(NAMES)
    paired.set_yticklabels([])
    ax.set(xlim=(-.3, 15.3), xticks=[0, 3, 6, 9, 12, 15], xlabel="Mean absolute error (pp)")
    paired.set(xlim=(-3.3, 7), xticks=[-3, 0, 3, 6], xlabel="MAE minus matched MAE (pp)")
    paired.axvline(0, lw=.8, color=GRAY)
    for i, (group, title, color, marker) in enumerate([("candidate", "Candidates", BLUE, "o"),
            ("stable", "Screen-stable", ORANGE, "s"), ("random", "Random", GRAY, "^")]):
        g = stats.loc[group].loc[ORDER]
        x = g.delta_mae.to_numpy()
        ax.errorbar(x, y+(i-1)*.244, xerr=[x-g.delta_mae_lo, g.delta_mae_hi-x], fmt=marker,
                    markersize=3, lw=.8, color=color, label=f"{title} ({g.n.iloc[0]})")
        if group == "candidate":
            x = g.excess_vs_E.to_numpy()
            paired.errorbar(x, y, xerr=[x-g.excess_vs_E_lo, g.excess_vs_E_hi-x], fmt="o",
                            markersize=3.4, lw=1, color=BLUE)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.056), ncol=3, fontsize=6.5,
              columnspacing=1, handlelength=1, handletextpad=.45, borderaxespad=0)
    text(fig, 404, 469, "Paired differences in candidate regions", ha="center", weight="bold")
    return [ax, paired]


def main(folder):
    def table(name):
        d = pd.read_csv(folder / f"{name}.tsv", sep="\t")
        return d[d["sample"] == "MW51E"]
    regions = table("regions")
    fig = plt.figure(figsize=(W/72, H/72))
    f = tracks(fig, folder, regions, table("sites"))
    g = heatmaps(fig, folder, regions)
    h = contrasts(fig, folder)
    qa = folder / "qa"
    qa.mkdir(exist_ok=True)
    ids = [a.get_label() for a in f+g+h]
    require_matplotlib_panel_alignment(fig, axes=f+g+h, panel_ids=ids,
        row_groups=[ids[9:13], ids[13:]], column_groups=[ids[j:9:3] for j in range(3)],
        json_out=qa / "alignment.json", strict=True)
    fig.savefig(folder / "fig4f-h.svg")
    fig.savefig(folder / "fig4f-h.pdf")
    fig.savefig(folder / "fig4f-h.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
