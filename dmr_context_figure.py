#!/usr/bin/env python
"""Figure: direction of DMR changes from same-sample epigenomic context.

Reads the tables written by summarize_context_swap.py / context_baselines.py
and draws a five-panel figure for the unmasked-context DMR swap experiment.

Usage: python dmr_context_figure.py --dir deliverables/dmr_context_swap_2026-12-15
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from audit_panel_alignment import require_matplotlib_panel_alignment

WIDTH_MM = 180.0  # Nature single-column width
PNG_DPI = 600
W, H = WIDTH_MM / 25.4 * 72.0, 474.0

INK = "#203344"
BLUE = "#12698F"
ORANGE = "#BC502B"
GRAY = "#687985"
LIGHT = "#C9D2D9"
LBLUE = "#9FB0BC"
MID = "#6C93AA"
PEACH = "#E3A38F"
FILL_BLUE = "#DCEAF1"
FILL_ORANGE = "#F8E6DE"
FILL_GRAY = "#F1F3F4"
OCHRE = "#B8860B"

GROUPS = [("AMY", "5mC"), ("AMY", "5hmC"), ("HIP", "5mC"),
          ("HIP", "5hmC"), ("PFC", "5mC"), ("PFC", "5hmC")]
GLABEL = [f"{r}\n{m}" for r, m in GROUPS]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.labelsize": 5.6,
    "ytick.labelsize": 5.6,
    "axes.labelsize": 6.0,
    "legend.fontsize": 5.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 120,
})


def ax(x, y, w, h):
    """Add axes using top-left origin in points."""
    return fig.add_axes([x / W, 1.0 - (y + h) / H, w / W, h / H])


def blend(c1, c2, t):
    """Linear blend of two hex colours."""
    a = np.array(matplotlib.colors.to_rgb(c1))
    b = np.array(matplotlib.colors.to_rgb(c2))
    c = a + (b - a) * float(t)
    return tuple(c)


def acc_fill(v: float):
    """Orange below chance, white at 0.5, blue above chance."""
    t = float(np.clip((v - 0.5) / 0.15, -1.0, 1.0))
    if t >= 0:
        return blend("#FFFFFF", BLUE, 0.88 * t)
    return blend("#FFFFFF", ORANGE, 0.88 * (-t))


def main():
    global fig
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dpi-png", type=int, default=PNG_DPI)
    args = ap.parse_args()
    d = args.dir
    out = args.out or (d / "dmr_context")
    out.parent.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(d / "summary.tsv", sep="\t")
    naive = pd.read_csv(d / "naive_baselines.tsv", sep="\t")
    byo = pd.read_csv(d / "direction_by_other.tsv", sep="\t")

    def S(region, mark, cfg, col):
        r = summary[(summary.region == region) & (summary.mark == mark) & (summary.config == cfg)]
        return float(r[col].iloc[0])

    def NV(region, mark, pred, col):
        r = naive[(naive.region == region) & (naive.mark == mark) & (naive.predictor == pred)]
        return float(r[col].iloc[0])

    def BO(region, mark, state, cfg, col):
        r = byo[(byo.region == region) & (byo.mark == mark) &
                (byo.state == state) & (byo.config == cfg)]
        return float(r[col].iloc[0])

    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    ov = fig.add_axes([0, 0, 1, 1])
    ov.set_xlim(0, W)
    ov.set_ylim(H, 0)
    ov.axis("off")

    def T(x, y, s, size=5.6, color=INK, ha="left", va="center", weight="normal"):
        ov.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight)

    def letter(x, y, s):
        T(x, y, s, size=8.5, color=INK, weight="bold")

    # ------------------------------------------------------------------ panel a
    letter(2, 12, "a")
    T(14, 12, "Inputs by arm: identical DNA sequence, condition-matched or swapped context", size=6.6)

    arm_rows = [
        ("DNA only", ("mask", "mask", "mask", "mask")),
        ("ATAC only", ("mask", "mask", "own", "mask")),
        ("ATAC + RNA", ("mask", "mask", "own", "own")),
        ("RNA only", ("mask", "mask", "mask", "own")),
        ("Other mod only", ("mask", "own", "mask", "mask")),
        ("Matched (all own)", ("mask", "own", "own", "own")),
        ("Swap ATAC", ("mask", "own", "other", "own")),
        ("Swap RNA", ("mask", "own", "own", "other")),
        ("Swap other mod", ("mask", "other", "own", "own")),
        ("Swap all", ("mask", "other", "other", "other")),
    ]
    col_x = [124, 180, 236, 292]
    col_w = 52
    T(col_x[0] + col_w / 2, 21.5, "Target mod.", size=5.4, color=GRAY, ha="center")
    T(col_x[0] + col_w / 2, 28.2, "(masked)", size=5.2, color=GRAY, ha="center")
    for j, lab in enumerate(["Other mod.", "ATAC", "RNA"]):
        T(col_x[j + 1] + col_w / 2, 24, lab, size=5.6, color=INK, ha="center")
    y0 = 32
    for i, (lab, cells) in enumerate(arm_rows):
        ry = y0 + i * 8.0
        T(120, ry + 3.6, lab, size=5.8, color=INK, ha="right")
        for j, c in enumerate(cells):
            if c == "own":
                fc, tc, tx = FILL_BLUE, BLUE, "own"
            elif c == "other":
                fc, tc, tx = FILL_ORANGE, ORANGE, "other"
            else:
                fc, tc, tx = FILL_GRAY, GRAY, u"\u2013"
            ov.add_patch(Rectangle((col_x[j], ry), col_w, 7.2, facecolor=fc,
                                   edgecolor="white", linewidth=0.9))
            T(col_x[j] + col_w / 2, ry + 3.6, tx, size=5.4, color=tc, ha="center")

    fx = 356
    T(fx, 38, u"\u0394obs = Y_MC \u2212 Y_MW", size=6.2)
    T(fx, 50, u"\u0394pred = f(x_MC) \u2212 f(x_MW)", size=6.2)
    T(fx, 62, "concordant: same sign", size=6.0, color=GRAY)
    T(fx, 78, "MC = disease (CUMS); MW = control", size=5.4, color=GRAY)
    for k, (fc, tc, lab) in enumerate([
            (FILL_BLUE, BLUE, "own: condition-matched track"),
            (FILL_ORANGE, ORANGE, "other: opposite-condition track"),
            (FILL_GRAY, GRAY, u"\u2013 : track masked in every arm")]):
        ly = 92 + k * 9.5
        ov.add_patch(Rectangle((fx, ly - 2.6), 8, 5.4, facecolor=fc, edgecolor="white", linewidth=0.8))
        T(fx + 12, ly, lab, size=5.4, color=INK)

    # ------------------------------------------------------------------ panel b
    letter(2, 124, "b")
    T(14, 124, "Direction concordance of predicted vs observed changes", size=6.6)

    rows = [
        ("matched", "Matched (all own)"),
        ("other_only", "Other mod only"),
        ("swap_atac", "Swap ATAC"),
        ("swap_rna", "Swap RNA"),
        ("swap_other", "Swap other mod"),
        ("swap_all", "Swap all"),
        ("atac_only", "ATAC only"),
        ("atac_rna", "ATAC + RNA"),
        ("rna_only", "RNA only"),
        ("naive", "Rule: \u2212sign(\u0394other)"),
    ]
    bx0, bw = 84, 36.2
    # header
    for j, (r, m) in enumerate(GROUPS):
        cx = bx0 + bw * (j + 0.5)
        T(cx, 136, r, size=5.8, color=INK, ha="center")
        T(cx, 143, m, size=5.8, color=INK, ha="center")
        T(cx, 150, f"n={S(r, m, 'matched', 'N'):,.0f}", size=5.2, color=GRAY, ha="center")

    def cell(v):
        fc = acc_fill(v)
        lum = 0.299 * fc[0] + 0.587 * fc[1] + 0.114 * fc[2]
        tc = "white" if lum < 0.62 else INK
        return fc, tc

    y = 155.0
    for i, (cfg, lab) in enumerate(rows):
        if i in (6, 9):
            y += 2.6
        T(bx0 - 5, y + 5.4, lab, size=5.8, color=INK, ha="right")
        for j, (r, m) in enumerate(GROUPS):
            v = NV(r, m, "neg_obs_other", "balanced") if cfg == "naive" else S(r, m, cfg, "balanced")
            fc, tc = cell(v)
            ov.add_patch(Rectangle((bx0 + bw * j + 0.5, y), bw - 1.0, 10.6,
                                   facecolor=fc, edgecolor="white", linewidth=0.9))
            T(bx0 + bw * (j + 0.5), y + 5.4, f"{v:.2f}", size=5.5, color=tc, ha="center")
        y += 11.6
    T(2, y + 6, "DNA only (\u0394pred \u2261 0) omitted: no direction estimable. Rule row: DMRs with flat \u0394other excluded.",
      size=5.1, color=GRAY)
    T(2, y + 12, "Swap arms replace only the named track; every other track stays condition-matched.", size=5.1, color=GRAY)

    # ------------------------------------------------------------------ panel c
    letter(336, 124, "c")
    T(348, 124, "Concordance follows the other modification", size=6.6)
    ac = ax(348, 152, 152, 128)
    ac.set_xlim(-0.5, 5.5)
    ac.set_ylim(0.40, 0.86)
    states = [("other_opposite", BLUE), ("other_agree", PEACH), ("other_flat", GRAY)]
    for j, (r, m) in enumerate(GROUPS):
        for k, (st, c) in enumerate(states):
            v = BO(r, m, st, "matched", "balanced")
            x = j + (k - 1) * 0.24
            ac.plot([x, x], [0.5, v], color=c, lw=1.1, solid_capstyle="round", zorder=2)
            ac.scatter([x], [v], s=15, color=c, zorder=3, edgecolor="white", linewidth=0.5)
    ac.axhline(0.5, color=GRAY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    ac.set_xticks(range(6))
    ac.set_xticklabels(GLABEL, fontsize=5.4)
    ac.tick_params(axis="x", length=0, pad=2)
    ac.set_yticks([0.5, 0.6, 0.7, 0.8])
    ac.set_ylabel("Balanced accuracy", labelpad=2)
    for s in ("top", "right"):
        ac.spines[s].set_visible(False)
    ac.tick_params(axis="y", pad=1.5)
    ac.text(5.44, 0.507, "chance", fontsize=5.0, color=GRAY, ha="right", va="bottom")
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=3.6,
                      markerfacecolor=c, markeredgecolor="none")
               for lab, c in [("opposite", BLUE), ("agree", PEACH), ("flat", GRAY)]]
    ac.legend(handles, ["opposite", "agree", "flat"], title="\u0394other vs \u0394obs",
              loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=3, frameon=False,
              handletextpad=0.15, columnspacing=0.85, borderpad=0.0,
              fontsize=5.2, title_fontsize=5.2)

    # ------------------------------------------------------------------ panel d
    letter(2, 306, "d")
    T(14, 306, "Difference MAE and correlation (matched, ATAC, other, swap other)", size=6.6)
    d1 = ax(34, 318, 266, 62)
    arm_defs = [("dna", u"DNA only\u2020", LIGHT), ("atac_only", "ATAC only", LBLUE),
                ("other_only", "Other only", MID), ("matched", "Matched", BLUE),
                ("swap_other", "Swap other", ORANGE)]
    xs = np.arange(6)
    wbar = 0.155
    base = 8.5  # bars start at the visible axis floor (keeps PDF geometry inside axes)
    for k, (cfg, lab, c) in enumerate(arm_defs):
        vals = []
        for r, m in GROUPS:
            vals.append(S(r, m, "matched", "mean_abs_obs") if cfg == "dna"
                        else S(r, m, cfg, "mae_delta"))
        d1.bar(xs + (k - 2) * wbar, [v - base for v in vals], bottom=base, width=wbar * 0.88, color=c,
               edgecolor="white", linewidth=0.4, label=lab, zorder=2)
    d1.set_xlim(-0.5, 5.5)
    d1.set_ylim(base, 14.8)
    d1.set_yticks([9, 11, 13])
    d1.set_ylabel("MAE (pp)", labelpad=2)
    d1.set_xticks(xs)
    d1.set_xticklabels(GLABEL, fontsize=5.3)
    d1.tick_params(axis="x", length=0, pad=1.5)
    d1.tick_params(axis="y", pad=1.5)
    for s in ("top", "right"):
        d1.spines[s].set_visible(False)
    d1.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.14), ncol=5, frameon=False,
              handlelength=1.1, handletextpad=0.35, columnspacing=0.9, borderpad=0.0, fontsize=5.2)

    d2 = ax(34, 406, 266, 34)
    d2.set_xlim(-0.5, 5.5)
    d2.set_ylim(-0.46, 0.46)
    d2.axhline(0, color=GRAY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    for k, (cfg, c, lab) in enumerate([("atac_only", LBLUE, "ATAC only"),
                                       ("matched", BLUE, "Matched"),
                                       ("swap_other", ORANGE, "Swap other")]):
        vals = [S(r, m, cfg, "r") for r, m in GROUPS]
        d2.scatter(xs + (k - 1) * 0.17, vals, s=13, color=c, zorder=3,
                   edgecolor="white", linewidth=0.4, label=lab)
    d2.set_yticks([-0.4, 0, 0.4])
    d2.set_yticklabels([u"\u22120.4", "0", "0.4"])
    d2.set_ylabel("Pearson r", labelpad=2)
    d2.set_xticks(xs)
    d2.set_xticklabels([])
    d2.tick_params(axis="x", length=0)
    d2.tick_params(axis="y", pad=1.5)
    for s in ("top", "right"):
        d2.spines[s].set_visible(False)
    # ------------------------------------------------------------------ panel e
    letter(336, 306, "e")
    T(348, 306, "Matched context is closer to own truth", size=6.6)
    ae = ax(348, 318, 152, 122)
    e_arms = [("swap_atac", "Swap ATAC", LBLUE), ("swap_rna", "Swap RNA", LIGHT),
              ("swap_other", "Swap other", ORANGE), ("swap_all", "Swap all", PEACH)]
    we = 0.19
    for k, (cfg, lab, c) in enumerate(e_arms):
        vals = [S(r, m, cfg, "closer_frac_MW") for r, m in GROUPS]
        xx = xs + (k - 1.5) * we
        for x, v in zip(xx, vals):
            ae.plot([x, x], [0.5, v], color=c, lw=1.1, solid_capstyle="round", zorder=2)
            ae.scatter([x], [v], s=14, color=c, zorder=3, edgecolor="white", linewidth=0.5)
    ae.axhline(0.5, color=GRAY, lw=0.6, ls=(0, (2.5, 2)), zorder=1)
    ae.set_xlim(-0.5, 5.5)
    ae.set_ylim(0.44, 0.66)
    ae.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65])
    ae.set_ylabel("Fraction matched closer", labelpad=2)
    ae.set_xticks(xs)
    ae.set_xticklabels(GLABEL, fontsize=5.3)
    ae.tick_params(axis="x", length=0, pad=1.5)
    ae.tick_params(axis="y", pad=1.5)
    for s in ("top", "right"):
        ae.spines[s].set_visible(False)
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=3.6,
                      markerfacecolor=c, markeredgecolor="none")
               for _, lab, c in e_arms]
    ae.legend(handles, [lab for _, lab, _ in e_arms],
              loc="upper left", bbox_to_anchor=(-0.02, 0.995), ncol=4, frameon=False,
              handletextpad=0.12, columnspacing=0.55, borderpad=0.0, fontsize=5.0)

    # ---------------------------------------------------------------- footers
    fy = 448
    T(2, fy, "Own = condition-matched track (MW or MC); other = track from the opposite condition. Target modification masked in every arm; CpG set fixed per DMR.",
      size=5.2, color=GRAY)
    T(2, fy + 6, u"\u0394obs = Y_MC \u2212 Y_MW; \u0394pred = f(x_MC) \u2212 f(x_MW); concordant = same sign. Balanced accuracy = mean up/down recall (chance 0.50).",
      size=5.2, color=GRAY)
    T(2, fy + 12, u"\u2020 DNA only has \u0394pred \u2261 0, so its \u0394MAE equals mean|\u0394obs| and r is undefined. Panel c: matched arm, DMRs split by measured \u0394other.",
      size=5.2, color=GRAY)
    T(2, fy + 18, "Panel e: fraction of DMRs where the matched arm's prediction is closer to the same-condition measurement than the swapped arm's; >0.5 = same-sample context helps.",
      size=5.2, color=GRAY)

    qa = out.parent / "qa"
    qa.mkdir(exist_ok=True)
    require_matplotlib_panel_alignment(
        fig, axes=[ac, d1, d2, ae], panel_ids=["c", "d1", "d2", "e"],
        column_groups=[["c", "e"], ["d1", "d2"]],
        json_out=qa / "alignment.json", strict=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    fig.savefig(out.with_suffix(".png"), dpi=args.dpi_png)
    print(f"wrote {out}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
