"""Figure for the 6-pooled-unit three-brain DhMR experiment (5hmC + 5mC).

Reads tables from --dir (default deliverables/fig4_pool6_6unit) and writes
fig4_6unit.{pdf,png,svg} in the same directory.  ASCII-only labels.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path.home() / ".codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

INK = "#203344"
BLUE = "#12698F"
ORANGE = "#BC502B"
GRAY = "#687985"
LBLUE = "#9FB0BC"
GREEN = "#3B7A57"
GOLD = "#C89B3C"
GRID = "#DDE3E8"

W_MM = 180.0
MM_TO_PT = 72.0 / 25.4
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 6.2,
    "axes.titlesize": 6.9,
    "axes.labelsize": 6.4,
    "axes.linewidth": 0.55,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.8,
    "legend.fontsize": 5.5,
    "axes.edgecolor": INK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

ARM_LABEL = {
    "A": "DNA only (A)", "C": "ATAC only (C)", "D": "5mC flank (D)",
    "E": "ATAC + 5mC flank (E)", "F": "ATAC + 5mC centre (F)",
    "swap_ATAC_r1": "swap ATAC (r1)", "swap_ATAC_r2": "swap ATAC (r2)",
    "swap_other_r1": "swap other mod (r1)", "swap_other_r2": "swap other mod (r2)",
    "swap_both_r1": "swap both (r1)", "swap_both_r2": "swap both (r2)",
    "swap_ATAC_cond": "swap ATAC, cond", "swap_other_cond": "swap other, cond",
    "NAIVE_copy_other": "naive: copy other", "NAIVE_inverse_other": "naive: inverse other",
    "MAJORITY_rule": "majority pattern",
}
PLOT_ARMS = ["A", "C", "D", "E", "F", "swap_ATAC_r1", "swap_other_r1", "swap_both_r1",
             "swap_ATAC_cond", "swap_other_cond", "NAIVE_copy_other",
             "NAIVE_inverse_other", "MAJORITY_rule"]
SWAP_ARMS = ["swap_ATAC_r1", "swap_ATAC_r2", "swap_other_r1", "swap_other_r2",
             "swap_both_r1", "swap_both_r2", "swap_ATAC_cond", "swap_other_cond"]
MARK_COL = {"5hmC": BLUE, "5mC": ORANGE}
MARK_LBL = {"5hmC": "5hmC target", "5mC": "5mC target"}
CONTRASTS = ["E - A", "E - C", "E - D", "E - F", "E - swap_ATAC_r1", "E - swap_ATAC_r2",
             "E - swap_other_r1", "E - swap_other_r2", "E - swap_both_r1", "E - swap_both_r2",
             "E - swap_ATAC_cond", "E - swap_other_cond", "E - NAIVE_copy_other",
             "E - MAJORITY_rule"]
CLAB = {
    "E - A": "vs DNA only (A)", "E - C": "vs ATAC only (C)", "E - D": "vs 5mC flank (D)",
    "E - F": "vs full 5mC centre (F)", "E - swap_ATAC_r1": "vs swap ATAC (r1)",
    "E - swap_ATAC_r2": "vs swap ATAC (r2)", "E - swap_other_r1": "vs swap other (r1)",
    "E - swap_other_r2": "vs swap other (r2)", "E - swap_both_r1": "vs swap both (r1)",
    "E - swap_both_r2": "vs swap both (r2)", "E - swap_ATAC_cond": "vs swap ATAC, cond",
    "E - swap_other_cond": "vs swap other, cond", "E - NAIVE_copy_other": "vs naive copy other",
    "E - MAJORITY_rule": "vs majority pattern",
}


def style(ax):
    for s in ax.spines.values():
        s.set_color(INK)
        s.set_linewidth(0.55)


def tag(ax, t, x=-0.13, y=1.04):
    ax.text(x, y, t, transform=ax.transAxes, fontsize=8.0, fontweight="bold",
            color=INK, va="bottom", ha="left")


def load(d):
    m = pd.read_csv(d / "metrics_by_arm.tsv", sep="\t")
    b = pd.read_csv(d / "boot_paired.tsv", sep="\t")
    c = pd.read_csv(d / "closer_ci.tsv", sep="\t")
    lb = pd.read_csv(d / "label_breakdown.tsv", sep="\t")
    r = pd.read_csv(d / "regions.tsv", sep="\t", low_memory=False)
    return m, b, c, lb, r


def panel_a(ax, m):
    arms = PLOT_ARMS
    y = np.arange(len(arms))
    h = 0.36
    for i, mk in enumerate(("5hmC", "5mC")):
        d = m[(m.mark == mk) & (m.subset == "candidate")].set_index("arm")
        vals = [d.loc[a, "dmae"] if a in d.index else np.nan for a in arms]
        yy = y + (i - 0.5) * h
        ax.barh(yy, vals, height=h * 0.94, color=MARK_COL[mk], edgecolor="white",
                linewidth=0.35, label=MARK_LBL[mk], zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([ARM_LABEL[a] for a in arms])
    ax.invert_yaxis()
    ax.set_xlabel("|delta predicted - delta observed|  (pp, mean over 6 units)")
    ax.set_xlim(0, 6.3)
    ax.legend(loc="upper right", frameon=False, handlelength=1.2, handletextpad=0.4)
    ax.set_title("Prediction error for brain-region differences (candidates)", loc="left")
    tag(ax, "a")


def panel_b(ax, m):
    arms = PLOT_ARMS
    y = np.arange(len(arms))
    h = 0.36
    for i, mk in enumerate(("5hmC", "5mC")):
        d = m[(m.mark == mk) & (m.subset == "candidate")].set_index("arm")
        vals = [d.loc[a, "r"] if a in d.index else np.nan for a in arms]
        ax.barh(y + (i - 0.5) * h, vals, height=h * 0.94, color=MARK_COL[mk],
                edgecolor="white", linewidth=0.35, label=MARK_LBL[mk], zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([ARM_LABEL[a] for a in arms])
    ax.invert_yaxis()
    ax.set_xlim(-0.65, 1.0)
    ax.axvline(0, color=INK, lw=0.55)
    ax.set_xlabel("Pearson r (predicted vs observed region difference)")
    ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("Correlation of predicted vs observed differences", loc="left")
    tag(ax, "b")


def panel_c(ax, b):
    y = np.arange(len(CONTRASTS))
    h = 0.36
    for i, mk in enumerate(("5hmC", "5mC")):
        d = b[(b.mark == mk) & (b.metric == "dmae")].set_index("contrast")
        if len(d) == 0:
            d = b[(b.mark == mk) & (b.metric == "dmae_change")].set_index("contrast")
        vals = [d.loc[c, "mean_diff"] if c in d.index else np.nan for c in CONTRASTS]
        los = [d.loc[c, "ci_lo"] if c in d.index else np.nan for c in CONTRASTS]
        his = [d.loc[c, "ci_hi"] if c in d.index else np.nan for c in CONTRASTS]
        yy = y + (i - 0.5) * h
        ax.hlines(yy, los, his, color=MARK_COL[mk], lw=1.0, zorder=2)
        ax.plot(vals, yy, "o", ms=2.8, color=MARK_COL[mk], zorder=3, label=MARK_LBL[mk])
    ax.axvline(0, color=INK, lw=0.55)
    ax.set_yticks(y)
    ax.set_yticklabels([CLAB[c] for c in CONTRASTS])
    ax.invert_yaxis()
    ax.set_xlabel("delta error: E (matched) - arm  (pp; <0 = matched better)")
    ax.legend(loc="lower left", frameon=False, handlelength=1.2, handletextpad=0.4)
    ax.set_title("Paired error difference (95% window bootstrap CI)", loc="left")
    tag(ax, "c")


def panel_d(ax, c):
    arms = SWAP_ARMS
    y = np.arange(len(arms))
    h = 0.36
    for i, mk in enumerate(("5hmC", "5mC")):
        d = c[c.mark == mk].set_index("arm")
        vals = [d.loc[a, "closer_labeled"] if a in d.index else np.nan for a in arms]
        los = [d.loc[a, "closer_labeled_lo"] if a in d.index else np.nan for a in arms]
        his = [d.loc[a, "closer_labeled_hi"] if a in d.index else np.nan for a in arms]
        yy = y + (i - 0.5) * h
        ax.hlines(yy, los, his, color=MARK_COL[mk], lw=1.1, zorder=2)
        ax.plot(vals, yy, "o", ms=3.0, color=MARK_COL[mk], zorder=3, label=MARK_LBL[mk])
    ax.axvline(0.5, color=INK, lw=0.55, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([ARM_LABEL[a] for a in arms])
    ax.invert_yaxis()
    ax.set_xlim(0.30, 0.92)
    ax.set_xlabel("P(matched E closer to observed than swapped arm)")
    ax.legend(loc="lower right", frameon=False, handlelength=1.2, handletextpad=0.4)
    ax.set_title("Matched prediction is closer to the right brain region", loc="left")
    tag(ax, "d")


def panel_e(ax, lb):
    order = ["AMY_high", "HIP_low", "PFC_high", "PFC_low", "HIP_high"]
    arms = ["E", "F", "NAIVE_copy_other", "MAJORITY_rule"]
    cols = {"E": BLUE, "F": GREEN, "NAIVE_copy_other": LBLUE, "MAJORITY_rule": GOLD}
    lbls = {"E": "matched (E)", "F": "full centre (F)",
            "NAIVE_copy_other": "naive copy other", "MAJORITY_rule": "majority rule"}
    d = lb[lb.mark == "5hmC"]
    x = np.arange(len(order))
    w = 0.19
    for i, a in enumerate(arms):
        vals = []
        for l in order:
            g = d[(d.arm == a) & (d.label == l)]
            vals.append(float(g.dir_acc.iloc[0]) if len(g) else np.nan)
        ax.bar(x + (i - 1.5) * w, vals, width=w * 0.9, color=cols[a], edgecolor="white",
               linewidth=0.3, label=lbls[a], zorder=2)
    ns = [int(d[(d.arm == "E") & (d.label == l)].n.iloc[0]) for l in order]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(order, ns)], fontsize=5.3)
    ax.set_ylim(0, 1.45)
    ax.axhline(1.0, color=INK, lw=0.35, ls=":")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("direction accuracy (units)")
    ax.grid(axis="y", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.03), frameon=False, ncol=2,
              handlelength=1.0, columnspacing=0.7, handletextpad=0.35, labelspacing=0.2)
    ax.set_title("5hmC direction accuracy by DMR class", loc="left")
    tag(ax, "e")


def panel_f(ax, r):
    t = r[(r.mark == "5hmC") & (r.pilot == "candidate") & (r.cond == "MW")].copy()
    piv = {}
    for col in ("obs", "E", "F"):
        p = t.pivot_table(index=["chrom", "start0"], columns="brain", values=col)[["AMY", "HIP", "PFC"]]
        p = p.sub(p.mean(axis=1), axis=0)
        piv[col] = p
    win = t[["chrom", "start0", "label"]].drop_duplicates().set_index(["chrom", "start0"])
    # class order chosen so the three small classes are separated by large ones
    lorder = {"HIP_high": 0, "AMY_high": 1, "PFC_high": 2, "HIP_low": 3, "PFC_low": 4}
    win["o"] = [lorder.get(l, 9) for l in win["label"]]
    win["spec"] = piv["obs"]["AMY"] - piv["obs"][["HIP", "PFC"]].mean(axis=1)
    win = win.sort_values(["o", "spec"], ascending=[True, False])
    idx = win.index
    vmax = 14.0
    cmap = LinearSegmentedColormap.from_list("spec", ["#2E5A87", "#F4F1EA", "#B3462A"])
    im = None
    for k, col in enumerate(("obs", "E", "F")):
        mm = piv[col].loc[idx].to_numpy()
        off = k * 3.0
        im = ax.imshow(mm, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax,
                       extent=[off + 0.5, off + 3.5, len(idx) - 0.5, -0.5],
                       interpolation="nearest")
        ax.text(off + 2.0, -1.4, ("observed", "matched (E)", "full centre (F)")[k],
                ha="center", va="bottom", fontsize=5.6,
                fontweight="bold" if k == 0 else "normal", color=INK)
    for b in (0.5, 3.5, 6.5, 9.5):
        ax.axvline(b, color="white", lw=1.3)
    ax.axvline(3.0, color=INK, lw=0.6)
    ax.axvline(6.0, color=INK, lw=0.6)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9])
    ax.set_xticklabels(["AMY", "HIP", "PFC"] * 3, fontsize=5.0)
    lab = win["label"].to_numpy()
    starts = [0] + [i for i in range(1, len(lab)) if lab[i] != lab[i - 1]]
    ends = starts[1:] + [len(lab)]
    for s, e in zip(starts, ends):
        ypos = float(np.clip((s + e - 1) / 2, 0.8, len(idx) - 1.75))
        ax.text(9.9, ypos, f"{lab[s]} ({e - s})", fontsize=5.0, color=INK,
                va="center", ha="left")
    ax.set_xlim(0.4, 13.4)
    ax.set_yticks([])
    ax.set_ylabel("candidate windows (sorted)")
    ax.tick_params(axis="x", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Centred 5hmC in candidate windows (MW)", loc="left", pad=13)
    tag(ax, "f")
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="deliverables/fig4_pool6_6unit")
    a = ap.parse_args()
    d = Path(a.dir)
    (d / "qa").mkdir(exist_ok=True)
    m, b, c, lb, r = load(d)
    fig = plt.figure(figsize=(W_MM / 25.4, 192 / 25.4))
    gs = fig.add_gridspec(3, 2, left=0.175, right=0.955, top=0.945, bottom=0.108,
                          hspace=0.88, wspace=0.62, height_ratios=[1.08, 1.08, 1.20])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])
    panel_a(ax_a, m)
    panel_b(ax_b, m)
    panel_c(ax_c, b)
    panel_d(ax_d, c)
    panel_e(ax_e, lb)
    im = panel_f(ax_f, r)
    cax = fig.add_axes([0.685, 0.038, 0.13, 0.010])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.0, width=0.4, length=1.2, pad=1.0)
    cb.outline.set_linewidth(0.4)
    fig.text(0.676, 0.043, "centred 5hmC (pp)", fontsize=5.0, color=INK,
             ha="right", va="center")
    ids = ["a", "b", "c", "d", "e", "f"]
    require_matplotlib_panel_alignment(
        fig, axes=[ax_a, ax_b, ax_c, ax_d, ax_e, ax_f], panel_ids=ids,
        row_groups=[["a", "b"], ["c", "d"], ["e", "f"]],
        column_groups=[["a", "c", "e"], ["b", "d", "f"]],
        require_panel_labels=True, strict=True,
        json_out=str(d / "qa" / "alignment.json"))
    fig.savefig(d / "fig4_6unit.svg")
    fig.savefig(d / "fig4_6unit.pdf")
    fig.savefig(d / "fig4_6unit.png", dpi=600)
    plt.close(fig)
    print("wrote", d / "fig4_6unit.{pdf,png,svg}")


if __name__ == "__main__":
    main()
