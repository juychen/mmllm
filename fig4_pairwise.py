"""Pairwise arm contrasts for the POOL6 pilot (audit supplement to metrics.tsv).

metrics.tsv reports each arm against the matched arm (E). This script reports every
ordered pair of interest, with the same whole-1 Mb block bootstrap used by
fig4_metrics.paired_ci, plus Wilson intervals for the region-specificity accuracy.
Read-only: it never touches the frozen inference outputs.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ["A", "C", "D", "E", "F", "swap_ATAC", "swap_5mC", "swap_both"]
PAIRS = [
    ("A", "E"), ("A", "C"), ("D", "E"), ("E", "C"), ("F", "E"),
    ("swap_ATAC", "E"), ("swap_5mC", "E"), ("swap_both", "E"),
    ("swap_both", "F"), ("swap_both", "swap_ATAC"),
]
SUBSETS = {
    "candidate": lambda d: d.pilot == "candidate",
    "stable": lambda d: d.pilot == "stable",
    "random": lambda d: d.random_subset,
}


def block_bootstrap(diff, blocks, seed=20261214, reps=5000):
    """Resample genomic blocks (rows share a block) and return the mean and 95% CI."""
    codes = pd.factorize(pd.Series(list(blocks)))[0]
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    sums = np.add.reduceat(diff[order], starts)
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(sizes), size=(reps, len(sizes)))
    means = sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(np.mean(diff)), float(lo), float(hi), int(len(sizes))


def wilson(k, n, z=1.959964):
    if not n:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, mid - half)), float(min(1.0, mid + half))


def main(folder):
    data = pd.read_csv(folder / "contrasts.tsv", sep="\t")
    rows = []
    for sample in sorted(data["sample"].unique()):
        for subset, pick in SUBSETS.items():
            g = data[pick(data) & (data["sample"] == sample)]
            if g.empty:
                continue
            wide = g.pivot_table(index=["chrom", "start0"], columns="arm",
                                 values="delta_mae", aggfunc="mean")
            blocks = [f"{c}:{s // 1_000_000}" for c, s in wide.index]
            for a, b in PAIRS:
                if a in wide and b in wide:
                    value, lo, hi, nblocks = block_bootstrap(
                        (wide[a] - wide[b]).to_numpy(), blocks)
                    rows.append(dict(sample=sample, subset=subset, n=len(wide),
                                     blocks=nblocks, contrast=f"{a} - {b}",
                                     delta=value, lo=lo, hi=hi,
                                     significant=not (lo <= 0 <= hi)))
            if "accuracy" in g and g.accuracy.notna().any():
                for arm in ARMS:
                    hit = g[(g.arm == arm) & g.accuracy.notna()]
                    k, n = int(hit.accuracy.sum()), len(hit)
                    lo, hi = wilson(k, n)
                    rows.append(dict(sample=sample, subset=subset, n=n, blocks=np.nan,
                                     contrast=f"accuracy {arm}", delta=k / n if n else np.nan,
                                     lo=lo, hi=hi, significant=not (lo <= 1 / 3 <= hi)))
    out = pd.DataFrame(rows)
    path = folder / "pairwise.tsv"
    out.to_csv(path, sep="\t", index=False, float_format="%.6g")
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nwrote", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder holding contrasts.tsv")
    main(parser.parse_args().folder)
