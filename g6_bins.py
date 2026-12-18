"""Recompute test-bin table (chrom, start0, n_ref, offset) and save /tmp/g6_cache/bins.tsv."""
import sys
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pysam

sys.path.insert(0, "/home/junyichen/code/mmllm")
import g6_data as G

CACHE = Path("/tmp/g6_cache")


def main():
    splits = {}
    for split in ("test", "train", "val"):
        splits[split], = G.POOL.glob(f"*_{split}_regions.bed")
    pos = np.load(CACHE / "counts18.npz", allow_pickle=True)["pos"]
    bins = []
    npos = 0
    with pysam.FastaFile(str(G.GENOME)) as fa:
        for chrom, coords in G.grid(splits):
            lo, hi = int(coords[0]), int(coords[-1] + G.WIDTH)
            seq = fa.fetch(chrom, lo, hi + 1).upper()
            sites = np.array([lo + m.start() for m in re.finditer("CG", seq)], dtype=int)
            for start in coords:
                p = sites[sites.searchsorted(start):sites.searchsorted(start + G.WIDTH)]
                added = len(p) >= G.MIN_CPG or (chrom, start) in G.REVIEWED
                bins.append((chrom, int(start), len(p), npos, added))
                if added:
                    npos += len(p)
    assert npos == len(pos), (npos, len(pos))
    df = pd.DataFrame(bins, columns=["chrom", "start0", "n_ref", "offset", "added"])
    df.to_csv(CACHE / "bins.tsv", sep="\t", index=False)
    print("bins", len(df), "added", int(df.added.sum()), "sites", npos)


if __name__ == "__main__":
    main()
