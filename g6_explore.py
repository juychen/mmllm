"""Explore candidate definitions for the 6-unit three-brain experiment (measured data only)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/junyichen/code/mmllm")
import g6_data as G

CACHE = Path("/tmp/g6_cache")
POOL = G.POOL
BRAINS, CONDS, UNITS = G.BRAINS, G.CONDS, G.UNITS
LABELS = tuple(f"{b}_{d}" for b in BRAINS for d in ("high", "low"))


def get_bins(splits):
    bins = []
    with __import__("pysam").FastaFile(str(G.GENOME)) as fa:
        import re
        for chrom, coords in G.grid(splits):
            lo, hi = int(coords[0]), int(coords[-1] + G.WIDTH)
            seq = fa.fetch(chrom, lo, hi + 1).upper()
            sites = np.array([lo + m.start() for m in re.finditer("CG", seq)], dtype=int)
            for start in coords:
                pos = sites[sites.searchsorted(start):sites.searchsorted(start + G.WIDTH)]
                bins.append((chrom, int(start), len(pos), len(positions_global := [])))
    return bins


def classify3(v, tol=1e-9):
    v = np.asarray(v, float)
    if np.ptp(v) <= 3 + tol:
        return "stable"
    for i, b in enumerate(BRAINS):
        other = np.delete(v, i)
        if np.ptp(other) <= 5 + tol:
            if v[i] - other.max() >= 10 - tol:
                return b + "_high"
            if other.min() - v[i] >= 10 - tol:
                return b + "_low"
    return "other"


def main():
    splits = {}
    for split in ("test", "train", "val"):
        splits[split], = POOL.glob(f"*_{split}_regions.bed")
    d = np.load(CACHE / "counts18.npz", allow_pickle=True)
    pos, counts, samples = d["pos"], d["counts"], [str(s) for s in d["samples"]]
    gv = np.load(CACHE / "group_values.npz")
    bins = []
    # rebuild bins with offsets using a running counter mirroring collect()
    import re, pysam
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
    bdf = pd.DataFrame(bins, columns=["chrom", "start0", "n_ref", "offset", "added"])

    # index helpers
    U = {f"{b}_{c}": k for k, (b, c) in enumerate(UNITS)}
    member_idx = {f"{b}_{c}": [samples.index(s) for s in G.MEMBERS[(b, c)]] for b, c in UNITS}
    marks = {"h": ("5hmC", 0), "m": ("5mC", 2)}
    for mk, (name, off) in marks.items():
        print("=" * 20, name, "=" * 20)
        # group-valid: all 3 members valid >= 5 at site
        valid = counts[:, :, off]
        gvalid = {f"{b}_{c}": (valid[:, member_idx[f"{b}_{c}"]] >= 5).all(axis=1) for b, c in UNITS}
        gv_ok = {}
        for b, c in UNITS:
            track = gv[f"{b}_{c}_{mk}"]
            gv_ok[f"{b}_{c}"] = gvalid[f"{b}_{c}"] & np.isfinite(track)
        common = {b: gv_ok[f"{b}_MW"] & gv_ok[f"{b}_MC"] for b in BRAINS}
        common_all = np.ones(len(pos), bool)
        for b in BRAINS:
            common_all &= common[b] & gv_ok[f"{b}_MW"] & gv_ok[f"{b}_MC"]
        # per-bin counts
        bdf[f"n_{mk}_6"] = [int(common_all[o:o+n].sum()) if a else 0 for o, n, a in zip(bdf.offset, bdf.n_ref, bdf.added)]
        bdf[f"n_{mk}_MW"] = [int((common["AMY"] & common["HIP"] & common["PFC"])[o:o+n].sum()) if a else 0 for o, n, a in zip(bdf.offset, bdf.n_ref, bdf.added)]

        def unit_means(row, mask):
            o, n = row.offset, row.n_ref
            mm = mask[o:o+n]
            if not mm.any():
                return None
            out = {}
            for b, c in UNITS:
                vals = []
                for j in member_idx[f"{b}_{c}"]:
                    v = valid[o:o+n, j]
                    m = counts[o:o+n, j, off + 1]
                    keep = mm & (v >= 5)
                    vals.append((100.0 * m[keep] / v[keep]).mean() if keep.any() else np.nan)
                out[f"{b}_{c}"] = float(np.mean(vals))
            return out

        recs = []
        for row in bdf.itertuples():
            if not row.added or row.n_ref < G.MIN_CPG:
                continue
            # strict common6 mask
            o, n = row.offset, row.n_ref
            m6 = common_all[o:o+n]
            n6 = int(m6.sum())
            if n6 < G.MIN_CPG:
                continue
            vals = {}
            for b, c in UNITS:
                vv = []
                for j in member_idx[f"{b}_{c}"]:
                    v = valid[o:o+n, j]
                    m = counts[o:o+n, j, off + 1]
                    vv.append(100.0 * m[m6] / v[m6])
                vals[f"{b}_{c}"] = float(np.mean(vv))  # mean over all 3*? no: mean of member means = mean over 3*n6
            vMW = [vals[f"{b}_MW"] for b in BRAINS]
            vMC = [vals[f"{b}_MC"] for b in BRAINS]
            lMW = classify3(vMW)
            lMC = classify3(vMC)
            vMean = [(vals[f"{b}_MW"] + vals[f"{b}_MC"]) / 2 for b in BRAINS]
            lMean = classify3(vMean)
            # range across all 6
            r6 = max(vals.values()) - min(vals.values())
            recs.append(dict(chrom=row.chrom, start0=row.start0, n_ref=row.n_ref, n6=n6,
                             lMW=lMW, lMC=lMC, lMean=lMean, r6=r6,
                             **{f"{k}": v for k, v in vals.items()}))
        df = pd.DataFrame(recs)
        print("bins with n6>=8:", len(df), "of", int(bdf.added.sum()))
        print("MW label counts:\n", df.lMW.value_counts().to_string())
        print("MC label counts:\n", df.lMC.value_counts().to_string())
        print("mean label counts:\n", df.lMean.value_counts().to_string())
        print("consistent (MW==MC) in LABELS:")
        print(df[(df.lMW == df.lMC) & df.lMW.isin(LABELS)].lMW.value_counts().to_string())
        print("consistent stable (both):", int(((df.lMW == "stable") & (df.lMC == "stable")).sum()))
        print("mean stable:", int((df.lMean == "stable").sum()))
        print("either label:", int((df.lMW.isin(LABELS) | df.lMC.isin(LABELS)).sum()))
        print("either stable:", int((df.lMW == "stable").sum()), int((df.lMC == "stable").sum()))
        print("crosstab lMW x lMC:\n", pd.crosstab(df.lMW, df.lMC).to_string())
        print("n6 distribution among n6>=8: min/med/max", int(df.n6.min()), int(df.n6.median()), int(df.n6.max()))
        ex = df[(df.chrom == "chr8") & (df.start0 == 119634500)]
        print("example chr8:119634500:\n", ex.to_string() if len(ex) else "not in strict-common set")
        # loose: n_MW>=8 (9 animals) for MW label and n_MC similarly
        for c in ("MW", "MC"):
            bdf[f"n_{mk}_{c}9"] = [int((gvalid[f"AMY_{c}"] & gvalid[f"HIP_{c}"] & gvalid[f"PFC_{c}"])[o:o+n].sum()) if a else 0 for o, n, a in zip(bdf.offset, bdf.n_ref, bdf.added)]
        print("bins n_MW9>=8:", int((bdf[f"n_{mk}_MW9"] >= 8).sum()), "n_MC9>=8:", int((bdf[f"n_{mk}_MC9"] >= 8).sum()))
        df.to_csv(f"/tmp/g6_cache/explore_{mk}.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
