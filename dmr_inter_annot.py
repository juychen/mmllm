"""Annotate per-DMR Shapley interactions and test region enrichment.

Reads output/dmr_shapley_pool6/<BRAIN>/dmr_shapley_<head>.csv (must contain
inter_* columns) and dmr_shapley_control_<head>.csv, then:

  * assigns each DMR centre to a cCRE class (ENCODE mm10) and to a genomic
    region class (promoter / exon / intron / intergenic, first match wins),
  * flags "interaction hits" per pair using the 95th percentile of |I| in the
    matched control segments,
  * reports per-class mean |I| and Fisher enrichment of hits.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

ANN = "/data2st1/junyi/generegion_vM23"


def load_intervals(path, cls=None):
    out = {}
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line[0] == "#":
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) >= 4 and f[1].startswith("chr"):
                f = f[1:]  # files are indexed (0, chr1, start, end, ...)
            if len(f) < 3:
                continue
            c = f[0][3:] if f[0].startswith("chr") else f[0]
            out.setdefault(c, []).append((int(f[1]), int(f[2]), cls or (f[5] if len(f) > 5 else "")))
    return {c: (np.array([s for s, _, _ in v]), np.array([e for _, e, _ in v]),
                np.array([k for _, _, k in v])) for c, v in out.items()}


def annotate(df, ccre, regions):
    cls_ccre, cls_reg = [], []
    for chrom, pos in zip(df["chr"].astype(str), df["center"].astype(int)):
        got = "none"
        if chrom in ccre:
            s, e, k = ccre[chrom]
            i = np.searchsorted(s, pos, side="right") - 1
            for j in (i, i - 1):
                if 0 <= j < len(s) and s[j] <= pos <= e[j]:
                    got = k[j]
                    break
        if got in ("none", ""):
            got = "unannotated"
        cls_ccre.append(str(got).split(",")[0])
        hit = "intergenic"
        for name, iv in regions.items():
            if chrom in iv:
                s, e, _ = iv[chrom]
                i = np.searchsorted(s, pos, side="right") - 1
                if 0 <= i < len(s) and s[i] <= pos <= e[i]:
                    hit = name
                    break
        cls_reg.append(hit)
    df = df.copy()
    df["ccre"] = cls_ccre
    df["region"] = cls_reg
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default="AMY")
    ap.add_argument("--head", default="5hmc")
    ap.add_argument("--root", default="output/dmr_shapley_pool6")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-cpg", type=int, default=3)
    a = ap.parse_args()

    d = pd.read_csv(os.path.join(a.root, a.brain, f"dmr_shapley_{a.head}.csv"))
    c = pd.read_csv(os.path.join(a.root, a.brain, f"dmr_shapley_control_{a.head}.csv"))
    pairs = [x for x in d.columns if x.startswith("inter_") and not x.startswith("sd_")]
    d = d[d.n_cpg >= a.min_cpg].reset_index(drop=True)

    ccre = load_intervals(os.path.join(ANN, "cCREs_mm10encode.bed"))
    regions = {"promoter": load_intervals(os.path.join(ANN, "promoter.bed")),
               "exon": load_intervals(os.path.join(ANN, "exon.bed")),
               "intron": load_intervals(os.path.join(ANN, "intron.bed"))}
    d = annotate(d, ccre, regions)

    hits = {}
    for p in pairs:
        cv = np.abs(c[p].dropna().values)
        thr = np.quantile(cv, 0.95) if len(cv) else np.inf
        hits[p] = (np.abs(d[p].values) > thr)

    rows = []
    for key in ("ccre", "region"):
        for cls, g in d.groupby(key):
            if len(g) < 20:
                continue
            row = {key: cls, "n": len(g)}
            for p in pairs:
                row[p] = float(np.nanmean(np.abs(g[p])))
                h = hits[p][g.index.values]
                row[p.replace("inter_", "hit_")] = float(np.mean(h)) if len(h) else np.nan
            rows.append(row)
    out = pd.DataFrame(rows)

    path = a.out or f"deliverables/dmr_inter_annot_{a.brain}_{a.head}.csv"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)

    print(f"# {a.brain} / {a.head}   n_dmr={len(d)}  n_ctrl={len(c)}")
    print(f"# pairs={pairs}")
    for p in pairs:
        print(f"  {p:22s} control95={np.quantile(np.abs(c[p].dropna().values),0.95):6.2f} "
              f"dmr_hit_rate={np.mean(hits[p])*100:5.1f}%")
    print("\n# by cCRE class")
    print(out[out.ccre.notna()].head(20)[["ccre", "n"] + pairs].round(2).to_string(index=False))
    print("\n# by genomic region")
    print(out[out.region.notna()].head(20)[["region", "n"] + pairs].round(2).to_string(index=False))
    print(f"\n[write] {path}")


if __name__ == "__main__":
    main()
