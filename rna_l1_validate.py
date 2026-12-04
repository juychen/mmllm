#!/usr/bin/env python
"""Validate per-L1 RNA tracks against the existing deeptools bulk bigWig.

checks (per group, on a few chromosomes):
  * sum over the 9 L1 tracks vs bulk: pearson / spearman, linear slope, coverage-weighted CV
  * each L1 vs bulk: pearson, fraction of bulk signal captured (sum ratio)
  * inter-L1 similarity matrix of the tracks
usage: rna_l1_validate.py --group AMY_MC --tracks-dir .../l1_tracks --bulk .../AMY_MC.bw [--chroms chr8,chr19]
"""
import argparse
import json
import os

import numpy as np


def load(bw, chrom, start, end, bin_size):
    v = np.asarray(bw.values(chrom, start, end), dtype=np.float64)
    if v.size % bin_size:
        v = np.pad(v, (0, bin_size - v.size % bin_size))
    return np.nan_to_num(v[::bin_size])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--tracks-dir", required=True)
    ap.add_argument("--bulk", required=True)
    ap.add_argument("--l1", default="Glut,GABA,Astrocyte,Microglia,Oligo,OPC,Vascular,Epen,Immune")
    ap.add_argument("--chroms", default="chr8,chr19")
    ap.add_argument("--bin", type=int, default=25)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import pyBigWig
    l1s = [x for x in args.l1.split(",") if x]
    paths = {l: os.path.join(args.tracks_dir, f"{args.group}_{l}_track.bw") for l in l1s}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"missing tracks: {missing[:3]}")
    bws = {l: pyBigWig.open(p) for l, p in paths.items()}
    bulk = pyBigWig.open(args.bulk)

    res = {"group": args.group, "bulk": args.bulk, "chroms": {}}
    tot_sum = 0.0
    tot_bulk = 0.0
    for chrom in args.chroms.split(","):
        L = min(bulk.chroms().get(chrom, 0), bws[l1s[0]].chroms().get(chrom, 0))
        if L <= 0:
            continue
        bv = load(bulk, chrom, 0, L, args.bin)
        arrs = {l: load(bws[l], chrom, 0, L, args.bin) for l in l1s}
        sv = np.sum(np.stack([arrs[l] for l in l1s], 0), 0)
        m = (bv > 0) | (sv > 0)
        slope = float(np.dot(sv[m], bv[m]) / max(np.dot(sv[m], sv[m]), 1e-12))
        ratio = bv[m & (sv > 0)] / sv[m & (sv > 0)]
        w = sv[m & (sv > 0)]
        r = {
            "len_bp": int(L),
            "sumL1_vs_bulk_pearson": float(np.corrcoef(sv[m], bv[m])[0, 1]),
            "sumL1_vs_bulk_spearman": float(np.corrcoef(np.argsort(np.argsort(sv[m])), np.argsort(np.argsort(bv[m])))[0, 1]),
            "slope_bulk_over_sumL1": slope,
            "ratio_median": float(np.median(ratio)),
            "ratio_cv": float(ratio.std() / ratio.mean()),
            "ratio_cv_weighted": float(np.sqrt(np.average((ratio - np.average(ratio, weights=w)) ** 2, weights=w)) / np.average(ratio, weights=w)),
            "bulk_nonzero_frac": float((bv > 0).mean()),
            "sumL1_nonzero_frac": float((sv > 0).mean()),
        }
        # per-L1 vs bulk
        res["chroms"][chrom] = r
        res.setdefault("per_l1", {})
        for l in l1s:
            if l not in res["per_l1"]:
                res["per_l1"][l] = {}
            a = arrs[l]
            mm = (bv > 0) | (a > 0)
            res["per_l1"][l][chrom] = {
                "pearson_vs_bulk": float(np.corrcoef(a[mm], bv[mm])[0, 1]) if a[mm].std() > 0 else None,
                "signal_share": float(a.sum() / max(sv.sum(), 1e-12)),
                "nonzero_frac": float((a > 0).mean()),
            }
        # inter-L1 correlation
        mat = np.zeros((len(l1s), len(l1s)))
        for i, a in enumerate(l1s):
            for j, b in enumerate(l1s):
                x, y = arrs[a], arrs[b]
                k = (x > 0) | (y > 0)
                mat[i, j] = float(np.corrcoef(x[k], y[k])[0, 1]) if x[k].std() > 0 and y[k].std() > 0 else float("nan")
        res.setdefault("inter_l1_pearson", {})[chrom] = {
            "labels": l1s, "matrix": np.round(mat, 4).tolist()}
        tot_sum += float(sv[m].sum())
        tot_bulk += float(bv[m].sum())

    res["sumL1_signal_share_of_bulk"] = tot_sum / max(tot_bulk, 1e-12)
    print(json.dumps({k: v for k, v in res.items() if k != "inter_l1_pearson"}, indent=2)[:4000])
    out = args.out or os.path.join(args.tracks_dir, f"{args.group}_validation.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[written] {out}")


if __name__ == "__main__":
    main()
