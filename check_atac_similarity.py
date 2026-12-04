#!/usr/bin/env python3
"""How different are the six pooled ATAC tracks? (context for the ATAC-only eval)

For a sample of test windows, per-window Pearson correlation between every pair
of ATAC tracks (and between RNA tracks for reference), reported as a matrix of
mean per-window correlations.  This tells us how much cell-type / region
information the ATAC input could in principle carry.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pyBigWig
import pyfaidx

GROUP_ORDER = ["MC_AMY", "MW_AMY", "MC_HIP", "MW_HIP", "MC_PFC", "MW_PFC"]


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / max(den, 1e-12))


def read_bw(bw, chrom, start, end, length):
    try:
        v = bw.values(chrom, start, end + 2)
    except Exception:
        v = None
    out = np.full(length, np.nan, dtype=np.float32)
    if v is None:
        return out
    v = np.asarray(v, dtype=np.float32)
    n = min(length, v.size)
    out[:n] = v[:n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--regions-bed", required=True)
    ap.add_argument("--genome", default="/data2st1/junyi/ref/GRCm38.p6.genome.fa")
    ap.add_argument("--max-windows", type=int, default=300)
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=2007)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    import torch
    a = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    atac_paths = list(a["atac_bw"])
    rna_paths = list(a.get("rna_coverage_bw") or [])
    genome = pyfaidx.Fasta(args.genome, as_raw=True)
    rows = []
    with open(args.regions_bed) as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track")):
                continue
            f = line.rstrip("\n").split("\t")
            rows.append((f[0], int(float(f[1])), int(float(f[2]))))
    rng = np.random.default_rng(args.seed)
    sel = rng.permutation(len(rows))[: args.max_windows]

    atac = {i: pyBigWig.open(p) for i, p in enumerate(atac_paths)}
    rna = {i: pyBigWig.open(p) for i, p in enumerate(rna_paths)} if rna_paths else {}
    n = len(atac_paths)
    acc = np.zeros((n, n))
    acc_l1 = np.zeros((n, n))
    cnt = 0
    acc_r = np.zeros((len(rna), len(rna))) if rna else None
    cnt_r = 0
    for wi in sel:
        chrom, s, e = rows[wi]
        if chrom not in genome:
            continue
        L = min(args.seq_len, e - s + 1)
        prof = np.stack([read_bw(atac[i], chrom, s, e, L) for i in range(n)])
        if np.isnan(prof).any():
            continue
        for i in range(n):
            for j in range(n):
                acc[i, j] += pearson(np.log1p(prof[i]), np.log1p(prof[j]))
                acc_l1[i, j] += pearson(prof[i], np.minimum(prof[j], np.quantile(prof[j], 0.99)))
        cnt += 1
        if rna:
            pr = np.stack([read_bw(rna[i], chrom, s, e, L) for i in range(len(rna))])
            if not np.isnan(pr).any():
                for i in range(len(rna)):
                    for j in range(len(rna)):
                        acc_r[i, j] += pearson(pr[i], pr[j])
                cnt_r += 1

    res = {
        "n_windows": cnt,
        "groups": GROUP_ORDER[:n],
        "atac_mean_perwindow_pearson_log1p": (acc / max(cnt, 1)).round(4).tolist(),
        "atac_mean_perwindow_pearson_clipped": (acc_l1 / max(cnt, 1)).round(4).tolist(),
    }
    if rna and cnt_r:
        res["rna_mean_perwindow_pearson"] = (acc_r / cnt_r).round(4).tolist()
        res["n_windows_rna"] = cnt_r
    with open(args.out_json, "w") as fh:
        json.dump(res, fh, indent=2)

    print(f"windows={cnt}")
    print("ATAC per-window Pearson (mean over windows, log1p):")
    hdr = "        " + "".join(f"{g:>9}" for g in GROUP_ORDER[:n])
    print(hdr)
    for i, g in enumerate(GROUP_ORDER[:n]):
        print(f"{g:<8}" + "".join(f"{acc[i, j] / max(cnt, 1):>9.3f}" for j in range(n)))
    if rna and cnt_r:
        print("\nRNA per-window Pearson (mean over windows):")
        for i, g in enumerate(GROUP_ORDER[:len(rna)]):
            print(f"{g:<8}" + "".join(f"{acc_r[i, j] / cnt_r:>9.3f}" for j in range(len(rna))))


if __name__ == "__main__":
    main()
