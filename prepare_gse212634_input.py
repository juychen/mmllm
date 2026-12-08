#!/usr/bin/env python3
"""Convert GSE212634 (human OSCC WGBS/oxWGBS, GRCh38) per-CpG tables into
MMLLM training tracks.

Input per sample (16 files = 4 tumours x 4 NAT x {5mC, 5hmC}):
  * 5mC : `#chr pos strand context rate depth nC`   (rate already 0..1)
  * 5hmC: `#chr pos strand context hmc_level depth` (level already 0..1)

Output in --out-dir, one pair per sample:
  <SAMPLE>_5mC.bedgraph.gz   chrom  start  end  pct(0..100)   bgzip + .tbi
  <SAMPLE>_5hmC.bedgraph.gz  chrom  start  end  pct(0..100)   bgzip + .tbi

Conventions match the existing external tracks (`GSE235818_mmllm_input`,
`GSE279860_finetune_input`): 1 bp records at the CpG C, 0-based start,
value in percent because `data.py` divides the track by 100.

Filters: context must be CG/CpG; depth >= --min-cov (default 5); only
canonical chromosomes (chr1-22, chrX, chrY) are written, because the
CpGwin_hg38 windows and hg38.chr.fa only cover those.
"""
from __future__ import annotations

import argparse
import gzip
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

CANON = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}

SRC = "/data1st1/junyi/methdata/GSE212634"
OUT = "/data1st1/junyi/methdata/GSE212634_mmllm_input"

JOBS = [
    # (sample, modality, input file)
    ("OC1", "5mC", "GSM6542050_OC1_MergedCG_mC_10x.txt.gz"),
    ("ON1", "5mC", "GSM6542051_ON1_MergedCG_mC_10x.txt.gz"),
    ("OC1", "5hmC", "GSM6542052_OC1_MergedCG_hmC_10x.txt.gz"),
    ("ON1", "5hmC", "GSM6542053_ON1_MergedCG_hmC_10x.txt.gz"),
    ("OC2", "5mC", "GSM6542054_OC2_MergedCG_mC_10x.txt.gz"),
    ("ON2", "5mC", "GSM6542055_ON2_MergedCG_mC_10x.txt.gz"),
    ("OC2", "5hmC", "GSM6542056_OC2_MergedCG_hmC_10x.txt.gz"),
    ("ON2", "5hmC", "GSM6542057_ON2_MergedCG_hmC_10x.txt.gz"),
    ("OC3", "5mC", "GSM6542058_OC3_MergedCG_mC_10x.txt.gz"),
    ("ON3", "5mC", "GSM6542059_ON3_MergedCG_mC_10x.txt.gz"),
    ("OC3", "5hmC", "GSM6542060_OC3_MergedCG_hmC_10x.txt.gz"),
    ("ON3", "5hmC", "GSM6542061_ON3_MergedCG_hmC_10x.txt.gz"),
    ("OC4", "5mC", "GSM6542062_OC4_MergedCG_mC_10x.txt.gz"),
    ("ON4", "5mC", "GSM6542063_ON4_MergedCG_mC_10x.txt.gz"),
    ("OC4", "5hmC", "GSM6542064_OC4_MergedCG_hmC_10x.txt.gz"),
    ("ON4", "5hmC", "GSM6542065_ON4_MergedCG_hmC_10x.txt.gz"),
]


def convert(job, out_dir, min_cov):
    sample, mod, fname = job
    src = os.path.join(SRC, fname)
    out = os.path.join(out_dir, f"{sample}_{mod}.bedgraph.gz")
    cols = (4, 5) if mod == "5mC" else (4, 5)  # value col, depth col (1-based)
    kept = 0
    raw = out + ".raw"
    with gzip.open(src, "rt") as fh, open(raw, "w") as oh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 6:
                continue
            chrom = f[0]
            if chrom not in CANON:
                continue
            ctx = f[3]
            if ctx not in ("CG", "CpG"):
                continue
            try:
                pos = int(f[1])
                val = float(f[cols[0]])
                depth = float(f[cols[1]])
            except ValueError:
                continue
            if depth < min_cov:
                continue
            oh.write(f"{chrom}\t{pos - 1}\t{pos}\t{val * 100:.4f}\n")
            kept += 1
    with open(out, "wb") as oh:
        subprocess.run(["bgzip", "-c", raw], stdout=oh, check=True)
    os.unlink(raw)
    subprocess.run(["tabix", "-f", "-p", "bed", out], check=True)
    return sample, mod, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--min-cov", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="", help="comma list sample:mod to (re)do")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = JOBS
    if a.only:
        want = set(a.only.split(","))
        jobs = [j for j in jobs if f"{j[0]}:{j[1]}" in want]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(a.out_dir, f"{j[0]}_{j[1]}.bedgraph.gz"))]
    print(f"[plan] {len(jobs)} files", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(convert, j, a.out_dir, a.min_cov) for j in jobs]
        for fu in futs:
            sample, mod, kept = fu.result()
            print(f"[ok] {sample} {mod}: {kept:,} CpGs", flush=True)
    man = os.path.join(a.out_dir, "manifest.csv")
    with open(man, "w") as fh:
        fh.write("sample,5mC,5hmC\n")
        for s in ["OC1", "ON1", "OC2", "ON2", "OC3", "ON3", "OC4", "ON4"]:
            fh.write(
                f"{s},{a.out_dir}/{s}_5mC.bedgraph.gz,"
                f"{a.out_dir}/{s}_5hmC.bedgraph.gz\n")
    print(f"[done] manifest -> {man}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[error] {exc}", file=sys.stderr)
        raise
