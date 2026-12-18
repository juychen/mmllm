"""Build the 6-pooled-unit view of the chr8/chr9 POOL6 test bins.

Six units = {AMY,HIP,PFC} x {MW,MC} pooled group tracks.  Individual animal
pileups (18 tracks) supply per-CpG coverage and are verified against the group
tracks (which are the model's training tracks).
"""
import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

POOL = Path("output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep")
GENOME = Path("/data2st1/junyi/ref/GRCm38.p6.genome.fa")
MODKIT = Path("/data1st2/hannan_25/data/Nanopore_processV1/nanopore_04_modkit")
METH = Path("/data2st1/junyi/output/llm0401/processed_meth")
BRAINS = ("AMY", "HIP", "PFC")
CONDS = ("MW", "MC")
UNITS = [(b, c) for c in CONDS for b in BRAINS]
MEMBERS = {
    ("AMY", "MW"): ("MW26B-AMY", "MW34C-AMY", "MW51E-AMY"),
    ("HIP", "MW"): ("MW26B-HIP", "MW34C-HIP", "MW51E-HIP"),
    ("PFC", "MW"): ("MW45A-PFC", "MW45C-PFC", "MW51E-PFC"),
    ("AMY", "MC"): ("MC21D-AMY", "MC33A-AMY", "MC39B-AMY"),
    ("HIP", "MC"): ("MC21D-HIP", "MC39B-HIP", "MC50C-HIP"),
    ("PFC", "MC"): ("MC39B-PFC", "MC48D-PFC", "MC50C-PFC"),
}
SAMPLES = [s for u in UNITS for s in MEMBERS[u]]  # 18, unit-major
OLD_SAMPLES = ("MW26B-AMY", "MW34C-AMY", "MW26B-HIP", "MW34C-HIP", "MW45A-PFC", "MW45C-PFC",
               "MW51E-AMY", "MW51E-HIP", "MW51E-PFC", "MC39B-AMY", "MC39B-HIP", "MC39B-PFC")
REVIEWED = {("chr8", p) for p in (119634500, 119699000, 119702500)}
LENGTH, WIDTH = 16384, 500
FLANK = (LENGTH - WIDTH) // 2
MIN_CPG = 8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def intervals(path, split=False, truncate=False):
    df = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "a", "b"])
    df = df[df.chrom.isin(["chr8", "chr9"])].copy()
    if split:
        df.a -= 1
        if not (df.b - df.a >= LENGTH).all():
            raise ValueError(f"Unexpected POOL6 coordinates in {path}")
        if truncate:
            df.b = df.a + LENGTH
    out = {}
    for chrom, rows in df.groupby("chrom"):
        merged = []
        for a, b in sorted(set(zip(rows.a, rows.b))):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out[chrom] = np.array(merged).T
    return out


def overlaps(regions, chrom, lo, hi):
    if chrom not in regions:
        return np.zeros_like(lo, dtype=bool)
    a, b = regions[chrom]
    return a.searchsorted(hi, side="left") > b.searchsorted(lo, side="right")


def grid(splits):
    blocked = [intervals(splits[k], True) for k in ("train", "val")]
    for chrom, (starts, ends) in intervals(splits["test"], split=True, truncate=True).items():
        for a, b in zip(starts, ends):
            first = ((a + FLANK + WIDTH - 1) // WIDTH) * WIDTH
            coords = np.arange(first, b - FLANK - WIDTH + 1, WIDTH)
            for avoid in blocked:
                coords = coords[~overlaps(avoid, chrom, coords - FLANK, coords + WIDTH + FLANK)]
            if len(coords):
                yield chrom, coords


def contig(handle, chrom):
    return chrom if chrom in handle.contigs else chrom.removeprefix("chr")


def pileup_path(root, name):
    return root / name / f"{name}.6mA_5mC5hmC.CG.pileup.bed.gz"


def read_counts(path, groups, count):
    """Forward-strand modkit calls at reference CG C positions: h_valid,h_mod,m_valid,m_mod."""
    out = np.zeros((count, 4), dtype=np.int32)
    with pysam.TabixFile(str(path)) as tab:
        for chrom, lo, hi, lookup in groups:
            for line in tab.fetch(contig(tab, chrom), lo, hi):
                f = line.split("\t")
                if f[5] != "+" or f[3] not in ("h", "m"):
                    continue
                idx = lookup.get(int(f[1]))
                if idx is None:
                    continue
                col = 0 if f[3] == "h" else 2
                valid, mod = int(f[9]), int(f[11])
                if out[idx, col] or not 0 <= mod <= valid:
                    raise ValueError(f"Duplicate or invalid call: {path} {line}")
                out[idx, col:col + 2] = valid, mod
    return out


def read_bg(path, pos_by_chrom):
    """Value of a merged bedGraph (mean of 3 animals, both strands) at reference C positions."""
    out = {}
    with pysam.TabixFile(str(path)) as tab:
        for chrom, pos in pos_by_chrom.items():
            vals = np.full(len(pos), np.nan)
            order = np.argsort(pos)
            sp = pos[order]
            breaks = np.where(np.diff(sp) > 50000)[0] + 1
            for seg in np.split(np.arange(len(sp)), breaks):
                if not len(seg):
                    continue
                lookup = {int(p): j for j, p in enumerate(sp[seg])}
                for line in tab.fetch(contig(tab, chrom), int(sp[seg[0]]), int(sp[seg[-1]]) + 2):
                    f = line.split("\t")
                    start = int(f[1])
                    j = lookup.get(start)
                    if j is not None and int(f[2]) == start + 1:
                        vals[seg[j]] = float(f[3])
            out[chrom] = vals[order]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--pool", type=Path, default=POOL)
    ap.add_argument("--genome", type=Path, default=GENOME)
    ap.add_argument("--modkit", type=Path, default=MODKIT)
    ap.add_argument("--meth", type=Path, default=METH)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    splits = {}
    for split in ("test", "train", "val"):
        splits[split], = args.pool.glob(f"*_{split}_regions.bed")
    bins, groups, positions, site_chrom = [], [], [], []
    with pysam.FastaFile(str(args.genome)) as fa:
        for chrom, coords in grid(splits):
            lo, hi = int(coords[0]), int(coords[-1] + WIDTH)
            seq = fa.fetch(chrom, lo, hi + 1).upper()
            sites = np.array([lo + m.start() for m in re.finditer("CG", seq)], dtype=int)
            lookup = {}
            for start in coords:
                pos = sites[sites.searchsorted(start):sites.searchsorted(start + WIDTH)]
                bins.append((chrom, int(start), len(pos), len(positions)))
                if len(pos) >= MIN_CPG or (chrom, start) in REVIEWED:
                    for p in pos:
                        lookup[int(p)] = len(positions)
                        positions.append(int(p))
                        site_chrom.append(chrom)
            if lookup:
                groups.append((chrom, lo, hi, lookup))
    pos = np.array(positions)
    print("bins", len(bins), "reference C sites", len(pos), flush=True)

    old = np.load("deliverables/fig4_pool6_5mc_pilot/counts.npz")
    assert np.array_equal(old["pos"], pos), "position grid changed"
    old_samples = [str(s) for s in old["samples"]]
    assert tuple(old_samples) == OLD_SAMPLES
    missing = [s for s in SAMPLES if s not in old_samples]
    print("reading", len(missing), "extra individual pileups", missing, flush=True)
    extra = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        results = ex.map(lambda n: read_counts(pileup_path(args.modkit, n), groups, len(pos)), missing)
        for name, arr in zip(missing, results):
            extra[name] = arr
    counts = np.zeros((len(pos), len(SAMPLES), 4), dtype=np.int32)
    for j, name in enumerate(SAMPLES):
        counts[:, j] = old["counts"][:, old_samples.index(name)] if name in old_samples else extra[name]
    np.savez_compressed(args.out / "counts18.npz", pos=pos, counts=counts, samples=np.array(SAMPLES))

    site_chrom = np.array(site_chrom)
    pos_by_chrom = {chrom: pos[site_chrom == chrom] for chrom in ("chr8", "chr9")}
    for chrom, arr in pos_by_chrom.items():
        assert np.array_equal(arr, np.sort(arr)), f"positions not sorted on {chrom}"
    group = {}
    for b, c in UNITS:
        for mark in ("m", "h"):
            g = read_bg(args.meth / f"{c}_{b}.CG.{mark}.bedGraph.gz", pos_by_chrom)
            group[(b, c, mark)] = np.concatenate([g["chr8"], g["chr9"]])
    np.savez_compressed(args.out / "group_values.npz",
                        **{f"{b}_{c}_{m}": group[(b, c, m)] for b, c in UNITS for m in ("m", "h")})
    # verify: at sites where all 3 members have valid>=5 the group track == mean of members
    report = {}
    for b, c in UNITS:
        idx = [SAMPLES.index(s) for s in MEMBERS[(b, c)]]
        for mark, off in (("h", 0), ("m", 2)):
            valid = counts[:, idx, off]
            mod = counts[:, idx, off + 1]
            ok = (valid >= 5).all(axis=1)
            vals = 100.0 * mod / np.maximum(valid, 1)
            mean = vals.mean(axis=1)
            gv = group[(b, c, mark)]
            d = np.abs(gv[ok] - mean[ok])
            report[f"{b}_{c}_{mark}"] = dict(n_common16=int(ok.sum()), n_group_finite=int(np.isfinite(gv).sum()),
                                             max_abs_diff=float(np.nanmax(d)), mean_abs_diff=float(np.nanmean(d)))
    (args.out / "verify.json").write_text(json.dumps(report, indent=2))
    meta = dict(splits={str(x): sha(x) for x in splits.values()}, script=sha(__file__),
                pos_sha=hashlib.sha256(pos.tobytes()).hexdigest(), units=[f"{b}-{c}" for b, c in UNITS],
                members={f"{b}-{c}": list(MEMBERS[(b, c)]) for b, c in UNITS})
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(report, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
