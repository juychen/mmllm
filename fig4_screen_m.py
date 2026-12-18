"""Freeze a three-brain 5mC pilot from measured data alone, before inference."""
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
CKPT = POOL / "2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt"
GENOME = Path("/data2st1/junyi/ref/GRCm38.p6.genome.fa")
MODKIT = Path("/data1st2/hannan_25/data/Nanopore_processV1/nanopore_04_modkit")
ANNOT = Path("/data2st1/junyi/generegion_vM23")
BRAINS = ("AMY", "HIP", "PFC")
DISCOVERY = ("MW26B-AMY", "MW34C-AMY", "MW26B-HIP", "MW34C-HIP", "MW45A-PFC", "MW45C-PFC")
VALIDATION = ("MW51E", "MC39B")
SAMPLES = DISCOVERY + tuple(f"{s}-{b}" for s in VALIDATION for b in BRAINS)
REVIEWED = {("chr8", p) for p in (119634500, 119699000, 119702500)}
EXAMPLE = ("chr8", 119634500)
LENGTH, WIDTH = 16384, 500
FLANK = (LENGTH - WIDTH) // 2
MIN_CPG, MIN_DEPTH = 8, 5
LABELS = tuple(f"{b}_{d}" for b in BRAINS for d in ("high", "low"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def intervals(path, split=False, truncate=False):
    """POOL6 exported start_expanded as 1-based inclusive, annotation files use BED."""
    df = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "a", "b"])
    df = df[df.chrom.isin(["chr8", "chr9"])].copy()
    if split:
        df.a -= 1
        if not (df.b - df.a >= LENGTH).all():
            raise ValueError(f"Unexpected POOL6 coordinates in {path}")
        # The lazy loader truncates long original intervals at the right.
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
                coords = coords[~overlaps(avoid, chrom, coords-FLANK, coords+WIDTH+FLANK)]
            if len(coords):
                yield chrom, coords


def pileup_path(root, name):
    return root / name / f"{name}.6mA_5mC5hmC.CG.pileup.bed.gz"


def contig(handle, chrom):
    return chrom if chrom in handle.contigs else chrom.removeprefix("chr")


def read_counts(path, groups, count):
    # Index columns by the C on the forward reference. Never pool the opposite strand.
    out = np.zeros((count, 4), dtype=np.int32)  # h_valid, h_mod, m_valid, m_mod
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
                    raise ValueError(f"Duplicate or invalid bedMethyl call: {path} {line}")
                out[idx, col:col+2] = valid, mod
    print(path.parent.name, "covered forward CpGs", int((out[:, 0] > 0).sum()), flush=True)
    return out


def collect(splits, genome, root):
    bins, groups, positions = [], [], []
    with pysam.FastaFile(str(genome)) as fa:
        for chrom, coords in grid(splits):
            lo, hi = int(coords[0]), int(coords[-1] + WIDTH)
            seq = fa.fetch(chrom, lo, hi+1).upper()
            sites = np.array([lo+m.start() for m in re.finditer("CG", seq)], dtype=int)
            lookup = {}
            for start in coords:
                pos = sites[sites.searchsorted(start):sites.searchsorted(start+WIDTH)]
                bins.append((chrom, int(start), len(pos), len(positions)))
                if len(pos) >= MIN_CPG or (chrom, start) in REVIEWED:
                    for p in pos:
                        lookup[int(p)] = len(positions)
                        positions.append(int(p))
            if lookup:
                groups.append((chrom, lo, hi, lookup))
    print("Test bins", len(bins), "reference sites to query", len(positions), flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        arrays = pool.map(lambda n: read_counts(pileup_path(root, n), groups, len(positions)), SAMPLES)
        counts = np.stack(list(arrays), axis=1)
    return bins, np.array(positions), counts


def classify(h):
    if np.ptp(h) <= 3 + 1e-10:
        return "stable"
    for i, brain in enumerate(BRAINS):
        other = np.delete(h, i)
        if np.ptp(other) <= 5 + 1e-10:
            if h[i] - other.max() >= 10 - 1e-10:
                return brain + "_high"
            if other.min() - h[i] >= 10 - 1e-10:
                return brain + "_low"
    return "other"


def common(calls):
    good = calls[:, :, 2] >= MIN_DEPTH  # 5mC valid
    disc = good[:, :6].all(axis=1)
    return disc, *(good[:, i:i+3].all(axis=1) for i in (6, 9))


def screen(bins, counts):
    records = []
    for chrom, start, n, idx in bins:
        row = dict(chrom=chrom, start0=start, end0=start+WIDTH, n_ref=n, offset=idx,
                   reviewed=(chrom, start) in REVIEWED, label="insufficient_reference")
        records.append(row)
        if n < MIN_CPG and not row["reviewed"]:
            row["offset"] = -1
            continue
        calls = counts[idx:idx+n]
        disc, mw, mc = common(calls)
        row.update(n_discovery=disc.sum(), n_MW51E=(disc & mw).sum(), n_MC39B=(disc & mw & mc).sum(),
                   label="insufficient_depth" if n >= MIN_CPG else "insufficient_reference")
        if disc.any():
            values = calls[disc, :6]
            v = (100. * values[:, :, 3] / values[:, :, 2]).mean(axis=0)
            means = v.reshape(3, 2).mean(axis=1)
            row.update({f"v_{s}": v for s, v in zip(DISCOVERY, v)})
            row.update({f"v_{b}": v for b, v in zip(BRAINS, means)})
            row.update(depth=values[:, :, 2].mean(), v_mean=means.mean())
            if disc.sum() >= MIN_CPG:
                row["label"] = classify(means)
                if row["label"] in LABELS:
                    i = BRAINS.index(row["label"].split("_")[0])
                    row["effect"] = np.min(np.abs(means[i] - np.delete(means, i)))
    return pd.DataFrame(records)


def annotate(df, root):
    df["annotation"] = "intergenic"
    for name, bed in [("gene_body", "genebody"), ("promoter", "promoter2k")]:
        regions = intervals(root / f"{bed}.bed")
        for chrom, sub in df.groupby("chrom"):
            hit = overlaps(regions, chrom, sub.start0.to_numpy(), sub.end0.to_numpy())
            df.loc[sub.index[hit], "annotation"] = name


def select(df, per_class, background, seed):
    """Sample independently of validation effect and predictions. Categories may overlap."""
    eligible = df[(df.n_MW51E >= MIN_CPG) & ~df.reviewed]
    rng = np.random.default_rng(seed)
    df["pilot"] = ""
    df["random_subset"] = False
    df["representative"] = False
    df["paired_to"] = ""
    stable = eligible[eligible.label == "stable"]
    selected = []
    for label in LABELS:
        rows = eligible[eligible.label == label]
        if rows.empty:
            continue
        median = (rows.effect - rows.effect.median()).abs().idxmin()
        if label == "AMY_high":
            df.loc[median, "representative"] = True
        rest = rows.index.drop(median)
        selected.extend([median, *rng.choice(rest, min(per_class-1, len(rest)), replace=False)])
    df.loc[selected, "pilot"] = "candidate"
    # One distinct nearest stable control per case, exact annotation where available.
    features = ["n_discovery", "depth", "v_mean"]
    scaled = eligible[features] / eligible[features].std().replace(0, 1)
    for i in selected:
        if stable.empty:
            break
        same = stable[stable.annotation == df.at[i, "annotation"]]
        options = same.index if len(same) else stable.index
        j = (scaled.loc[options] - scaled.loc[i]).pow(2).sum(axis=1).idxmin()
        df.loc[j, ["pilot", "paired_to"]] = ["stable", f"{df.at[i, 'chrom']}:{df.at[i, 'start0']}"]
        stable = stable.drop(j)
    random_idx = rng.choice(eligible.index, min(len(eligible), background), replace=False)
    df.loc[random_idx, "random_subset"] = True
    df.loc[df.random_subset & (df.pilot == ""), "pilot"] = "random"
    df.loc[(df.chrom == EXAMPLE[0]) & (df.start0 == EXAMPLE[1]), "pilot"] = "example"
    return df[df.pilot != ""].copy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--pool", type=Path, default=POOL)
    p.add_argument("--genome", type=Path, default=GENOME)
    p.add_argument("--modkit", type=Path, default=MODKIT)
    p.add_argument("--annotation", type=Path, default=ANNOT)
    p.add_argument("--per-class", type=int, default=32)
    p.add_argument("--background", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261214)
    args = p.parse_args()
    if args.per_class < 1 or args.background < 0:
        p.error("Require --per-class >= 1 and --background >= 0")
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    splits = {}
    for split in ("test", "train", "val"):
        splits[split], = args.pool.glob(f"*_{split}_regions.bed")
    bins, pos, counts = collect(splits, args.genome, args.modkit)
    np.savez_compressed(out / "counts.npz", pos=pos, counts=counts, samples=SAMPLES)
    df = screen(bins, counts)
    annotate(df, args.annotation)
    pilot = select(df, args.per_class, args.background, args.seed)
    for name, frame in [("screen", df), ("pilot", pilot)]:
        frame.to_csv(out / f"{name}.tsv", sep="\t", index=False, float_format="%.10g")
    print(pd.crosstab(df.label, df.n_MW51E.ge(MIN_CPG)), pilot.pilot.value_counts(), sep="\n")
    meta = dict(args=vars(args), splits={str(x): sha(x) for x in splits.values()},
                min_depth=MIN_DEPTH, min_cpg=MIN_CPG, samples=SAMPLES,
                script=sha(__file__), files={f: sha(out / f) for f in ("counts.npz","screen.tsv","pilot.tsv")})
    (out / "frozen.json").write_text(json.dumps(meta, default=str, indent=2)+"\n")


if __name__ == "__main__":
    main()
