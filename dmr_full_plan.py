"""Prepare paired segments in BED coordinates. Only the loader uses 1-based starts."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta

LENGTH = 16384
RADIUS = 250
WIDTH = 2 * RADIUS + 1
REGIONS = ("AMY", "HIP", "PFC")
BED_ROOT = Path("output/dmr_16kb_bins")
POOL = Path("output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep")
MIX = Path("output/ALL_GROUPS/mix50_island_outside/scratch3ep")
CKPT = MIX / "2026-12-07-16-07-30_M_gwft_best_758436.pt"


def read_sites(region):
    sites = pd.read_csv(BED_ROOT / f"{region}.16kb_sites.bed", sep="\t",
                        names=["chr", "start", "end", "dmr", "score", "bin_id", "mod"],
                        dtype={"chr": str})
    if sites.dmr.duplicated().any() or (sites.end <= sites.start).any():
        raise ValueError(f"Bad DMR intervals or repeated IDs in {region}")
    sites["center"] = (sites.start + sites.end) // 2
    return sites.sort_values(["chr", "bin_id", "center", "dmr"])


def windows(sites, sizes):
    # A 16,000 bp bin can be too wide for two flanks and a final CpG's G.
    for (chrom, bid), group in sites.groupby(["chr", "bin_id"], sort=False):
        rows = list(group.itertuples(index=False))
        while rows:
            stop = rows[0].center + LENGTH - WIDTH
            n = sum(r.center < stop for r in rows)
            subset, rows = rows[:n], rows[n:]
            midpoint = (subset[0].center + subset[-1].center + 1) // 2
            w0 = max(0, min(midpoint - LENGTH // 2 + 1, sizes[chrom] - LENGTH - 2))
            if (subset[0].center - RADIUS < w0 or
                    subset[-1].center + RADIUS + 1 >= w0 + LENGTH):
                raise ValueError(f"Clipped DMR segment at {chrom}:{bid}")
            yield chrom, w0, subset


def intervals(sites):
    # Merge the union of all called intervals AND all scoring footprints per brain.
    result = {}
    for chrom, group in sites.groupby("chr"):
        starts = np.minimum(group.start, group.center - RADIUS)
        ends = np.maximum(group.end, group.center + RADIUS + 1)
        merged = []
        for a, b in sorted(zip(starts, ends)):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(b, merged[-1][1])
            else:
                merged.append([a, b])
        result[chrom] = np.array(merged).T
    return result


def control_candidates(cpg, w0, blocked):
    # s is a segment start. Exclude the last base so a G can follow the last C.
    starts, ends = blocked
    valid = np.ones(LENGTH - WIDTH, dtype=bool)
    for i in range(ends.searchsorted(w0, side="right"), starts.searchsorted(w0 + LENGTH)):
        valid[max(0, starts[i] - w0 - WIDTH + 1):ends[i] - w0] = False
    prefix = np.empty(LENGTH + 1, dtype=np.int32)
    prefix[0] = 0
    np.cumsum(cpg, out=prefix[1:])
    counts = prefix[WIDTH:-1] - prefix[:-WIDTH-1]
    eligible = np.flatnonzero(valid & (counts > 0))
    return eligible, counts[eligible]


def choose_control(eligible, counts, target, start):
    if target == 0 or not len(eligible):
        return -1, 0
    diff = np.abs(counts - target)
    ties = np.flatnonzero(diff == diff.min())
    # Prefer a control at the same distance from the centre of this model window.
    mirror = LENGTH - WIDTH - start
    i = ties[np.argmin(np.minimum(abs(eligible[ties] - mirror), abs(eligible[ties] - start)))]
    return int(eligible[i]), int(counts[i])


def offsets(sequence):
    seq = np.frombuffer(sequence.upper().encode("ascii"), dtype=np.uint8)
    return np.r_[(seq[:-1] == ord("C")) & (seq[1:] == ord("G")), False]


def split_intervals(directory, stamp):
    lookup = defaultdict(list)
    for split in ("train", "val", "test"):
        path = directory / f"{stamp}_{split}_regions.bed"
        for line in path.open():
            chrom, start, end, *_ = line.split()
            lookup[(chrom.removeprefix("chr"), split)].append((int(start)-1, int(end)))
    return {k: np.sort(np.array(list(set(v))).T, axis=1) for k, v in lookup.items()}


def split_overlap(lookup, chrom, w0):
    overlap = []
    for split in ("train", "val", "test"):
        if (chrom, split) in lookup:
            a, b = lookup[chrom, split]
            if a.searchsorted(w0 + LENGTH) > b.searchsorted(w0, side="right"):
                overlap.append(split)
    return ",".join(overlap) or "none"


def make_plan(region, genome, pool, mix):
    sites = read_sites(region)
    blocked = intervals(sites)
    sizes = {c: len(genome["chr"+c]) for c in sites.chr.unique()}
    rows = []
    for wi, (chrom, w0, group) in enumerate(windows(sites, sizes)):
        cpg = offsets(genome["chr" + chrom][w0:w0 + LENGTH].seq)
        eligible, counts = control_candidates(cpg, w0, blocked[chrom])
        pool6_overlap = split_overlap(pool, chrom, w0)
        mix50_overlap = split_overlap(mix, chrom, w0)
        for site in group:
            start = site.center - RADIUS - w0
            n = int(cpg[start:start + WIDTH].sum())
            ctrl, nc = choose_control(eligible, counts, n, start)
            kind = ("no_cpg" if not n else "no_control" if not nc else
                    "exact" if n == nc else "nearest")
            rows.append(dict(dmr=site.dmr, chr=chrom, center=site.center, n_cpg=n,
                             bin_id=site.bin_id, window_id=wi, window_start=w0,
                             segment_start=w0+start, control_start=w0+ctrl if nc else -1,
                             control_n_cpg=nc, match=kind,
                             pool6_overlap=pool6_overlap, mix50_overlap=mix50_overlap))
    plan = pd.DataFrame(rows)
    if len(plan) != len(sites) or set(plan.dmr) != set(sites.dmr):
        raise ValueError("Not all DMR IDs accounted for")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    genome = Fasta("/data2st1/junyi/ref/GRCm38.p6.genome.fa", rebuild=False)
    pool = split_intervals(POOL, "2026-11-17-20-13-30")
    mix = split_intervals(MIX, "2026-12-07-16-07-30")
    for region in REGIONS:
        plan = make_plan(region, genome, pool, mix)
        path = args.output / f"{region}.plan.csv"
        plan.to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(region, len(plan), plan.window_id.nunique(), plan.match.value_counts().to_dict(), flush=True)
