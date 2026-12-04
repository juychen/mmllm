#!/usr/bin/env python
"""Whole-genome 16-kb tiling windows (mouse mm10 / GRCm38) for the genome-wide
fine-tune experiment.

Two things this produces that the cCRE set cannot give us:

  1. `genomewide_pool.bed`   — every 16,384 bp tile on the TRAIN chromosomes
     (chr1-7, chr10-19) that carries at least `--min-cpg` measured CpGs in the
     m5C track.  Not cCRE-centred, so it includes intergenic / CpG-poor /
     repeat-rich windows.
  2. `genomewide_test.bed`   — the same tiling on the HELD-OUT chromosomes
     (chr8, chr9, chrX, chrY), which are exactly the cCRE test chromosomes, so
     no window here can have been seen by pool6 or by any of the cCRE arms.
  3. `genomewide_density.tsv` — per-tile CpG counts, for stratifying the
     evaluation by CpG density (the whole point of going genome-wide).

CpG counting streams the m5C bedGraph once (sorted), so it is O(n) and needs no
tabix index.  A tile with a CpG count of 0 is dropped: there is nothing to
score there.

Usage
-----
    python make_genomewide_windows.py \
      --m5c-bedgraph /data2st1/junyi/output/llm0401/processed_meth/MC_AMY.CG.m.bedGraph.gz \
      --hm5c-bedgraph /data2st1/junyi/output/llm0401/processed_meth/MC_AMY.CG.h.bedGraph.gz \
      --fai /data2st1/junyi/ref/GRCm38.p6.genome.fa.fai \
      --out-dir deliverables/genomewide_2026-12-03 --min-cpg 25
"""
from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

TRAIN_CHROMS = [f"chr{i}" for i in list(range(1, 8)) + list(range(10, 20))]
TEST_CHROMS = ["chr8", "chr9", "chrX", "chrY"]
FAI_ORDER = {c: i for i, c in enumerate(TRAIN_CHROMS + TEST_CHROMS)}


def read_fai(path: str) -> dict[str, int]:
    sizes = {}
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) >= 2:
                sizes[f[0]] = int(f[1])
    return sizes


def tile(sizes: dict[str, int], chroms: list[str], length: int) -> list[tuple[str, int, int]]:
    out = []
    for c in chroms:
        if c not in sizes:
            print(f"[warn] {c} missing from fai", file=sys.stderr)
            continue
        for s in range(0, sizes[c] - length + 1, length):
            out.append((c, s, s + length))
    return out


def count_per_tile(bedgraph: str, tiles: list[tuple[str, int, int]], length: int) -> dict[int, int]:
    """Count bedGraph rows (== CpG sites) per tile."""
    idx_by_chrom: dict[str, dict[int, int]] = {}
    for i, (c, s, _e) in enumerate(tiles):
        idx_by_chrom.setdefault(c, {})[s] = i
    counts = {i: 0 for i in range(len(tiles))}
    cur_chrom = None
    cur_map: dict[int, int] = {}
    n_lines = 0
    with gzip.open(bedgraph, "rt") as fh:
        for line in fh:
            n_lines += 1
            f = line.split("\t", 2)
            if len(f) < 3:
                continue
            c = f[0]
            if not c.startswith("chr"):
                c = "chr" + c
            if c != cur_chrom:
                if c not in idx_by_chrom:
                    # skip a chromosome we do not tile
                    cur_chrom, cur_map = c, {}
                    continue
                cur_chrom, cur_map = c, idx_by_chrom[c]
            pos = int(f[1])
            i = cur_map.get((pos // length) * length)
            if i is not None:
                counts[i] += 1
            if n_lines % 5_000_000 == 0:
                print(f"  ... {n_lines/1e6:.0f}M rows, {cur_chrom}", file=sys.stderr)
    print(f"  read {n_lines/1e6:.1f}M bedGraph rows", file=sys.stderr)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m5c-bedgraph", required=True)
    ap.add_argument("--hm5c-bedgraph", required=True)
    ap.add_argument("--fai", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--length", type=int, default=16384)
    ap.add_argument("--min-cpg", type=int, default=25,
                    help="minimum measured CpGs in a tile to keep it (default 25)")
    ap.add_argument("--eval-per-quintile", type=int, default=600,
                    help="test tiles sampled per CpG-density quintile (default 600)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sizes = read_fai(args.fai)

    pool_tiles = tile(sizes, TRAIN_CHROMS, args.length)
    test_tiles = tile(sizes, TEST_CHROMS, args.length)
    print(f"tiles: train-chrom pool {len(pool_tiles):,} / test-chrom {len(test_tiles):,}", file=sys.stderr)

    print("[1/3] counting 5mC CpGs per tile ...", file=sys.stderr)
    n5mc = count_per_tile(args.m5c_bedgraph, pool_tiles, args.length)
    print("[2/3] counting 5hmC CpGs per tile ...", file=sys.stderr)
    n5hmc = count_per_tile(args.hm5c_bedgraph, pool_tiles, args.length)
    print("[3/3] writing ...", file=sys.stderr)
    ntest = count_per_tile(args.m5c_bedgraph, test_tiles, args.length)

    kept = [i for i in range(len(pool_tiles)) if min(n5mc[i], n5hmc[i]) >= args.min_cpg]
    with open(out / "genomewide_pool.bed", "w") as fh:
        for k, i in enumerate(kept):
            c, s, e = pool_tiles[i]
            fh.write(f"{c}\t{s}\t{e}\t{k}\n")
    with open(out / "genomewide_test.bed", "w") as fh:
        for k, (c, s, e) in enumerate(test_tiles):
            fh.write(f"{c}\t{s}\t{e}\t{k}\n")
    with open(out / "genomewide_density.tsv", "w") as fh:
        fh.write("chr\tstart\tend\tn_5mc\tn_5hmc\tkept\n")
        for i, (c, s, e) in enumerate(pool_tiles):
            fh.write(f"{c}\t{s}\t{e}\t{n5mc[i]}\t{n5hmc[i]}\t{int(i in set(kept))}\n")

    # --- evaluation beds: test chroms, stratified by CpG density ------------
    import random
    random.seed(args.seed)
    with open(out / "genomewide_test_density.tsv", "w") as fh:
        fh.write("chr\tstart\tend\tn_5mc\tquintile\tsampled\n")
        order = sorted(range(len(test_tiles)), key=lambda i: ntest[i])
        q_size = len(order) / 5.0
        sampled: set[int] = set()
        for q in range(5):
            lo, hi = int(q * q_size), int((q + 1) * q_size)
            members = order[lo:hi]
            take = random.sample(members, min(args.eval_per_quintile, len(members)))
            sampled.update(take)
            with open(out / f"genomewide_test_q{q+1}.bed", "w") as fq:
                for k, i in enumerate(sorted(take)):
                    c, st, en = test_tiles[i]
                    fq.write(f"{c}\t{st}\t{en}\t{q*100000+k}\n")
        for i in range(len(test_tiles)):
            c, st, en = test_tiles[i]
            rank = order.index(i)
            fh.write(f"{c}\t{st}\t{en}\t{ntest[i]}\t{int(rank / q_size) + 1}\t{int(i in sampled)}\n")
        with open(out / "genomewide_test_sample.bed", "w") as fh:
            for k, i in enumerate(sorted(sampled)):
                c, st, en = test_tiles[i]
                fh.write(f"{c}\t{st}\t{en}\t{k}\n")
        print(f"eval sample: {len(sampled):,} tiles "
              f"({args.eval_per_quintile} per quintile x 5)")

    # meta dmr bed: pool + test tiles, so a test bed can carve out the test split
    with open(out / "genomewide_pool_plus_test.bed", "w") as fh:
        k = 0
        for i in kept:
            c, s0, e0 = pool_tiles[i]
            fh.write(f"{c}\t{s0}\t{e0}\t{k}\n"); k += 1
        for c, s0, e0 in test_tiles:
            fh.write(f"{c}\t{s0}\t{e0}\t{k}\n"); k += 1

    import statistics
    dens = sorted(min(n5mc[i], n5hmc[i]) for i in range(len(pool_tiles)))
    n = len(dens)
    print(f"pool tiles {n:,} -> kept {len(kept):,} (min-cpg {args.min_cpg})")
    print(f"test tiles {len(test_tiles):,} (5mC CpG median {statistics.median(ntest.values()):.0f})")
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        print(f"  pool density p{int(q*100):02d} = {dens[min(n-1, int(q*n))]:,} CpGs / 16 kb")


if __name__ == "__main__":
    main()
