#!/usr/bin/env python
"""Marker-gene sanity check for the per-cell-type RNA tracks.

For every (group, L1) track we compute
  enrichment(gene) = mean signal over the marker locus / track background,
where the background is the mean over a couple of reference chromosomes (the
NFS link makes a full-genome mean far too slow).  A per-cell-type track is sane
when the markers of its own cell class are enriched on it and rank highest
among the nine L1 tracks of the same group.
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np
import pyBigWig

L1_ORDER = ["Glut", "GABA", "Astrocyte", "Microglia", "Oligo", "OPC",
            "Vascular", "Epen", "Immune"]
GROUPS = ["AMY_MC", "AMY_MW", "HPF_MC", "HPF_MW", "PFC_MC", "PFC_MW"]
CAT2L1 = {
    "Glutamatergic": "Glut",
    "GABAergic": "GABA",
    "Astrocyte": "Astrocyte",
    "Microglia": "Microglia",
    "Oligodendrocyte": "Oligo",
    "OPC": "OPC",
    "Vascular": "Vascular",
    "Immune": "Immune",
    "Epen": "Epen",
}


def load_markers(bed_tsv: str) -> list[dict]:
    rows = []
    with open(bed_tsv) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        idx = {k: i for i, k in enumerate(hdr)}
        for line in f:
            x = line.rstrip("\n").split("\t")
            if len(x) < len(hdr):
                continue
            rows.append({
                "gene": x[idx["gene"]],
                "cat": x[idx["celltype_category"]],
                "chrom": x[idx["coordinates"]].split(":")[0],
                "start": int(x[idx["merged_start"]]),
                "end": int(x[idx["merged_end"]]),
            })
    return rows


def region_mean(bw, chrom: str, start: int, end: int) -> float:
    if chrom not in bw.chroms():
        return float("nan")
    end = min(end, bw.chroms(chrom))
    if end <= start:
        return float("nan")
    v = np.asarray(bw.stats(chrom, start, end, type="mean", nBins=1), dtype=float)
    return float(v[0]) if v.size else float("nan")


def background(bw, chroms: list[str]) -> float:
    vals, wts = [], []
    for c in chroms:
        if c not in bw.chroms():
            continue
        ln = bw.chroms(c)
        v = np.asarray(bw.stats(c, 0, ln, type="mean", nBins=1), dtype=float)[0]
        if np.isfinite(v):
            vals.append(v)
            wts.append(ln)
    return float(np.average(vals, weights=wts)) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks-dir", default="/data2st1/junyi/output/rna1112/l1_tracks")
    ap.add_argument("--annotation", default="/data2st1/junyi/ref/marker_genes_body_prom2kb_annotation.tsv")
    ap.add_argument("--background-chroms", default="chr8,chr19")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--out-json", default="/home/junyichen/code/mmllm/deliverables/rna_l1_tracks/marker_check.json")
    args = ap.parse_args()

    markers = load_markers(args.annotation)
    bg_chroms = [c for c in args.background_chroms.split(",") if c]
    groups = [g for g in args.groups.split(",") if g]

    enrich: dict[str, dict[str, dict[str, float]]] = collections.defaultdict(dict)
    for g in groups:
        for l1 in L1_ORDER:
            p = os.path.join(args.tracks_dir, f"{g}_{l1}_track.bw")
            if not os.path.exists(p):
                print(f"[skip] {p}")
                continue
            bw = pyBigWig.open(p)
            bg = background(bw, bg_chroms)
            d = {}
            for m in markers:
                rm = region_mean(bw, m["chrom"], m["start"], m["end"])
                d[m["gene"]] = rm / bg if (bg and np.isfinite(rm)) else float("nan")
            bw.close()
            enrich[g][l1] = d
            print(f"[{g}] {l1:9s} bg={bg:.4g} done", flush=True)

    # rank of the matching L1 for every marker, per group
    summary: dict[str, dict] = {}
    for g, per_l1 in enrich.items():
        l1s = [l1 for l1 in L1_ORDER if l1 in per_l1]
        ranks, rows = [], []
        for m in markers:
            tgt = CAT2L1.get(m["cat"])
            if tgt is None or tgt not in l1s:
                continue
            vals = {l1: per_l1[l1].get(m["gene"], float("nan")) for l1 in l1s}
            if not np.isfinite(vals.get(tgt, float("nan"))):
                continue
            order = sorted((l1 for l1 in l1s if np.isfinite(vals[l1])),
                           key=lambda k: -vals[k])
            rank = order.index(tgt) + 1
            ranks.append(rank)
            rows.append({"gene": m["gene"], "expected": tgt, "rank": rank,
                         "enrich": vals[tgt],
                         "top": order[0], "top_enrich": vals[order[0]]})
        summary[g] = {
            "n_markers": len(ranks),
            "n_rank1": int(sum(1 for r in ranks if r == 1)),
            "mean_rank": float(np.mean(ranks)) if ranks else float("nan"),
            "rows": rows,
        }
        print(f"[{g}] rank1 {summary[g]['n_rank1']}/{summary[g]['n_markers']} "
              f"mean rank {summary[g]['mean_rank']:.2f}", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"enrichment": enrich, "summary": summary}, f, indent=1)
    print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
