#!/usr/bin/env python
"""Collect the per-L1 RNA bigWig outputs into a manifest + a compact summary."""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

L1_ORDER = ["Glut", "GABA", "Astrocyte", "Microglia", "Oligo", "OPC",
            "Vascular", "Epen", "Immune"]
GROUPS = ["AMY_MC", "AMY_MW", "HPF_MC", "HPF_MW", "PFC_MC", "PFC_MW"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data2st1/junyi/output/rna1112")
    ap.add_argument("--barcode-summary", default="/data2st2/junyi/output/sn0615/l1_barcodes/summary.tsv")
    ap.add_argument("--outdir", default="/home/junyichen/code/mmllm/deliverables/rna_l1_tracks")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    bc = pd.read_csv(args.barcode_summary, sep="\t") if os.path.exists(args.barcode_summary) else None
    bcmap = {}
    if bc is not None and {"group", "L1"} <= set(bc.columns):
        for _, r in bc.iterrows():
            bcmap[(r["group"], r["L1"])] = r

    rows, per_group = [], {}
    for g in GROUPS:
        sc = os.path.join(args.root, "l1_tracks", f"{g}_scale.json")
        scale = json.load(open(sc)) if os.path.exists(sc) else {}
        tot = os.path.join(args.root, "counts", f"{g}.totals.tsv")
        totals = {}
        if os.path.exists(tot):
            for line in open(tot):
                x = line.rstrip("\n").split("\t")
                if len(x) == 3 and x[1] not in ("-", "n_barcodes"):
                    try:
                        totals[x[0]] = int(x[2])
                    except ValueError:
                        pass
        val = os.path.join(args.root, "l1_tracks", f"{g}_validation.json")
        val = json.load(open(val)) if os.path.exists(val) else {}
        shares = {l1: np.nan for l1 in L1_ORDER}
        for l1 in L1_ORDER:
            d = val.get("per_l1", {}).get(l1, {})
            vv = [d[c]["signal_share"] for c in d if "signal_share" in d[c]]
            if vv:
                shares[l1] = float(np.mean(vv))
        per_group[g] = {
            "scale": scale,
            "sumL1_vs_bulk_pearson": {c: d.get("sumL1_vs_bulk_pearson") for c, d in val.get("chroms", {}).items()},
            "signal_share": shares,
            "assigned_reads": totals,
        }
        for l1 in L1_ORDER:
            p = os.path.join(args.root, "l1_tracks", f"{g}_{l1}_track.bw")
            if not os.path.exists(p):
                continue
            r = bcmap.get((g, l1))
            rows.append({
                "group": g,
                "L1": l1,
                "path": p,
                "size_MB": round(os.path.getsize(p) / 1e6, 1),
                "barcodes": int(r["n_unique_barcodes"]) if r is not None and "n_unique_barcodes" in r else -1,
                "assigned_reads": totals.get(l1, -1),
                "signal_share": round(float(shares[l1]), 4) if np.isfinite(shares[l1]) else np.nan,
                "sumL1_vs_bulk_pearson_chr8": round(float(val.get("chroms", {}).get("chr8", {}).get("sumL1_vs_bulk_pearson", np.nan)), 4),
                "sumL1_vs_bulk_pearson_chr19": round(float(val.get("chroms", {}).get("chr19", {}).get("sumL1_vs_bulk_pearson", np.nan)), 4),
            })

    df = pd.DataFrame(rows)
    out = os.path.join(args.outdir, "manifest.tsv")
    df.to_csv(out, sep="\t", index=False)
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(per_group, f, indent=1, default=float)
    print(df.to_string(index=False))
    print(f"\n{len(df)} tracks -> {out}")


if __name__ == "__main__":
    main()
