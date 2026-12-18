#!/usr/bin/env python
"""Inventory every training run actually on disk.

Walks the repo (and the external output tree), reads each result JSON's `args`
block, and derives (dataset, sample, track-basename) from the bedGraph inputs.
Prints one row per (dataset, sample) with the runs that touched it, so we can
tell "processed but never trained" from "trained" without guesswork.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

ROOTS = ["output", "/data1st1/junyi/output", "/data2st1/junyi/output"]


def track_key(path: str) -> tuple[str, str]:
    b = os.path.basename(str(path))
    b = re.sub(r"\.(bedGraph|bedgraph|bedGraph)\.gz$", "", b)
    b = re.sub(r"\.(bw|bigwig|bigWig)$", "", b)
    b = re.sub(r"^(GSM\d+_)|(GSE\d+_)|(_mm10)|(_hg38)|(_hg19)|(_scaled100)|(_cov9)|(_nofilter)", "", b)
    b = re.sub(r"[._-](5mC|5hmC|mc|hmc|m|h)$", "", b, flags=re.I)
    return b, os.path.basename(str(path))


def walk_json(root: Path):
    for dirpath, _dirs, files in os.walk(root):
        depth = dirpath[len(str(root)):].count(os.sep)
        if depth > 4:
            _dirs[:] = []
            continue
        for f in files:
            if f.endswith(".json") and ("results" in f or "args" in f or "_ft_" in f or "meta" in f):
                yield Path(dirpath) / f


def main() -> None:
    hits = defaultdict(list)
    seen = set()
    for r in ROOTS:
        root = Path(r)
        if not root.is_dir():
            continue
        for jf in walk_json(root):
            try:
                d = json.loads(jf.read_text(errors="ignore"))
            except Exception:
                continue
            args = d.get("args") if isinstance(d, dict) else None
            if not isinstance(args, dict):
                continue
            m5 = args.get("m5c_bedgraph") or []
            h5 = args.get("hm5c_bedgraph") or []
            dmr = str(args.get("dmr_csv", ""))
            if not m5 and not h5:
                continue
            pairs = []
            for p in (m5 if isinstance(m5, list) else [m5]):
                pairs.append(("5mC", p))
            for p in (h5 if isinstance(h5, list) else [h5]):
                pairs.append(("5hmC", p))
            samples = sorted({track_key(p)[0] for _m, p in pairs if p})
            key = (str(jf.parent.relative_to(root)), tuple(samples))
            if key in seen:
                continue
            seen.add(key)
            hits[jf.parent.relative_to(root)].append(
                (tuple(samples), os.path.basename(dmr), str(jf.name))
            )

    n = 0
    for run_dir in sorted(hits):
        for samples, dmr, jname in hits[run_dir]:
            n += 1
            print(f"{run_dir}\t{','.join(samples)[:90]}\t{os.path.basename(dmr)[:40]}\t{jname}")
    print(f"\ntotal runs with recorded inputs: {n}")


if __name__ == "__main__":
    main()
