#!/usr/bin/env python
"""Aggregate every recorded training run into (dataset dir -> trained samples)."""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

ROOTS = ["output", "/data1st1/junyi/output", "/data2st1/junyi/output"]


def sample_of(path: str) -> str:
    b = os.path.basename(str(path))
    b = re.sub(r"\.(bedGraph|bedgraph|bigwig|bigWig|bw)\.gz$", "", b)
    b = re.sub(r"\.(bw|bigwig|bigWig)$", "", b)
    return b


def walk_json(root: Path):
    for dirpath, dirs, files in os.walk(root):
        if dirpath[len(str(root)):].count(os.sep) > 4:
            dirs[:] = []
            continue
        for f in files:
            if f.endswith(".json"):
                yield Path(dirpath) / f


def main() -> None:
    per_ds = defaultdict(set)
    runs = defaultdict(int)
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
            tracks = []
            for k in ("m5c_bedgraph", "hm5c_bedgraph"):
                v = args.get(k)
                if isinstance(v, str):
                    tracks.append(v)
                elif isinstance(v, list):
                    tracks.extend(v)
            if not tracks:
                continue
            for t in tracks:
                p = str(t)
                dsdir = os.path.basename(os.path.dirname(p))
                per_ds[dsdir].add(sample_of(p))
            runs[os.path.dirname(str(jf))] += 1

    print(f"{'dataset dir':45s} {'#samples':>8s}  samples")
    for ds in sorted(per_ds, key=lambda x: -len(per_ds[x])):
        ss = sorted(per_ds[ds])
        print(f"{ds[:45]:45s} {len(ss):8d}  {','.join(ss)[:110]}")


if __name__ == "__main__":
    main()
