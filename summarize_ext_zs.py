#!/usr/bin/env python3
"""Collect the external zero-shot matrix (single / hole 10-100 / whole-track absent)."""
from __future__ import annotations

import glob
import json
import os
import sys

CONDS = ["0", "10", "25", "50", "100", "absent"]
ROOT = sys.argv[1] if len(sys.argv) > 1 else "deliverables/external_zs_2026-11-17"


def newest(pat):
    hits = sorted(glob.glob(pat))
    return hits[-1] if hits else None


def read_244251(path):
    d = json.load(open(path))
    return d["pooled"]["5mc"]["r2"], d["pooled"]["5hmc"]["r2"], d["pooled"].get("n_masked_sites") or d["per_cell"]


def read_166423(path):
    d = json.load(open(path))
    return d["metrics"]["5mc"]["r2"], d["metrics"]["5hmc"]["r2"], d["metrics"]["5mc"].get("n_masked_sites")


def read_279860(path):
    d = json.load(open(path))
    return d["r2_5mc"], d["r2_5hmc"], d["n_cpg"]


def gather():
    rows = {}
    for cond in CONDS:
        tag = cond if cond != "absent" else None
        # GSE244251
        if cond == "absent":
            for t in ("5hmc", "5mc"):
                p = newest(f"{ROOT}/gse244251/selftrack_{t}/*.json")
                if p:
                    rows.setdefault(f"GSE244251::{t.upper()}", {})[cond] = read_244251(p)
        else:
            p = newest(f"{ROOT}/gse244251/hole{cond}/*.json")
            if p:
                m5c, h5c, _ = read_244251(p)
                rows.setdefault("GSE244251::5MC", {})[cond] = (m5c, h5c, None)
                rows.setdefault("GSE244251::5HMC", {})[cond] = (m5c, h5c, None)
        # GSE166423
        if cond == "absent":
            for t in ("5hmc", "5mc"):
                p = newest(f"{ROOT}/gse166423/selftrack_{t}/*.json")
                if p:
                    rows.setdefault(f"GSE166423::{t.upper()}", {})[cond] = read_166423(p)
        else:
            p = newest(f"{ROOT}/gse166423/hole{cond}/*.json")
            if p:
                m5c, h5c, n = read_166423(p)
                rows.setdefault("GSE166423::5MC", {})[cond] = (m5c, h5c, n)
                rows.setdefault("GSE166423::5HMC", {})[cond] = (m5c, h5c, n)
    for s in ("CBM_2", "CBM_3"):
        for cond in CONDS:
            f = f"{ROOT}/gse279860/{s}_selftrack_5hmc.json" if cond == "absent" else f"{ROOT}/gse279860/{s}_hole{cond}.json"
            if not os.path.exists(f):
                f2 = f.replace("selftrack_5hmc", "selftrack_5mc")
                if os.path.exists(f2):
                    f = f2
                else:
                    continue
            m5c, h5c, n = read_279860(f)
            rows.setdefault(f"GSE279860 {s}::5MC", {})[cond] = (m5c, h5c, n)
            rows.setdefault(f"GSE279860 {s}::5HMC", {})[cond] = (m5c, h5c, n)
    return rows


def fmt(x):
    return "—" if x is None else f"{x:+.3f}".replace("+", "")


def main():
    rows = gather()
    out = [f"# external zero-shot matrix ({len(rows)} rows)", "",
           "| dataset | track | " + " | ".join(CONDS) + " |",
           "|---|---|" + "---|" * len(CONDS)]
    for key in sorted(rows):
        name, track = key.split("::")
        vals = []
        for c in CONDS:
            v = rows[key].get(c)
            if not v:
                vals.append("—")
            else:
                idx = 0 if track == "5MC" else 1
                vals.append(fmt(v[idx]))
        out.append(f"| {name} | {track} | " + " | ".join(vals) + " |")
    # 5hmC and 5mC tables separately for the deck
    for want in ("5HMC", "5MC"):
        out += ["", f"## {want}", "", "| dataset | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
        for key in sorted(rows):
            name, track = key.split("::")
            if track != want:
                continue
            idx = 0 if track == "5MC" else 1
            vals = [fmt(rows[key][c][idx]) if c in rows[key] else "—" for c in CONDS]
            out.append(f"| {name} | " + " | ".join(vals) + " |")
    txt = "\n".join(out)
    os.makedirs("deliverables/pptx_2026-11-17", exist_ok=True)
    open("deliverables/pptx_2026-11-17/ext_zs_matrix.md", "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
