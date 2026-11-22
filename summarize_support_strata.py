#!/usr/bin/env python
"""Turn support_strata_val.jsonl into the markdown tables used by the report."""
import json
from pathlib import Path
import sys

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else
           "deliverables/model_val_comparison_2026-11-17/support_strata_val.jsonl")
rows = [json.loads(line) for line in SRC.read_text().splitlines() if line.strip()]
ARMS = ["bp0", "A", "B", "W"]
TASKS = ["hole0", "hole10", "hole25", "hole50", "hole100", "selftrack"]


def cell(track, stratum, task, arm):
    hit = [r for r in rows if r["track"] == track and r["stratum"] == stratum
           and r["task"] == task and r["model"] == arm]
    if not hit:
        return "–"
    r = hit[0]
    if r["r2"] is None:
        return "–"
    return f"{r['r2']:.3f}"


def ncells(track, stratum, task, arm):
    hit = [r for r in rows if r["track"] == track and r["stratum"] == stratum
           and r["task"] == task and r["model"] == arm]
    return hit[0]["n"] if hit else 0


def table(track, stratum, label):
    out = [f"### {label} ({track})", "",
           "| arm | " + " | ".join(TASKS) + " |", "|" + "---|" * (len(TASKS) + 1)]
    for arm in ARMS:
        out.append(f"| {arm} | " + " | ".join(cell(track, stratum, t, arm) for t in TASKS) + " |")
    out += ["", "n: " + " · ".join(f"{t}={ncells(track, stratum, t, ARMS[0])}" for t in TASKS), ""]
    return "\n".join(out)


parts = []
for track in ("5hmc", "5mc"):
    parts.append(f"\n### {track.upper()} · all scored CpGs\n")
    parts.append(table(track, "all", "all scored CpGs"))
    parts.append(table(track, "in0", "0 other CpG inside the hole"))
    parts.append(table(track, "gap_gt250", "isolated: nearest CpG > 250 bp"))
    parts.append(table(track, "vis_gt250", "nearest visible CpG > 250 bp"))
    parts.append(table(track, "vis_none", "no visible CpG at all"))

text = "\n".join(parts)
Path("deliverables/pptx_2026-11-17/strata_tables.md").write_text(text)
print(text)
