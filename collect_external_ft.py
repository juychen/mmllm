#!/usr/bin/env python3
"""Collect every external-sample fine-tune result json into one markdown table.

Scans:
  output/GSE212634_ft/*/*_ft_results.json        (OC/ON, final mixwidth recipe)
  output/GSE166423_mbwhole_ft/*/*_ft_results.json (P0/P7/Adult, final recipe)
  output/GSE166423_finetune/*/*_ft_results.json   (Adult, old 11-02 recipe)
Writes deliverables/external_ft_summary_<date>.md and prints the table.
"""
import json
import os
import re
import sys
from datetime import date

ROOT = os.path.dirname(os.path.abspath(__file__))
PATTERNS = [
    ("GSE212634_ft", "output/GSE212634_ft"),
    ("GSE166423_mbwhole_ft", "output/GSE166423_mbwhole_ft"),
    ("GSE166423_finetune", "output/GSE166423_finetune"),
]


def load_runs():
    runs = []
    for cohort, base in PATTERNS:
        base = os.path.join(ROOT, base)
        if not os.path.isdir(base):
            continue
        for sub in sorted(os.listdir(base)):
            d = os.path.join(base, sub)
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                if not fn.endswith("_ft_results.json"):
                    continue
                try:
                    rec = json.load(open(os.path.join(d, fn)))["results"][0]
                except Exception as exc:  # noqa: BLE001
                    print(f"[skip] {fn}: {exc}", file=sys.stderr)
                    continue
                runs.append({
                    "cohort": cohort,
                    "run": sub.replace("_ft30ep", ""),
                    "file": os.path.join(d, fn),
                    "train": rec.get("split_info", {}).get("train_windows"),
                    "val": rec.get("split_info", {}).get("val_windows"),
                    "test": rec.get("split_info", {}).get("test_windows"),
                    "best_ep": rec.get("best_epoch"),
                    "val_5mc": rec.get("final_val_r2", {}).get("5mc"),
                    "test_5mc": rec.get("test_r2", {}).get("5mc"),
                    "rho_5mc": rec.get("test_pearsonr", {}).get("5mc"),
                    "test_5hmc": rec.get("test_r2", {}).get("5hmc"),
                    "rho_5hmc": rec.get("test_pearsonr", {}).get("5hmc"),
                })
    return runs


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    runs = load_runs()
    if not runs:
        print("no results found")
        return 0
    lines = ["# 外部样本 fine-tune 汇总", "",
             f"生成时间：{date.today().isoformat()}", "",
             "| 队列 | run | train/val/test | best ep | val R² 5mC | test R² 5mC | test ρ 5mC | test R² 5hmC | test ρ 5hmC |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        lines.append(
            f"| {r['cohort']} | {r['run']} | {r['train']}/{r['val']}/{r['test']} | {r['best_ep']} "
            f"| {fmt(r['val_5mc'])} | {fmt(r['test_5mc'])} | {fmt(r['rho_5mc'])} "
            f"| {fmt(r['test_5hmc'])} | {fmt(r['rho_5hmc'])} |")
    table = "\n".join(lines) + "\n"
    out = os.path.join(ROOT, "deliverables", f"external_ft_summary_{date.today().isoformat()}.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        fh.write(table)
    print(table)
    print(f"[written] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
