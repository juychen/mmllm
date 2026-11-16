#!/usr/bin/env python
"""One fair validation table for models trained under different masking regimes.

Every model is scored on

  * the same validation windows            (the run's own `val` split),
  * the same set of scored positions       (`--eval-mask-seed`, one seed for all),
  * the same loss coverage                 (every forward C inside the hole),
  * the same task grid                    (`--tasks`),

so "A beat B" means "A beat B on the same question", not "A was asked an easier
question".

Tasks
-----
  hole<bp>       hide C/G +/- bp around the selected CpGs, score every hidden C
  single         the legacy single-base mask (one base per selected CpG)
  selftrack      the 5hmC query track is entirely absent for the window
  5mc            the 5mC query track is entirely absent
  both           both query tracks absent

Usage
-----
    python eval_unified_suite.py \
      --run A=path/to/A_best_80137.pt \
      --run W=path/to/wholedrop_best_80137.pt \
      --tasks hole0,hole50,selftrack --eval-mask-seed 2007 \
      --out deliverables/unified_suite_2026-11-16.md
"""
from __future__ import annotations

import argparse
import json
import time
from argparse import Namespace
from pathlib import Path

import torch

import run_multiquery_pretraining as R
from probe_modality_dropout import PresenceSampler


class BothSampler(PresenceSampler):
    """Both query tracks absent (5mC and 5hmC)."""

    def __call__(self, n: int):
        out = super().__call__(n)
        if self.mode == "both":
            absent = out["query_present"][0]
            out["query_present"] = [absent for _ in range(self.num_q)]
        return out


def resolve_meta(ckpt: str, explicit: str | None) -> tuple[Namespace, int]:
    meta_path = Path(explicit) if explicit else Path(
        f"{Path(ckpt).parent / Path(ckpt).name.split('_best_')[0]}_results.json")
    if not meta_path.exists():
        raise SystemExit(f"missing {meta_path}; pass --meta TAG=path.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return Namespace(**meta["args"]), int(meta["results"][0]["num_dmrs"])


def parse_tasks(spec: str):
    tasks = []
    for item in (t.strip() for t in spec.split(",") if t.strip()):
        if item.startswith("hole"):
            tasks.append(("hole", int(item[4:])))
        elif item == "single":
            tasks.append(("single", 0))
        elif item in {"selftrack", "5mc", "both"}:
            tasks.append((item, 0))
        else:
            raise SystemExit(f"unknown task {item!r}")
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], metavar="TAG=CKPT")
    ap.add_argument("--meta", action="append", default=[], metavar="TAG=JSON")
    ap.add_argument("--tasks", default="hole0,hole50,selftrack")
    ap.add_argument("--eval-mask-seed", type=int, default=2007)
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="")
    opts = ap.parse_args()
    if not opts.run:
        raise SystemExit("need at least one --run TAG=CKPT")

    metas = dict(m.split("=", 1) for m in opts.meta)
    runs = [(t, c, *resolve_meta(c, metas.get(t))) for t, c in
            (r.split("=", 1) for r in opts.run)]
    tasks = parse_tasks(opts.tasks)
    device = torch.device(opts.device)

    _, _, ref_args, ref_num = runs[0]
    query_tracks, context_tracks = R.resolve_track_layout(ref_args)
    prepared = R.prepare_data(ref_num, ref_args, query_tracks + context_tracks)
    loader = prepared.val_loader if opts.split == "val" else prepared.test_loader
    if loader is None:
        raise SystemExit(f"no {opts.split} loader")

    rows = []
    for tag, ckpt, args, _ in runs:
        model = R.MultiQueryMaskedPretrainingModel(
            seq_len=prepared.seq_len, hidden_dim=args.hidden_dim,
            use_positional_encoding=args.use_positional_encoding,
            num_blocks=args.num_blocks, fusion_type=args.fusion_type,
            num_queries=len(query_tracks), num_context_tracks=len(context_tracks),
            context_mode=args.context_mode).to(device)
        epoch, _ = R.load_model_from_checkpoint(model, ckpt, device)
        print(f"[{tag}] epoch={epoch}", flush=True)
        for kind, bp in tasks:
            sampler, nb = None, bp
            if kind == "single":
                raise SystemExit("the single-base protocol is not built into evaluate(); "
                                 "use probe_mask_regimes.py for that column")
            if kind in {"selftrack", "5mc", "both"}:
                sampler = BothSampler(kind if kind != "selftrack" else "self", 1.0,
                                      len(query_tracks), len(context_tracks), device)
            t0 = time.time()
            metrics = R.evaluate(
                model, loader, device, args.mask_fraction, query_tracks, context_tracks,
                amp=bool(args.amp), mask_seed=opts.eval_mask_seed,
                mask_neighborhood_bp=nb, loss_mask_mode="hide_cpg", presence_fn=sampler)
            row = {"model": tag, "task": kind if kind != "hole" else f"hole{bp}",
                   "n": metrics["eval_n_positions"], "sec": round(time.time() - t0)}
            for name in query_tracks:
                row[f"{name}_r2"] = round(float(metrics[f"val_{name}_r2"]), 4)
                row[f"{name}_rho"] = round(float(metrics[f"val_{name}_pearsonr"]), 4)
            rows.append(row)
            print("   " + json.dumps(row), flush=True)
        del model
        torch.cuda.empty_cache()

    if opts.out:
        cols = ["model", "task", "n"] + [f"{n}_{m}" for n in query_tracks for m in ("r2", "rho")]
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for row in rows:
            lines.append("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
        Path(opts.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[done] {opts.out}")


if __name__ == "__main__":
    main()
