#!/usr/bin/env python
"""Unified validation across checkpoints trained under different masking protocols.

Why this exists
---------------
`evaluate()` derives its validation mask seed from the *training* seed
(`args.seed + 1000`), so two runs launched with seed 7 and seed 101 are scored on
two different sets of positions. Any comparison between them mixes "model
quality" with "which CpGs happened to be drawn". This script pins:

  * the validation windows  (the run's own val split, unchanged),
  * the scored positions    (`--eval-mask-seed`, identical for every model),
  * the masking protocol    (`--protocols`, identical for every model),
  * the loss coverage       (`hide_cpg`: every forward C inside the hole),

so the resulting table is apples to apples.

Usage
-----
    python eval_unified_val.py \
        --run A=output/AMY_MC/cCRE_cpg_mixedbudget/scratch100ep/2026-11-10-14-52-41_mixedbudget_scratch_best_80137.pt \
        --run B=output/AMY_MC/cCRE_cpg_budget50/scratch100ep/2026-11-10-14-52-46_budget50_scratch_best_80137.pt \
        --protocols 0,50 --eval-mask-seed 2007 --out deliverables/unified_val.md

Each `--run TAG=CKPT` also needs the run's `_results.json` for its architecture;
pass it explicitly with `--meta TAG=path.json` when the ckpt is not laid out as
`<prefix>_best_<n>.pt` next to `<prefix>_results.json`.
"""
from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

import torch

import run_multiquery_pretraining as R


def resolve_meta(ckpt: str, explicit: str | None) -> tuple[Namespace, int]:
    if explicit:
        meta_path = Path(explicit)
    else:
        stem = Path(ckpt)
        meta_path = Path(f"{stem.parent / stem.name.split('_best_')[0]}_results.json")
    if not meta_path.exists():
        raise SystemExit(f"missing results.json for {ckpt} (looked at {meta_path}); pass --meta")
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    return Namespace(**meta["args"]), int(meta["results"][0]["num_dmrs"])


def build_model(args: Namespace, prepared, query_tracks, context_tracks, device):
    model = R.MultiQueryMaskedPretrainingModel(
        seq_len=prepared.seq_len,
        hidden_dim=args.hidden_dim,
        use_positional_encoding=args.use_positional_encoding,
        num_blocks=args.num_blocks,
        fusion_type=args.fusion_type,
        num_queries=len(query_tracks),
        num_context_tracks=len(context_tracks),
        context_mode=args.context_mode,
    ).to(device)
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], metavar="TAG=CKPT",
                    help="checkpoint to score; repeatable")
    ap.add_argument("--meta", action="append", default=[], metavar="TAG=JSON",
                    help="explicit *_results.json per tag (optional)")
    ap.add_argument("--protocols", default="0,50",
                    help="comma list of mask_neighborhood_bp values applied to every model")
    ap.add_argument("--eval-mask-seed", type=int, default=2007,
                    help="single seed used for the validation mask in every model/protocol")
    ap.add_argument("--split", default="val")
    ap.add_argument("--loss-mask", default="hide_cpg", choices=["loss", "hide_cpg"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="")
    opts = ap.parse_args()

    if not opts.run:
        raise SystemExit("at least one --run TAG=CKPT is required")

    metas = dict(item.split("=", 1) for item in opts.meta)
    runs = []
    for item in opts.run:
        tag, ckpt = item.split("=", 1)
        args, num_dmrs = resolve_meta(ckpt, metas.get(tag))
        runs.append((tag, ckpt, args, num_dmrs))

    protocols = [int(p) for p in opts.protocols.split(",") if p.strip() != ""]
    device = torch.device(opts.device)

    # Data layout is shared by every run (same split, same tracks); take it from the first.
    _, _, ref_args, ref_num = runs[0]
    query_tracks, context_tracks = R.resolve_track_layout(ref_args)
    prepared = R.prepare_data(ref_num, ref_args, query_tracks + context_tracks)
    loader = prepared.val_loader if opts.split == "val" else prepared.test_loader
    if loader is None:
        raise SystemExit(f"no {opts.split} loader")

    rows = []
    for tag, ckpt, args, _ in runs:
        model = build_model(args, prepared, query_tracks, context_tracks, device)
        epoch, _ = R.load_model_from_checkpoint(model, ckpt, device)
        print(f"[{tag}] epoch={epoch} ckpt={ckpt}", flush=True)
        for bp in protocols:
            metrics = R.evaluate(
                model, loader, device, args.mask_fraction,
                query_tracks, context_tracks, amp=bool(args.amp),
                mask_seed=opts.eval_mask_seed,
                mask_neighborhood_bp=bp,
                loss_mask_mode=opts.loss_mask,
            )
            row = {"model": tag, "protocol_bp": bp, "n": metrics["eval_n_positions"]}
            for name in query_tracks:
                row[f"{name}_r2"] = round(float(metrics[f"val_{name}_r2"]), 4)
                row[f"{name}_rho"] = round(float(metrics[f"val_{name}_pearsonr"]), 4)
            rows.append(row)
            print("   " + json.dumps(row), flush=True)
        del model
        torch.cuda.empty_cache()

    if opts.out:
        header = ["model", "protocol_bp", "n"]
        for name in query_tracks:
            header += [f"{name}_r2", f"{name}_rho"]
        lines = ["| " + " | ".join(header) + " |",
                 "|" + "|".join(["---"] * len(header)) + "|"]
        for row in rows:
            lines.append("| " + " | ".join(str(row.get(k, "")) for k in header) + " |")
        Path(opts.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[done] wrote {opts.out}")


if __name__ == "__main__":
    main()
