#!/usr/bin/env python
"""Cross-sample evaluation for single-site, mixed-width and whole-track recovery.

One target loader is shared by all supplied checkpoints. Every model sees the same
windows and seeded masks. Off-diagonal (train_sample != target) is zero-shot.

Tasks
  single      legacy one-base CpG mask; score masked forward CpG C positions
  mixed       training mixed-width HIDDEN-CpG budget; score every hidden forward C
  whole_5mc   5mC track absent; score ALL forward CpG C positions
  whole_5hmc  5hmC track absent; score ALL forward CpG C positions

For whole-track tasks, the non-target tracks use the same single-site mask as the
main test, matching training's combination of position masking + track absence.
"""
from __future__ import annotations

import argparse
import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

import run_multiquery_pretraining as R


def load_meta(path: str) -> tuple[Namespace, int]:
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    return Namespace(**meta["args"]), int(meta["results"][0]["num_dmrs"])


def new_stat(device: torch.device) -> dict:
    # Keep reductions on GPU: copying y/p to CPU for every model/task/batch causes
    # hundreds of tiny synchronizations and dominates evaluation time.
    return dict(n=0, sums=torch.zeros(6, dtype=torch.float64, device=device))


def add_stat(stat: dict, y: torch.Tensor, p: torch.Tensor) -> None:
    y, p = y.detach().float(), p.detach().float()
    stat["n"] += y.numel()
    stat["sums"] += torch.stack(((y * y).sum(), (p * p).sum(), (y * p).sum(), ((y - p) ** 2).sum(),
                                 y.sum(), p.sum())).to(dtype=torch.float64)


def finish_stat(stat: dict) -> dict[str, float]:
    n = int(stat["n"])
    if n < 2:
        return dict(n=n, r2=float("nan"), rho=float("nan"), mse=float("nan"))
    sy2, sp2, syp, sse, sy, sp = stat["sums"].cpu().tolist()
    sst = max(sy2 - sy ** 2 / n, 1e-12)
    den = max((sy2 - sy ** 2 / n) * (sp2 - sp ** 2 / n), 1e-24) ** 0.5
    return dict(n=n, r2=1.0 - sse / sst, rho=(syp - sy * sp / n) / den, mse=sse / n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--target-meta", required=True)
    ap.add_argument("--run", action="append", required=True, metavar="TAG=CKPT")
    ap.add_argument("--meta", action="append", required=True, metavar="TAG=JSON")
    ap.add_argument("--eval-mask-seed", type=int, default=2007)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--max-batches", type=int, default=0, help="smoke-test only; 0 = full test")
    opts = ap.parse_args()

    out = Path(opts.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    metas = dict(x.split("=", 1) for x in opts.meta)
    runs = [x.split("=", 1) for x in opts.run]
    target_args, num_dmrs = load_meta(opts.target_meta)
    # Keep BED side-effects out of the original training directories.
    target_args.output_csv = str(out.parent / f"{opts.target}_eval_regions.csv")
    query_tracks, context_tracks = R.resolve_track_layout(target_args)
    if query_tracks != ["5mc", "5hmc"]:
        raise ValueError(f"unexpected query layout: {query_tracks}")
    prepared = R.prepare_data(num_dmrs, target_args, query_tracks + context_tracks)
    loader = prepared.test_loader
    if loader is None:
        raise RuntimeError("target has no test loader")
    device = torch.device(opts.device)
    widths = tuple(int(x) for x in str(target_args.mask_widths).replace(" ", "").split(",") if x)
    print(f"[target={opts.target}] test={prepared.test_regions} widths={widths} "
          f"models={[x[0] for x in runs]} seed={opts.eval_mask_seed}", flush=True)

    # Load all six small models once, then share each expensive disk/CPU batch across
    # all of them. This changes neither masks nor math; it avoids reading each target
    # dataset six times and makes the cross-sample matrix much faster.
    models, model_args, epochs = {}, {}, {}
    for tag, ckpt in runs:
        args, _ = load_meta(metas[tag])
        model = R.MultiQueryMaskedPretrainingModel(
            seq_len=prepared.seq_len, hidden_dim=args.hidden_dim,
            use_positional_encoding=args.use_positional_encoding,
            num_blocks=args.num_blocks, fusion_type=args.fusion_type,
            num_queries=len(query_tracks), num_context_tracks=len(context_tracks),
            context_mode=args.context_mode).to(device)
        epochs[tag], _ = R.load_model_from_checkpoint(model, ckpt, device)
        model.eval()
        models[tag], model_args[tag] = model, args
    stats = {(tag, task, track): new_stat(device) for tag, _ in runs for task, tracks in {
        "single": query_tracks, "mixed": query_tracks,
        "whole_5mc": ["5mc"], "whole_5hmc": ["5hmc"],
    }.items() for track in tracks}

    out.write_text("", encoding="utf-8")
    t0 = time.time()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if opts.max_batches and batch_index >= opts.max_batches:
                break
            queries = [x.to(device) for x in batch[:len(query_tracks)]]
            context = [x.to(device) for x in batch[len(query_tracks):len(query_tracks)+len(context_tracks)]]
            sequence = batch[len(query_tracks)+len(context_tracks)].to(device)
            base_ids = batch[len(query_tracks)+len(context_tracks)+1]
            seed = opts.eval_mask_seed + batch_index
            single = R.sample_position_mask(base_ids, target_args.mask_fraction, seed=seed).to(device)
            mixed, _ = R.generate_cpg_mixed_budget_mask(
                base_ids, target_args.mask_fraction, widths or (0, 10, 25, 50, 100), seed=seed)
            mixed = mixed.to(device)
            fwd = R.find_forward_cpg_positions(base_ids).unsqueeze(-1).float().to(device)
            bsz = queries[0].shape[0]

            for task in ["single", "mixed", "whole_5mc", "whole_5hmc"]:
                if task == "single":
                    hide, extra = single, {}
                elif task == "mixed":
                    hide, extra = mixed, {}
                else:
                    hide = single
                    present = [torch.ones((bsz, 1, 1), device=device) for _ in query_tracks]
                    present[0 if task == "whole_5mc" else 1] = torch.zeros((bsz, 1, 1), device=device)
                    extra = {
                        "query_present": present,
                        "track_present": [torch.ones((bsz, 1, 1), device=device) for _ in context_tracks],
                        "sequence_present": torch.ones((bsz, 1, 1), device=device),
                    }
                for tag, model in models.items():
                    args = model_args[tag]
                    amp_dtype = torch.bfloat16 if args.amp else torch.float32
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=bool(args.amp)):
                        preds = model(queries, sequence, context, position_mask=hide, **extra)
                    for ti, track in enumerate(query_tracks):
                        if task == "whole_5mc" and track != "5mc":
                            continue
                        if task == "whole_5hmc" and track != "5hmc":
                            continue
                        score = fwd.bool() if task.startswith("whole_") else (hide * fwd).bool()
                        add_stat(stats[(tag, task, track)], queries[ti][score], preds[ti][score])
            if (batch_index + 1) % 25 == 0:
                print(f"  [all_models] {batch_index+1}/{len(loader)} batches", flush=True)

    elapsed = time.time() - t0
    with out.open("a", encoding="utf-8") as fh:
        for tag, ckpt in runs:
            for (row_tag, task, track), stat in stats.items():
                if row_tag != tag:
                    continue
                row = {"train_sample": tag, "target_sample": opts.target, "task": task,
                       "track": track, "checkpoint": ckpt, "epoch": int(epochs[tag]),
                       "eval_mask_seed": opts.eval_mask_seed, "eval_seconds_all_models": round(elapsed, 2),
                       **finish_stat(stat)}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print("  RESULT " + json.dumps(row), flush=True)
    print(f"[done] {out}; all_models_seconds={elapsed:.2f}", flush=True)


if __name__ == "__main__":
    main()
