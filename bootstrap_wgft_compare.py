#!/usr/bin/env python
"""Per-window SSE/SST for several checkpoints on the same test loader.

Writes an .npz with, for every evaluated window(=row) and both query heads:
  sse[2, N]  sst[2, N]  npos[N]  cluster[N]  (cluster = full-genome window index)

Everything else (windows, mask seed, hole width, loss coverage) is identical
across models, so R2 differences are exactly (SSE_A - SSE_B) / SST and can be
bootstrapped as a paired comparison.
"""
from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

import run_multiquery_pretraining as R


def resolve_meta(ckpt: str, explicit: str | None):
    meta_path = Path(explicit) if explicit else Path(
        f"{Path(ckpt).parent / Path(ckpt).name.split('_best_')[0]}_results.json")
    if not meta_path.exists():
        raise SystemExit(f"missing {meta_path}; pass --meta TAG=path.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return Namespace(**meta["args"]), int(meta["results"][0]["num_dmrs"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], metavar="TAG=CKPT")
    ap.add_argument("--meta", action="append", default=[], metavar="TAG=JSON")
    ap.add_argument("--split", default="test")
    ap.add_argument("--eval-mask-seed", type=int, default=2007)
    ap.add_argument("--hole-bp", type=int, default=50)
    ap.add_argument("--outdir", required=True)
    opts = ap.parse_args()

    metas = dict(m.split("=", 1) for m in opts.meta)
    runs = [(t, c, *resolve_meta(c, metas.get(t))) for t, c in
            (r.split("=", 1) for r in opts.run)]
    device = torch.device("cuda:0")

    _, _, ref_args, ref_num = runs[0]
    query_tracks, context_tracks = R.resolve_track_layout(ref_args)
    prepared = R.prepare_data(ref_num, ref_args, query_tracks + context_tracks)
    loader = prepared.val_loader if opts.split == "val" else prepared.test_loader
    if loader is None:
        raise SystemExit(f"no {opts.split} loader")

    outdir = Path(opts.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    num_q, num_c = len(query_tracks), len(context_tracks)

    for tag, ckpt, args, _ in runs:
        model = R.MultiQueryMaskedPretrainingModel(
            seq_len=prepared.seq_len, hidden_dim=args.hidden_dim,
            use_positional_encoding=args.use_positional_encoding,
            num_blocks=args.num_blocks, fusion_type=args.fusion_type,
            num_queries=num_q, num_context_tracks=num_c,
            context_mode=args.context_mode).to(device)
        epoch, _ = R.load_model_from_checkpoint(model, ckpt, device)
        model.eval()
        print(f"[{tag}] epoch={epoch} split={opts.split}", flush=True)

        sse = [[] for _ in range(num_q)]
        sst = [[] for _ in range(num_q)]
        npos = []
        with torch.no_grad():
            for bi, batch in enumerate(loader):
                queries = [t.to(device) for t in batch[:num_q]]
                context = [t.to(device) for t in batch[num_q:num_q + num_c]]
                seq = batch[num_q + num_c].to(device)
                base_ids = batch[num_q + num_c + 1]
                hide_mask, _ = R.sample_cpg_pair_masks(
                    base_ids, args.mask_fraction, opts.hole_bp,
                    seed=opts.eval_mask_seed + bi)
                hide_mask = hide_mask.to(device)
                cpg_fwd = R.find_forward_cpg_positions(base_ids).unsqueeze(-1).float().to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                    preds = model(queries, seq, context, position_mask=hide_mask)
                for ti in range(num_q):
                    pm = hide_mask * cpg_fwd
                    err2 = (preds[ti].float() - queries[ti].float()).pow(2) * pm
                    red = [d for d in range(1, err2.dim())]
                    sse[ti].append(err2.sum(dim=red).cpu().numpy())
                    tgt2 = queries[ti].float().pow(2) * pm
                    sst[ti].append(tgt2.sum(dim=red).cpu().numpy())
                    if ti == 0:
                        npos.append(pm.sum(dim=red).cpu().numpy())
                if bi % 50 == 0:
                    print(f"  batch {bi}", flush=True)
        del model
        torch.cuda.empty_cache()

        n_rows = int(sum(len(a) for a in npos))
        meta_df = R._loader_region_metadata(loader, n_rows)
        cluster = meta_df["original_idx"].to_numpy() if "original_idx" in meta_df else np.arange(len(npos))
        np.savez_compressed(
            outdir / f"{tag}_{opts.split}_hole{opts.hole_bp}.npz",
            sse=np.stack([np.concatenate(a) for a in sse]),
            sst=np.stack([np.concatenate(a) for a in sst]),
            npos=np.concatenate(npos).astype(np.int64),
            cluster=cluster.astype(np.int64),
        )
        print(f"[saved] {tag}", flush=True)


if __name__ == "__main__":
    main()
