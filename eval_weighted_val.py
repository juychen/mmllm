#!/usr/bin/env python
"""Deployment-matched validation: 15% hidden-CpG budget, per-CpG hole width drawn from the
empirical CpG spacing distribution of the mouse brain data; score every hidden forward C."""
import argparse
import numpy as np
import torch
import run_xai_modality_shapley as X
from data import find_forward_cpg_positions
from mask_blocks import generate_cpg_mixed_budget_mask

DEFAULT_WEIGHTS = "0:15.5,10:15.6,25:16.6,50:18.4,100:21.6,250:12.3"

def expand(weights):
    out = []
    for part in weights.split(","):
        w, p = part.split(":")
        out.extend([int(w)] * max(1, int(round(float(p) * 10))))
    return tuple(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--results-json", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--heads", default="5hmc,5mc")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--eval-mask-seed", type=int, default=2007)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="")
    opts = ap.parse_args()
    opts.seed = None
    opts.mask_fraction = None

    widths = expand(opts.weights)
    ctx = X.prepare(opts)
    merged, model = ctx["merged"], ctx["model"]
    indices = ctx["split_idx"][opts.split]
    if opts.max_windows:
        indices = X.sample_window_indices(indices, opts.max_windows, 7)
    mf = float(merged["mask_fraction"])
    print("[deploy] %s split=%s windows=%d hidden_frac=%.3f widths=%s seed=%d" % (
        opts.tag, opts.split, len(indices), mf, sorted(set(widths)), opts.eval_mask_seed), flush=True)

    _, loader = X.make_loader(merged, ctx["split_df"], indices, ctx["track_order"],
                              opts.batch_size, opts.num_workers)
    query = ctx["query_tracks"]
    n_q, n_tracks = len(query), len(ctx["track_order"])
    heads = [h.strip() for h in str(opts.heads).split(",") if h.strip()]
    acc = {h: {"sse": 0.0, "s": 0.0, "s2": 0.0, "n": 0} for h in heads}
    model.eval()
    g = 0
    with torch.no_grad():
        for batch in loader:
            tracks, sequence, base_ids = X.split_batch(batch, n_tracks)
            bsz = base_ids.shape[0]
            hides, scores = [], []
            for i in range(bsz):
                hide, loss = generate_cpg_mixed_budget_mask(
                    base_ids[i:i + 1], cpg_fraction=mf, widths=widths,
                    seed=opts.eval_mask_seed + 1000 + g + i)
                hides.append(hide)
                scores.append(loss)
            hide_mask = torch.cat(hides, 0)
            fwd = find_forward_cpg_positions(base_ids).bool()
            scored = torch.cat(scores, 0).bool().squeeze(-1) & fwd
            q_dev = [t.to(ctx["device"]) for t in tracks[:n_q]]
            c_dev = [t.to(ctx["device"]) for t in tracks[n_q:]]
            preds = model(q_dev, sequence.to(ctx["device"]), c_dev,
                          position_mask=hide_mask.to(ctx["device"]))
            for h in heads:
                hi = query.index(h)
                y = tracks[hi].squeeze(-1)[scored].double()
                p = preds[hi].squeeze(-1).float().cpu()[scored].double()
                st = acc[h]
                st["sse"] += float(((y - p) ** 2).sum())
                st["s"] += float(y.sum())
                st["s2"] += float((y ** 2).sum())
                st["n"] += int(y.numel())
            g += bsz
            if g % 320 == 0:
                print("  [%d/%d]" % (g, len(indices)), flush=True)

    for h in heads:
        st = acc[h]; n = st["n"]
        sst = st["s2"] - st["s"] ** 2 / n
        print("RESULT %s %s n=%d R2=%.4f" % (opts.tag, h, n, 1.0 - st["sse"] / sst))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())