#!/usr/bin/env python3
"""Per-track ATAC -> methylation prediction on the pooled6 test windows.

Generalises ``eval_celltype_atac_only.py``: instead of using the six pooled
ATAC tracks shipped with the checkpoint, this script takes an explicit list of
ATAC bigWigs (a manifest) and scores each of them against the methylation
bedGraph of a chosen *label* group.

Protocol is identical to the pooled evaluation:
  * query_present = [0, 0]  (both methylation tracks hidden -> de novo)
  * track_present = [1, 0]  (ATAC present, RNA absent)
  * same window subset: rng.permutation(len(regions))[:max_windows], seed 2007
  * targets and CpG positions read exactly like data.py (bedGraph 1-bp,
    0-based fetch of [start-1, start-1+seq_len)); scored on forward-C CpGs
    covered in both 5mC and 5hmC tracks.

Manifest format (TSV, no header or with header, '#' comments ok):
    name <TAB> atac_bigwig <TAB> label_group
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pyBigWig
import pyfaidx
import pysam
import torch

from eval_celltype_atac_only import (
    GROUP_ORDER,
    group_tracks,
    load_model,
    load_regions,
    minmax,
    one_hot,
    read_bedgraph,
    read_bigwig,
    score_block,
)


def read_manifest(path: str) -> list[dict]:
    rows = []
    with open(path, "rt") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            f = line.split("\t")
            if f[0].lower() in ("name", "group"):
                continue
            rows.append({"name": f[0], "atac": f[1], "label_group": int(f[2])})
    return rows


def preload_windows(regions, order, genome, m5c_tbx, hm5c_tbx, seq_len, min_cg,
                    max_windows):
    """Read sequence + targets once per label group; returns list of records."""
    recs = []
    for wi in order:
        chrom, s, e = regions[wi]
        length = min(seq_len, e - s + 1)
        try:
            seq = str(genome[chrom][s - 1: s - 1 + length])
        except Exception:
            continue
        if len(seq) < 64:
            continue
        if length < seq_len:
            seq = seq + "N" * (seq_len - length)
        _, base = one_hot(seq)
        if float((base == 4).mean()) > 0.2:
            continue
        t5mc, cov_m = read_bedgraph(m5c_tbx, chrom, s - 1, seq_len)
        t5hmc, cov_h = read_bedgraph(hm5c_tbx, chrom, s - 1, seq_len)
        cpg = (base == 1) & (np.roll(base, -1) == 2)
        cpg[-1] = False
        cov = cov_m & cov_h & cpg
        cpgi = np.flatnonzero(cov)
        if cpgi.size < min_cg:
            continue
        if cpgi.size > 1:
            d = np.diff(cpgi)
            sp = np.empty(cpgi.size, dtype=np.int32)
            sp[0] = d[0]
            sp[-1] = d[-1]
            sp[1:-1] = np.minimum(d[:-1], d[1:])
        else:
            sp = np.full(cpgi.size, seq_len, dtype=np.int32)
        recs.append(dict(win=wi, chrom=chrom, s=s, e=e, base=base.astype(np.int8),
                         cpgi=cpgi, spacing=sp, t5mc=t5mc, t5hmc=t5hmc))
        if max_windows and len(recs) >= max_windows:
            break
    return recs


@torch.no_grad()
def run_track(model, recs, atac_path, device, seq_len, batch_size, name, t0):
    bw = pyBigWig.open(atac_path) if atac_path else None
    n_cpg = int(sum(r["cpgi"].size for r in recs))
    out = {k: np.empty(n_cpg, dtype=np.float32) for k in ("p5mc", "p5hmc")}
    out["win"] = np.empty(n_cpg, dtype=np.int32)
    out["pos"] = np.empty(n_cpg, dtype=np.int32)
    out["spacing"] = np.empty(n_cpg, dtype=np.int32)
    out["t5mc"] = np.empty(n_cpg, dtype=np.float32)
    out["t5hmc"] = np.empty(n_cpg, dtype=np.float32)
    cursor = 0
    n_win = 0
    for b0 in range(0, len(recs), batch_size):
        batch = recs[b0: b0 + batch_size]
        B = len(batch)
        seq = np.stack([one_hot_rec(r["base"]) for r in batch])
        ca = np.zeros((B, seq_len, 1), dtype=np.float32)
        for i, r in enumerate(batch):
            if bw is None:
                continue
            v = read_bigwig(bw, r["chrom"], r["s"], r["e"], seq_len)
            ca[i, :, 0] = minmax(v)
        to = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
        q5 = torch.zeros(B, seq_len, 1, device=device)
        qh = torch.zeros(B, seq_len, 1, device=device)
        qp0 = torch.zeros(B, 1, 1, device=device)
        qp1 = torch.zeros(B, 1, 1, device=device)
        tp0 = torch.ones(B, 1, 1, device=device) if bw is not None else torch.zeros(B, 1, 1, device=device)
        tp1 = torch.zeros(B, 1, 1, device=device)
        preds = model([q5, qh], to(seq), [to(ca), torch.zeros(B, seq_len, 1, device=device)],
                      position_mask=torch.zeros(B, seq_len, 1, device=device),
                      query_present=[qp0, qp1], track_present=[tp0, tp1])
        p5 = preds[0][:, :, 0].float().cpu().numpy()
        ph = preds[1][:, :, 0].float().cpu().numpy()
        for i, r in enumerate(batch):
            idx = r["cpgi"]
            n = idx.size
            sl = slice(cursor, cursor + n)
            out["win"][sl] = r["win"]
            out["pos"][sl] = idx
            out["spacing"][sl] = r["spacing"]
            out["t5mc"][sl] = r["t5mc"][idx]
            out["t5hmc"][sl] = r["t5hmc"][idx]
            out["p5mc"][sl] = p5[i, idx]
            out["p5hmc"][sl] = ph[i, idx]
            cursor += n
        n_win = b0 + B
        if n_win % (batch_size * 40) < batch_size:
            print(f"[{name}] windows={n_win}/{len(recs)} {time.time() - t0:.0f}s", flush=True)
    if bw is not None:
        bw.close()
    print(f"[{name}] done windows={n_win} cpgs={n_cpg} {time.time() - t0:.0f}s", flush=True)
    return out


def one_hot_rec(base: np.ndarray) -> np.ndarray:
    x = np.zeros((base.size, 4), dtype=np.float32)
    for i in range(4):
        x[base == i, i] = 1.0
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--regions-bed", required=True)
    ap.add_argument("--genome", default=None)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--max-windows-per-group", type=int, default=2000)
    ap.add_argument("--min-cg", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--device", default="cuda:6")
    ap.add_argument("--seed", type=int, default=2007)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-npz", default="")
    ap.add_argument("--tag", default="atac_track_manifest")
    ap.add_argument("--skip-seq", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model, ck_args, seq_len = load_model(args.checkpoint, device)
    genome_path = args.genome or ck_args.get(
        "genome_fasta", "/data2st1/junyi/ref/GRCm38.p6.genome.fa")
    genome = pyfaidx.Fasta(genome_path, as_raw=True, sequence_always_upper=True)
    groups = group_tracks(ck_args)
    regions = load_regions(args.regions_bed, genome, seq_len)
    order = rng.permutation(len(regions))[: args.max_windows_per_group].tolist()

    rows = read_manifest(args.manifest)
    by_group = {}
    for r in rows:
        by_group.setdefault(r["label_group"], []).append(r)
    print(f"[{args.tag}] manifest rows={len(rows)} label groups={sorted(by_group)} "
          f"windows<= {len(order)} seq_len={seq_len} device={device}", flush=True)

    t0 = time.time()
    store, meta = {}, {}

    def add_metrics(key, d):
        meta[key] = {}
        for mark, pkey, tkey in (("5mc", "p5mc", "t5mc"), ("5hmc", "p5hmc", "t5hmc")):
            ok = np.isfinite(d[pkey])
            meta[key][mark] = score_block(d[pkey][ok], d[tkey][ok])
            meta[key][mark]["n_cpg"] = int(ok.sum())
            meta[key][mark]["n_window"] = int(np.unique(d["win"]).size)

    for g, grows in sorted(by_group.items()):
        tr = groups[g]
        name_g = f"{g}_{GROUP_ORDER[g]}" if g < len(GROUP_ORDER) else str(g)
        tbx_m = pysam.TabixFile(tr["m5c_bedgraph"])
        tbx_h = pysam.TabixFile(tr["hm5c_bedgraph"])
        recs = preload_windows(regions, order, genome, tbx_m, tbx_h, seq_len,
                               args.min_cg, args.max_windows_per_group)
        recs = recs[: args.max_windows_per_group]
        tbx_m.close(); tbx_h.close()
        print(f"[{args.tag}] label {name_g}: {len(recs)} windows", flush=True)

        # sequence-only baseline (independent of the ATAC track)
        if not args.skip_seq:
            key = f"{name_g}|seq"
            store[key] = run_track(model, recs, None, device, seq_len,
                                   args.batch_size, key, t0)
            add_metrics(key, store[key])

        for r in grows:
            key = f"{r['name']}|{name_g}|atac"
            store[key] = run_track(model, recs, r["atac"], device, seq_len,
                                   args.batch_size, key, t0)
            add_metrics(key, store[key])

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "tag": args.tag, "checkpoint": args.checkpoint,
            "regions_bed": args.regions_bed, "manifest": args.manifest,
            "seq_len": seq_len, "max_windows_per_group": args.max_windows_per_group,
            "seed": args.seed, "device": str(device),
            "elapsed_s": time.time() - t0,
        },
        "tracks": meta,
    }
    with open(args.out_json, "w") as fh:
        json.dump(payload, fh, indent=2)
    if args.out_npz:
        flat = {}
        for k, d in store.items():
            base = k.replace("|", "__")
            for f, arr in d.items():
                flat[f"{base}__{f}"] = arr
        np.savez_compressed(args.out_npz, **flat)
    print(f"\n[{args.tag}] wrote {args.out_json}"
          + (f" and {args.out_npz}" if args.out_npz else ""), flush=True)
    for key in sorted(meta):
        m = meta[key]
        a, b = m.get("5mc", {}), m.get("5hmc", {})
        print(f"  {key:38s} mCG R2={a.get('r2', float('nan')):.4f} r={a.get('pearson', float('nan')):.4f}"
              f"   5hmC R2={b.get('r2', float('nan')):.4f} r={b.get('pearson', float('nan')):.4f}")


if __name__ == "__main__":
    main()
