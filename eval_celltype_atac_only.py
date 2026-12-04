#!/usr/bin/env python3
"""Per-cell-type ATAC-only inference with the pooled 6-group multi-query model.

For every input group (= one cell type / condition, e.g. MC_AMY) this script
feeds the model

    DNA sequence  +  that group's own ATAC track

while BOTH methylation query tracks (5mC, 5hmC) are declared *absent*, i.e. the
model must reconstruct each group's mCG / 5hmC track from sequence + chromatin
accessibility alone.  Predictions are scored on every forward-strand CpG C that
is covered by both methylation bedGraphs of that group.

Conditions implemented (all share the same windows / CpGs):

    atac               both queries absent, own ATAC present, RNA absent   <- requested task
    seq                both queries absent, no tracks at all               <- sequence prior
    atac_rna           both queries absent, own ATAC + own RNA present
    atac_wrongregion   both queries absent, ATAC of a different brain region (g+3)%6
    atac_wrongsex      both queries absent, ATAC of the other sex group (g^1)
    hmc_from_mc        5hmC head only: 5mC present, 5hmC absent, own ATAC  (trained regime)
    mc_from_hmc        5mC head only: 5hmC present, 5mC absent, own ATAC  (trained regime)

Track alignment, scaling, sequence slicing, CpG definition and empty-track
conventions deliberately mirror data.py (LazyM5cSequenceAtacRnaDataset) so the
numbers are comparable with the pooled training/eval numbers.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pyBigWig
import pyfaidx
import pysam
import torch
from scipy.stats import spearmanr

from models import MultiQueryMaskedPretrainingModel

# group order used by the pooled checkpoint (args["*"][i] belongs to group i)
GROUP_ORDER = ["MC_AMY", "MW_AMY", "MC_HIP", "MW_HIP", "MC_PFC", "MW_PFC"]
GROUP_TISSUE = ["AMY", "AMY", "HIP", "HIP", "PFC", "PFC"]

# condition -> (query_present, track_present, atac_source, read_rna)
#   query_present : [5mc, 5hmc]  0 = whole query track absent
#   track_present : [atac, rna]  0 = whole context track absent
#   atac_source   : "own" | "own_region_other_sex" | "other_region"
#   read_rna      : whether the group's RNA track is fed as context
CONDITIONS = {
    "atac":             dict(qp=(0, 0), tp=(1, 0), atac="own",  rna=False),
    "seq":              dict(qp=(0, 0), tp=(0, 0), atac="own",  rna=False),
    "atac_rna":         dict(qp=(0, 0), tp=(1, 1), atac="own",  rna=True),
    "atac_wrongregion": dict(qp=(0, 0), tp=(1, 0), atac="g3",   rna=False),
    "atac_wrongsex":    dict(qp=(0, 0), tp=(1, 0), atac="gx",   rna=False),
    "hmc_from_mc":      dict(qp=(1, 0), tp=(1, 0), atac="own",  rna=False),
    "mc_from_hmc":      dict(qp=(0, 1), tp=(1, 0), atac="own",  rna=False),
}
DEFAULT_CONDITIONS = list(CONDITIONS)

BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}


# --------------------------------------------------------------------------- IO
def _resolve_chrom(handle, chrom: str) -> str:
    """Return the chromosome spelling present in ``handle`` (chr8 <-> 8)."""
    try:
        if hasattr(handle, "chroms"):
            contigs = handle.chroms()
        elif hasattr(handle, "contigs"):
            contigs = handle.contigs
        else:
            contigs = None
    except Exception:
        contigs = None
    if contigs is None:
        return chrom
    keys = contigs.keys() if hasattr(contigs, "keys") else contigs
    keys = list(keys)
    for cand in (chrom, chrom[3:] if chrom.startswith("chr") else "chr" + chrom):
        if cand in keys:
            return cand
    return chrom


def read_bedgraph(tbx: pysam.TabixFile, chrom: str, start0: int, length: int):
    """1-bp bedGraph window -> (values, covered) both of shape (length,)."""
    arr = np.zeros(length, dtype=np.float32)
    cov = np.zeros(length, dtype=bool)
    rc = _resolve_chrom(tbx, chrom)
    for line in tbx.fetch(rc, start0, start0 + length):
        f = line.split("\t")
        if len(f) < 4:
            continue
        s, e, v = int(f[1]) - start0, int(f[2]) - start0, float(f[3])
        a, b = max(0, s), min(length, e)
        if b > a:
            arr[a:b] = v
            cov[a:b] = True
    return arr, cov


def read_bigwig(bw: pyBigWig.pyBigWig, chrom: str, start1: int, end1: int, length: int):
    """bigWig window read that mirrors data.read_track_region(..., end+1) for
    context tracks: 0-based call [start1, end1+2), first ``length`` bases."""
    rc = _resolve_chrom(bw, chrom)
    try:
        vals = bw.values(rc, start1, end1 + 2)
    except Exception:
        vals = None
    out = np.zeros(length, dtype=np.float32)
    if vals is None:
        return out
    vals = np.nan_to_num(np.asarray(vals, dtype=np.float32), nan=0.0)
    n = min(length, vals.size)
    out[:n] = vals[:n]
    return out


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / max(hi - lo, 1e-6)


def one_hot(seq: str) -> np.ndarray:
    base = np.full(len(seq), 4, dtype=np.int64)
    arr = np.array(list(seq))
    for b, i in BASE_MAP.items():
        base[arr == b] = i
    x = np.zeros((len(seq), 4), dtype=np.float32)
    for i in range(4):
        x[base == i, i] = 1.0
    return x, base


# ---------------------------------------------------------------------- metrics
def r2(pred: np.ndarray, target: np.ndarray) -> float:
    if pred.size < 2:
        return float("nan")
    ss_res = float(((target - pred) ** 2).sum())
    ss_tot = float(((target - target.mean()) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def pearson(pred: np.ndarray, target: np.ndarray) -> float:
    if pred.size < 2:
        return float("nan")
    x, y = pred - pred.mean(), target - target.mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / max(den, 1e-12))


def spearman(pred: np.ndarray, target: np.ndarray) -> float:
    if pred.size < 3:
        return float("nan")
    try:
        return float(spearmanr(pred, target).correlation)
    except Exception:
        return float("nan")


def score_block(pred: np.ndarray, target: np.ndarray) -> dict:
    out = {
        "n": int(pred.size),
        "r2": r2(pred, target),
        "pearson": pearson(pred, target),
        "spearman": spearman(pred, target),
        "mae": float(np.abs(pred - target).mean()) if pred.size else float("nan"),
        "rmse": float(np.sqrt(((pred - target) ** 2).mean())) if pred.size else float("nan"),
        "mean_target": float(target.mean()) if target.size else float("nan"),
        "mean_pred": float(pred.mean()) if pred.size else float("nan"),
        "sd_target": float(target.std()) if target.size else float("nan"),
        "sd_pred": float(pred.std()) if pred.size else float("nan"),
    }
    return out


def strata_report(pred: np.ndarray, target: np.ndarray, edges, label: str) -> dict:
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (target >= lo) & (target < hi) if hi < edges[-1] else (target >= lo) & (target <= hi)
        if int(sel.sum()) >= 50:
            out[f"{label}[{lo:g},{hi:g})"] = {
                "n": int(sel.sum()),
                "r2": r2(pred[sel], target[sel]),
                "pearson": pearson(pred[sel], target[sel]),
                "mean_target": float(target[sel].mean()),
                "mean_pred": float(pred[sel].mean()),
            }
    return out


# ------------------------------------------------------------------------ model
def load_model(checkpoint: str, device: torch.device):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    a = ckpt.get("args", {})
    q = list(a.get("query_tracks") or ["5mc", "5hmc"])
    if q != ["5mc", "5hmc"]:
        raise ValueError(f"expected query_tracks ['5mc','5hmc'], got {q}")
    c = list(a.get("context_tracks") or ["atac", "rna"])
    if c != ["atac", "rna"]:
        raise ValueError(f"expected context_tracks ['atac','rna'], got {c}")
    model = MultiQueryMaskedPretrainingModel(
        seq_len=int(a.get("target_length", 16384)),
        hidden_dim=int(a.get("hidden_dim", 64)),
        use_positional_encoding=bool(a.get("use_positional_encoding", False)),
        num_blocks=int(a.get("num_blocks", 2)),
        fusion_type=a.get("fusion_type", "cross_hyena"),
        num_queries=2,
        num_context_tracks=2,
        context_mode=a.get("context_mode", "all-others"),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, a, int(a.get("target_length", 16384))


def group_tracks(a: dict) -> list[dict]:
    keys = ["m5c_bedgraph", "hm5c_bedgraph", "atac_bw", "rna_coverage_bw"]
    cols = {k: list(a.get(k) or []) for k in keys}
    n = max(len(v) for v in cols.values())
    groups = []
    for i in range(n):
        groups.append({k: cols[k][i] if i < len(cols[k]) else None for k in keys})
    return groups


def load_regions(path: str, genome, seq_len: int) -> list[tuple[str, int, int]]:
    rows = []
    with open(path, "rt") as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track")):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 3:
                continue
            chrom, s, e = f[0], int(float(f[1])), int(float(f[2]))
            if chrom not in genome:
                continue
            rows.append((chrom, s, e))
    return rows


# ------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--regions-bed", required=True)
    ap.add_argument("--genome", default=None, help="defaults to ckpt args genome_fasta")
    ap.add_argument("--groups", default="all", help="all | 0,2,4")
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    ap.add_argument("--max-windows-per-group", type=int, default=1000)
    ap.add_argument("--min-cg", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda:6")
    ap.add_argument("--seed", type=int, default=2007)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-npz", default="")
    ap.add_argument("--tag", default="celltype_atac_only")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model, ck_args, seq_len = load_model(args.checkpoint, device)
    genome_path = args.genome or ck_args.get(
        "genome_fasta", "/data2st1/junyi/ref/GRCm38.p6.genome.fa")
    genome = pyfaidx.Fasta(genome_path, as_raw=True, sequence_always_upper=True)
    groups = group_tracks(ck_args)
    if args.groups == "all":
        gids = list(range(len(groups)))
    else:
        gids = [int(x) for x in args.groups.split(",")]

    regions = load_regions(args.regions_bed, genome, seq_len)
    order = rng.permutation(len(regions))
    if args.max_windows_per_group > 0:
        order = order[: args.max_windows_per_group * 1]  # shared window subset across groups
    conds = [c for c in args.conditions.split(",") if c in CONDITIONS]
    unknown = [c for c in args.conditions.split(",") if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown conditions: {unknown}")

    print(f"[{args.tag}] groups={gids} conditions={conds} windows={len(order)} "
          f"seq_len={seq_len} device={device}", flush=True)

    # one handle set per group: methylation tabix per evaluated group, ATAC
    # bigWig for *every* group so cross-cell-type controls are real reads.
    handles = {}
    atac_bw_all = {}

    def atac_handle(gid: int):
        if gid not in atac_bw_all:
            atac_bw_all[gid] = pyBigWig.open(groups[gid]["atac_bw"])
        return atac_bw_all[gid]

    for g in gids:
        tr = groups[g]
        handles[g] = dict(
            m5c=pysam.TabixFile(tr["m5c_bedgraph"]),
            hm5c=pysam.TabixFile(tr["hm5c_bedgraph"]),
            atac=atac_handle(g),
            rna=pyBigWig.open(tr["rna_coverage_bw"]) if tr.get("rna_coverage_bw") else None,
        )

    store = {g: {c: {k: [] for k in ("win", "pos", "spacing", "t5mc", "p5mc", "t5hmc", "p5hmc")}
                 for c in conds} for g in gids}
    win_meta = []
    t0 = time.time()

    for g in gids:
        H = handles[g]
        gx = g ^ 1
        g3 = (g + 3) % len(groups)

        kept = 0
        n_written = 0
        batch = []  # list of dicts with tensors for one window

        def flush(batch):
            if not batch:
                return 0
            B = len(batch)
            cond_list = [c for c in conds]
            C = len(cond_list)
            L = seq_len
            n = B * C
            seq = torch.from_numpy(
                np.stack([np.repeat(rec["seq"][None], C, axis=0) for rec in batch])
                .reshape(n, L, 4))
            q5 = np.empty((n, L, 1), dtype=np.float32)
            qh = np.empty((n, L, 1), dtype=np.float32)
            ca = np.empty((n, L, 1), dtype=np.float32)
            cr = np.empty((n, L, 1), dtype=np.float32)
            qp_a = np.empty((n, 1, 1), dtype=np.float32)
            qp_h = np.empty((n, 1, 1), dtype=np.float32)
            tp_a = np.empty((n, 1, 1), dtype=np.float32)
            tp_r = np.empty((n, 1, 1), dtype=np.float32)
            k = 0
            for rec in batch:
                for ci, cond in enumerate(cond_list):
                    cfg = CONDITIONS[cond]
                    q5[k, :, 0] = rec["t5mc"] if cfg["qp"][0] else 0.0
                    qh[k, :, 0] = rec["t5hmc"] if cfg["qp"][1] else 0.0
                    ca[k, :, 0] = rec["atac"][cfg["atac"]]
                    cr[k, :, 0] = rec["rna"] if cfg["rna"] and rec["rna"] is not None else 0.0
                    qp_a[k, 0, 0] = cfg["qp"][0]
                    qp_h[k, 0, 0] = cfg["qp"][1]
                    tp_a[k, 0, 0] = cfg["tp"][0]
                    tp_r[k, 0, 0] = cfg["tp"][1]
                    k += 1
            to = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
            with torch.no_grad():
                preds = model([to(q5), to(qh)], seq.to(device),
                              [to(ca), to(cr)],
                              position_mask=torch.zeros(n, L, 1, device=device),
                              query_present=[to(qp_a), to(qp_h)],
                              track_present=[to(tp_a), to(tp_r)])
            p5 = preds[0][:, :, 0].float().cpu().numpy().reshape(B, C, L)
            ph = preds[1][:, :, 0].float().cpu().numpy().reshape(B, C, L)
            for bi, rec in enumerate(batch):
                idx = rec["cpgi"]
                for ci, cond in enumerate(cond_list):
                    cfg = CONDITIONS[cond]
                    st = store[g][cond]
                    st["win"].append(np.full(idx.size, rec["win"], dtype=np.int32))
                    st["pos"].append(idx.astype(np.int32))
                    st["spacing"].append(rec["spacing"])
                    st["t5mc"].append(rec["t5mc"][idx])
                    st["t5hmc"].append(rec["t5hmc"][idx])
                    # heads whose own track was fed are not valid predictions
                    st["p5mc"].append(p5[bi, ci, idx] if not cfg["qp"][0] else np.full(idx.size, np.nan, np.float32))
                    st["p5hmc"].append(ph[bi, ci, idx] if not cfg["qp"][1] else np.full(idx.size, np.nan, np.float32))
            return len(batch)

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
            seq_x, base = one_hot(seq)
            if float((base == 4).mean()) > 0.2:
                continue

            t5mc, cov_m = read_bedgraph(H["m5c"], chrom, s - 1, seq_len)
            t5hmc, cov_h = read_bedgraph(H["hm5c"], chrom, s - 1, seq_len)
            cpg = (base == 1) & (np.roll(base, -1) == 2)
            cpg[-1] = False
            cov = cov_m & cov_h & cpg
            cpgi = np.flatnonzero(cov)
            if cpgi.size < args.min_cg:
                continue

            atac_own = minmax(read_bigwig(H["atac"], chrom, s, e, seq_len))
            atac_x = minmax(read_bigwig(atac_handle(gx), chrom, s, e, seq_len))
            atac_3 = minmax(read_bigwig(atac_handle(g3), chrom, s, e, seq_len))
            rna = None
            if any(CONDITIONS[c]["rna"] for c in conds) and H["rna"] is not None:
                rna = minmax(read_bigwig(H["rna"], chrom, s, e, seq_len))

            # CpG spacing inside the window (distance to nearest other covered CpG)
            if cpgi.size > 1:
                d = np.diff(cpgi)
                sp = np.empty(cpgi.size, dtype=np.int32)
                sp[0] = d[0]
                sp[-1] = d[-1]
                sp[1:-1] = np.minimum(d[:-1], d[1:])
            else:
                sp = np.full(cpgi.size, seq_len, dtype=np.int32)

            batch.append(dict(win=kept, seq=seq_x, base=base, cpgi=cpgi, spacing=sp,
                              t5mc=t5mc, t5hmc=t5hmc, cov=cov,
                              atac={"own": atac_own, "gx": atac_x, "g3": atac_3}, rna=rna))
            kept += 1
            if len(batch) >= args.batch_size:
                n_written += flush(batch)
                batch = []
            if kept % 200 == 0:
                print(f"[{args.tag}] g{g} windows={kept} {time.time() - t0:.0f}s", flush=True)
            if args.max_windows_per_group and kept >= args.max_windows_per_group:
                break
        n_written += flush(batch)
        print(f"[{args.tag}] g{g} done kept={kept}", flush=True)

    # ---------------------------------------------------------------- aggregate
    def as_arrays(st):
        return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in st.items()}

    results = {"meta": {
        "tag": args.tag, "checkpoint": args.checkpoint, "regions_bed": args.regions_bed,
        "seq_len": seq_len, "n_windows_requested": int(len(order)),
        "conditions": conds, "groups": gids, "seed": args.seed,
        "device": str(device), "elapsed_s": time.time() - t0,
    }, "groups": {}, "pooled": {}, "pair_delta": {}}

    pooled = {c: {k: [] for k in ("t5mc", "p5mc", "t5hmc", "p5hmc", "spacing")} for c in conds}
    arr_cache = {}
    for g in gids:
        name = f"{g}_{GROUP_ORDER[g] if g < len(GROUP_ORDER) else g}"
        arr_cache[g] = {}
        results["groups"][name] = {}
        for cond in conds:
            st = store[g][cond]
            if not st["win"]:
                continue
            arr = as_arrays(st)
            arr_cache[g][cond] = arr
            for k in pooled[cond]:
                if k in arr:
                    pooled[cond][k].append(arr[k])
            ok_m = np.isfinite(arr["p5mc"])
            ok_h = np.isfinite(arr["p5hmc"])
            rec = {
                "n_cpg": int(arr["t5mc"].size),
                "n_windows": int(np.unique(arr["win"]).size),
            }
            if ok_m.any():
                rec["mc"] = score_block(arr["p5mc"][ok_m], arr["t5mc"][ok_m])
                rec["mc"].update(strata_report(arr["p5mc"][ok_m], arr["t5mc"][ok_m],
                                               [-0.01, 0.01, 20, 40, 60, 80, 100], "m5c"))
            if ok_h.any():
                rec["hmc"] = score_block(arr["p5hmc"][ok_h], arr["t5hmc"][ok_h])
                rec["hmc"].update(strata_report(arr["p5hmc"][ok_h], arr["t5hmc"][ok_h],
                                                [-0.01, 0.01, 10, 20, 40, 100], "5hmc"))
            # per-window mean correlation (does ATAC get the regional level right?)
            wm = _window_summary(arr)
            if wm is not None:
                rec["window_mean_pearson_5mc"] = wm["m"]["pearson"] if wm.get("m") else None
                rec["window_mean_pearson_5hmc"] = wm["h"]["pearson"] if wm.get("h") else None
            results["groups"][name][cond] = rec

    for cond in conds:
        p = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in pooled[cond].items()}
        ok_m = np.isfinite(p["p5mc"])
        ok_h = np.isfinite(p["p5hmc"])
        rec = {"n_cpg": int(p["t5mc"].size)}
        if ok_m.any():
            rec["mc"] = score_block(p["p5mc"][ok_m], p["t5mc"][ok_m])
        if ok_h.any():
            rec["hmc"] = score_block(p["p5hmc"][ok_h], p["t5hmc"][ok_h])
        results["pooled"][cond] = rec

    # ------------------------------------------------------ paired cell-type delta
    for a in range(0, len(gids) - 1, 2):
        b = a + 1
        if a not in arr_cache or b not in arr_cache:
            continue
        pair = f"{GROUP_ORDER[a].split('_')[1] if a < len(GROUP_ORDER) else a}:{GROUP_ORDER[a]}vs{GROUP_ORDER[b]}"
        results["pair_delta"][pair] = {}
        for cond in conds:
            if cond not in arr_cache[a] or cond not in arr_cache[b]:
                continue
            A, B = arr_cache[a][cond], arr_cache[b][cond]
            for track, tkey, pkey in (("5mc", "t5mc", "p5mc"), ("5hmc", "t5hmc", "p5hmc")):
                keyA = A["win"].astype(np.int64) * 100000 + A["pos"]
                keyB = B["win"].astype(np.int64) * 100000 + B["pos"]
                common, ia, ib = np.intersect1d(keyA, keyB, return_indices=True)
                pa, pb = A[pkey][ia], B[pkey][ib]
                ta, tb = A[tkey][ia], B[tkey][ib]
                ok = np.isfinite(pa) & np.isfinite(pb)
                if int(ok.sum()) < 200:
                    continue
                dt = tb[ok] - ta[ok]
                dp = pb[ok] - pa[ok]
                results["pair_delta"][pair][f"{cond}:{track}"] = {
                    "n": int(ok.sum()),
                    "pearson_delta": pearson(dp, dt),
                    "spearman_delta": spearman(dp, dt),
                    "slope_delta": float(np.polyfit(dt, dp, 1)[0]) if dt.std() > 1e-9 else float("nan"),
                    "sign_agree": float((np.sign(dp) == np.sign(dt)).mean()),
                    "sd_delta_true": float(dt.std()),
                    "sd_delta_pred": float(dp.std()),
                }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as fh:
        json.dump(results, fh, indent=2)

    if args.out_npz:
        payload = {}
        for g in gids:
            for cond in conds:
                if g not in arr_cache or cond not in arr_cache[g]:
                    continue
                for k, v in arr_cache[g][cond].items():
                    payload[f"g{g}_{cond}_{k}"] = v
        np.savez_compressed(args.out_npz, **payload)

    # ---------------------------------------------------------------- print table
    hdr = f"{'group':<10}{'cond':<18}{'n':>8}{'R2_5mc':>9}{'r_5mc':>8}{'R2_5hmc':>10}{'r_5hmc':>8}"
    print(hdr)
    for g in gids:
        name = f"{g}_{GROUP_ORDER[g] if g < len(GROUP_ORDER) else g}"
        for cond in conds:
            rec = results["groups"].get(name, {}).get(cond)
            if not rec:
                continue
            mc = rec.get("mc", {})
            hm = rec.get("hmc", {})
            print(f"{name:<10}{cond:<18}{rec['n_cpg']:>8}"
                  f"{mc.get('r2', float('nan')):>9.4f}{mc.get('pearson', float('nan')):>8.4f}"
                  f"{hm.get('r2', float('nan')):>10.4f}{hm.get('pearson', float('nan')):>8.4f}")
    print("\npooled:")
    for cond in conds:
        rec = results["pooled"].get(cond, {})
        mc = rec.get("mc", {})
        hm = rec.get("hmc", {})
        print(f"{'ALL':<10}{cond:<18}{rec.get('n_cpg', 0):>8}"
              f"{mc.get('r2', float('nan')):>9.4f}{mc.get('pearson', float('nan')):>8.4f}"
              f"{hm.get('r2', float('nan')):>10.4f}{hm.get('pearson', float('nan')):>8.4f}")
    print(f"\nwrote {args.out_json}" + (f" and {args.out_npz}" if args.out_npz else ""))


def _window_summary(arr):
    if arr["win"].size == 0:
        return None
    out = {}
    for tag, tkey, pkey in (("m", "t5mc", "p5mc"), ("h", "t5hmc", "p5hmc")):
        p, t, w = arr[pkey], arr[tkey], arr["win"]
        ok = np.isfinite(p)
        if int(ok.sum()) < 200:
            continue
        wu, inv = np.unique(w[ok], return_inverse=True)
        tt = np.bincount(inv, weights=t[ok]) / np.bincount(inv)
        pp = np.bincount(inv, weights=p[ok]) / np.bincount(inv)
        out[tag] = {"pearson": pearson(pp, tt), "n_windows": int(wu.size)}
    return out or None


if __name__ == "__main__":
    main()
