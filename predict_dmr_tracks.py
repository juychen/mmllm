#!/usr/bin/env python
"""Generate cell-type-conditioned 5mC / 5hmC tracks over DMR bins.

Given a trained multi-query pooled checkpoint (2 query tracks: 5mc, 5hmc;
2 context tracks: atac, rna; fusion cross_hyena) and ONE cell type's ATAC
track + DNA sequence (+ optionally RNA), generate BOTH query tracks de novo
(whole query tracks absent as input) and map every predicted CpG back to
genome coordinates.  Running two conditions (MC, MW) for the same cell type
yields the per-position prediction difference MC - MW, which is compared with
the same contrast in the real bedGraphs.

Reuses the project's own loading / forward path:
  * hyper-parameters are restored from ``checkpoint["args"]`` (written by
    run_multiquery_pretraining.py) -- no hand-copied architecture;
  * data come from ``LazyM5cSequenceAtacRnaDataset`` through
    ``MultiQueryDataset`` (identical preprocessing: per-window minmax ATAC /
    RNA scaling, raw percentage 5mC/5hmC, 16384 bp window centred on the bin);
  * ``WithCoverage`` from eval_wholetrack_val.py supplies the "this CpG has a
    real bedGraph record" mask.

Cell-type ATAC comes from the per-cell-type L1 tracks
(``/data2st1/junyi/output/atac1112/l1_tracks/{BRAIN}_{COND}_{CT}_track.bw``);
those have no matched cell-type RNA, so the RNA channel is fed as a constant
zero track by default (``--rna zero``; ``--rna bulk`` restores the bulk RNA
bigWig and ``--atac-mode bulk`` the bulk ATAC track).

Examples
--------
    CUDA_VISIBLE_DEVICES=6 python predict_dmr_tracks.py \
      --conds MC,MW --celltypes Astrocyte,GABA,Glut --brain AMY \
      --ckpt output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/\
2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt \
      --bed /data1st1/junyi/output/mmllm/dmr_16kb_bins/AMY.16kb_bins.bed \
      --limit 200 --device cuda:6 --batch-size 8 \
      --out deliverables/dmr_track_pilot_AMY_l1.tsv
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_multiquery_pretraining as R
from data import LazyM5cSequenceAtacRnaDataset, find_forward_cpg_positions
from eval_wholetrack_val import WithCoverage

DEFAULT_CKPT = ("output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/"
                "2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt")
DEFAULT_BED = "/data1st1/junyi/output/mmllm/dmr_16kb_bins/AMY.16kb_bins.bed"
DEFAULT_SITE_MAP = "/data1st1/junyi/output/mmllm/dmr_16kb_bins/AMY.16kb_site_map.tsv"

M5C_TMPL = "/data2st1/junyi/output/llm0401/processed_meth/{tag}_{brain}.CG.m.bedGraph.gz"
HM5C_TMPL = "/data2st1/junyi/output/llm0401/processed_meth/{tag}_{brain}.CG.h.bedGraph.gz"
ATAC_TMPL = "/data1st1/junyi/methdata/atac/{brain}_{tag}_track.bw"
RNA_TMPL = "/data2st1/junyi/output/sn0615/BULK_{brain}/{brain}_{tag}.bw"

# Per-cell-type (L1) ATAC tracks; the default since the bulk AMY_*_track.bw
# cannot express a cell-type identity.
L1_ATAC_TMPL = "/data2st1/junyi/output/atac1112/l1_tracks/{brain}_{tag}_{ct}_track.bw"
L1_ATAC_DIR = "/data2st1/junyi/output/atac1112/l1_tracks"

# Fallback recipe, used only when a checkpoint carries no "args" blob.
FALLBACK_ARGS = dict(
    hidden_dim=64, num_blocks=2, fusion_type="cross_hyena",
    use_positional_encoding=False, context_mode="all-others",
    query_tracks=["5mc", "5hmc"], target_length=16384,
    atac_scaling="minmax", rna_scaling="minmax", clip_at_zero=False,
    mask_mode="cpg_forward", mask_fraction=0.15, mask_neighborhood_bp=50,
    amp=True, seed=7, train_ratio=0.8,
)


# ---------------------------------------------------------------------------
# Run hyper-parameters
# ---------------------------------------------------------------------------

def load_run_args(ckpt: str, meta_json: str | None) -> Namespace:
    """Restore the training Namespace from the checkpoint, else a sibling
    results JSON, else the documented fallback recipe."""
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    raw = blob.get("args")
    source = "checkpoint['args']"
    if raw is None and meta_json:
        raw = json.loads(Path(meta_json).read_text(encoding="utf-8"))["args"]
        source = "meta json"
    if raw is None:
        sibling = sorted(Path(ckpt).parent.glob("*results*.json"))
        if sibling:
            raw = json.loads(sibling[0].read_text(encoding="utf-8")).get("args")
            source = str(sibling[0])
    if raw is None:
        print("[args] WARNING checkpoint has no 'args'; using FALLBACK_ARGS", flush=True)
        args = Namespace(**FALLBACK_ARGS)
        args.genome_fasta = "/data2st1/junyi/ref/GRCm38.p6.genome.fa"
        return args
    args = Namespace(**raw) if isinstance(raw, dict) else raw
    for k, v in FALLBACK_ARGS.items():
        if not hasattr(args, k):
            setattr(args, k, v)
    print(f"[args] restored from {source}", flush=True)
    return args


# ---------------------------------------------------------------------------
# Target regions
# ---------------------------------------------------------------------------

def _expand_windows(raw: pd.DataFrame, target_length: int, genome_fasta: str) -> pd.DataFrame:
    """Reproduce data._read_dmr_file: BED is 0-based half-open, the model works in
    1-based inclusive coordinates and pads short windows to ``target_length``
    around the bin centre."""
    import pyfaidx

    df = raw.copy()
    df["start"] = df["start"].astype(int) + 1          # 0-based -> 1-based
    df["end"] = df["end"].astype(int)
    df["length"] = df["end"] - df["start"] + 1
    df["center"] = (df["start"] + df["end"]) // 2
    df["start_expanded"] = df["center"] - target_length // 2
    df["end_expanded"] = df["center"] + target_length // 2 - 1
    keep = df["length"] >= target_length
    df.loc[keep, "start_expanded"] = df.loc[keep, "start"]
    df.loc[keep, "end_expanded"] = df.loc[keep, "end"]

    # Drop windows that fall off the chromosome (would yield a short sequence).
    fasta = pyfaidx.Fasta(genome_fasta, as_raw=True)
    sizes = {str(k): len(fasta[k]) for k in fasta.keys()}
    fasta.close()
    chrom = df["chr"].map(lambda c: c if c in sizes else "chr" + str(c).removeprefix("chr"))
    ok = pd.Series(
        [s >= 1 and e <= sizes.get(c, 0) for s, e, c in zip(df["start_expanded"], df["end_expanded"], chrom)],
        index=df.index,
    )
    if not ok.all():
        print(f"[bins] dropping {int((~ok).sum())} windows off the chromosome end", flush=True)
    df = df.loc[ok].copy()
    df["chr"] = chrom[ok].values
    return df.reset_index(drop=True)


def read_bins(bed: str, limit: int, target_length: int, genome_fasta: str,
              stride: int = 1, extra_bed: str | None = None) -> pd.DataFrame:
    """Target windows: the DMR bins (optionally strided) plus an optional extra
    BED of control regions (named ``NEG_<i>``) that share the same forward pass."""
    raw = pd.read_csv(bed, sep="\t", header=None,
                      names=["chr", "start", "end", "bin_name", "score", "strand"])
    if stride and stride > 1:
        raw = raw.iloc[::stride].reset_index(drop=True)
    df = _expand_windows(raw, target_length, genome_fasta)
    if limit:
        df = df.iloc[:limit].copy()
    if extra_bed and Path(extra_bed).exists():
        ex = pd.read_csv(extra_bed, sep="\t", header=None).iloc[:, :3]
        ex.columns = ["chr", "start", "end"]
        ex["bin_name"] = [f"NEG_{i}" for i in range(len(ex))]
        ex["score"] = 0.0
        ex["strand"] = "."
        ex = _expand_windows(ex[["chr", "start", "end", "bin_name", "score", "strand"]],
                             target_length, genome_fasta)
        df = pd.concat([df, ex], ignore_index=True)
    return df.reset_index(drop=True)


def site_annotation(site_map: str | None, df: pd.DataFrame) -> pd.DataFrame:
    if not site_map or not Path(site_map).exists():
        return df
    sm = pd.read_csv(site_map, sep="\t")
    if "bin_name" not in sm.columns:
        return df
    agg = sm.groupby("bin_name").agg(
        n_sites=("dmr", "size"),
        mods=("mod", lambda s: ",".join(sorted(set(s.astype(str))))),
        genes=("gene", lambda s: ",".join(sorted({str(g) for g in s if str(g) not in ("", "nan")}))),
    ).reset_index()
    return df.merge(agg, on="bin_name", how="left")


# ---------------------------------------------------------------------------
# Per (cell type, condition) dataset / loader
# ---------------------------------------------------------------------------

def track_paths(cond: str, brain: str, celltype: str, atac_mode: str,
                rna_mode: str) -> dict[str, str | None]:
    if atac_mode == "l1":
        atac = L1_ATAC_TMPL.format(brain=brain, tag=cond, ct=celltype)
    elif atac_mode == "bulk":
        atac = ATAC_TMPL.format(tag=cond, brain=brain)
    else:
        raise SystemExit(f"unknown --atac-mode {atac_mode!r}")
    return {
        "5mc": M5C_TMPL.format(tag=cond, brain=brain),
        "5hmc": HM5C_TMPL.format(tag=cond, brain=brain),
        "atac": atac,
        # rna_mode=zero feeds an all-zero RNA track (the L1 cell-type tracks
        # have no matched cell-type RNA); minmax scaling maps it to zeros.
        "rna": (RNA_TMPL.format(tag=cond, brain=brain) if rna_mode == "bulk" else None),
    }


def build_loader(df: pd.DataFrame, cond: str, brain: str, celltype: str,
                 args: Namespace, batch_size: int, num_workers: int,
                 atac_mode: str = "l1", rna_mode: str = "zero"):
    paths = track_paths(cond, brain, celltype, atac_mode, rna_mode)
    for name, path in paths.items():
        if path is None:
            continue
        if not Path(path).exists():
            raise SystemExit(f"[error] missing {name} track for {cond}/{celltype}: {path}")

    base = LazyM5cSequenceAtacRnaDataset(
        indices=list(range(len(df))),
        df_dmr=df,
        genome_fasta=args.genome_fasta,
        m5c_bedgraph=paths["5mc"],
        hm5c_bedgraph=paths["5hmc"],
        atac_bw_path=paths["atac"],
        target_length=args.target_length,
        mask_mode=args.mask_mode,
        atac_scaling=args.atac_scaling,
        rna_bw_path=paths["rna"],
        rna_scaling=args.rna_scaling,
        augment_rc=False,
        clip_at_zero=args.clip_at_zero,
    )
    dataset = R.MultiQueryDataset(base, list(args.query_tracks) + ["atac", "rna"])
    wrapped = WithCoverage(dataset)
    return torch.utils.data.DataLoader(
        wrapped, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        prefetch_factor=(2 if num_workers > 0 else None),
    )


# ---------------------------------------------------------------------------
# Forward pass for one (cell type, condition)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def predict_condition(model, loader, df: pd.DataFrame, device, cond: str,
                      q_tracks, c_tracks, absence: str,
                      celltype: str = "") -> pd.DataFrame:
    out = {k: [] for k in ("bin_name", "chr", "pos", "mod", "pred", "obs", "covered", "offset")}
    gidx = 0
    model.eval()
    for batch in loader:
        n = batch[0].shape[0]
        tracks = [t.to(device, non_blocking=True) for t in batch[:4]]
        sequence = batch[4].to(device, non_blocking=True)
        base_ids = batch[5]
        coverage = [batch[6].cpu().numpy(), batch[7].cpu().numpy()]

        cpg = find_forward_cpg_positions(base_ids).bool().cpu().numpy()
        yes = torch.ones(n, 1, 1, device=device)
        no = torch.zeros_like(yes)
        if absence == "both":
            # both query tracks absent: each head generated from seq + ATAC + RNA only
            forwards = [([no for _ in q_tracks], list(range(len(q_tracks))))]
        elif absence == "self":
            # each head generated with the OTHER query track still visible
            forwards = [
                ([no if j == i else yes for j in range(len(q_tracks))], [i])
                for i in range(len(q_tracks))
            ]
        else:
            raise SystemExit(f"unknown --absence {absence!r}")

        obs_np = [tracks[i].squeeze(-1).float().cpu().numpy() for i in range(len(q_tracks))]
        preds_np: list = [None] * len(q_tracks)
        for q_present, take in forwards:
            preds = model(tracks[:len(q_tracks)], sequence, tracks[len(q_tracks):],
                          position_mask=None, query_present=q_present,
                          track_present=[yes for _ in c_tracks], sequence_present=yes)
            for i in take:
                preds_np[i] = preds[i].squeeze(-1).float().cpu().numpy()
        L = sequence.shape[1]

        for b in range(n):
            row = df.iloc[gidx + b]
            start = int(row["start_expanded"])
            pos = np.arange(start, start + L, dtype=np.int64)
            inbin = (pos >= int(row["bin_lo"])) & (pos <= int(row["bin_hi"]))
            sel = np.nonzero(cpg[b] & inbin)[0]
            if sel.size == 0:
                continue
            for mi, mod in enumerate(q_tracks):
                obs = obs_np[mi][b][sel].astype(np.float64)
                cov = coverage[mi][b][sel].astype(bool)
                obs[~cov] = np.nan
                out["bin_name"].append(np.full(sel.size, row["bin_name"], dtype=object))
                out["chr"].append(np.full(sel.size, row["chr"], dtype=object))
                out["pos"].append(pos[sel])
                out["mod"].append(np.full(sel.size, mod, dtype=object))
                out["pred"].append(preds_np[mi][b][sel].astype(np.float64))
                out["obs"].append(obs)
                out["covered"].append(cov)
                out["offset"].append(pos[sel] - int(row["bin_lo"]))
        gidx += n

    parts = []
    for key, chunks in out.items():
        arr = np.concatenate(chunks) if chunks else np.array([])
        parts.append(pd.Series(arr, name=key))
    frame = pd.concat(parts, axis=1)
    frame["cond"] = cond
    frame["celltype"] = celltype
    frame["covered"] = frame["covered"].astype(bool)
    return frame


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"n": int(x.size), "pearson": None, "spearman": None}
    from scipy import stats
    pr = stats.pearsonr(x, y)
    sr = stats.spearmanr(x, y)
    return {"n": int(x.size), "pearson": float(pr[0]), "spearman": float(sr[0]),
            "pearson_p": float(pr[1]), "spearman_p": float(sr[1])}


def _dist(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std()),
            "min": float(v.min()), "max": float(v.max()),
            "p05": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4])}


def summarize(rows: pd.DataFrame, bins: pd.DataFrame,
              compare: tuple[str, str] = ("MC", "MW")) -> dict:
    """Scale / collapse checks, per-bin (cell type) MC - MW contrast, and the
    correlation of that predicted contrast with the observed one."""
    hi, lo = compare
    summary: dict = {"n_rows": int(len(rows))}
    if "celltype" not in rows.columns:
        rows["celltype"] = ""

    # ---- 1. generated value scale / collapse check -----------------------
    scale: dict = {}
    for (mod, cond, ct), s in rows.groupby(["mod", "cond", "celltype"], observed=True):
        sv = s[s["covered"]]
        d = _dist(s["pred"])
        d["obs"] = _dist(sv["obs"])
        d["pred_vs_obs"] = _corr(sv["pred"], sv["obs"])
        d["n_covered"] = int(s["covered"].sum())
        d["frac_covered"] = float(s["covered"].mean())
        d["n_unique_pred"] = int(np.unique(np.round(s["pred"], 4)).size)
        d["frac_zero_pred"] = float((np.abs(s["pred"]) < 1e-6).mean())
        scale.setdefault(mod, {}).setdefault(cond, {})[ct] = d
    summary["scale"] = scale

    # per-window shape agreement (median over bins is what the report quotes)
    cov = rows[rows["covered"]]
    pr = cov.groupby(["mod", "cond", "celltype", "bin_name"], observed=True).apply(
        lambda s: np.corrcoef(s["pred"], s["obs"])[0, 1]
        if len(s) > 3 and s["pred"].std() > 0 and s["obs"].std() > 0 else np.nan,
        include_groups=False).rename("r").reset_index()
    summary["profile_r"] = {}
    for (mod, cond, ct), g in pr.groupby(["mod", "cond", "celltype"], observed=True):
        summary["profile_r"].setdefault(mod, {}).setdefault(cond, {})[ct] = _dist(g["r"].dropna())

    # ---- 2./3. predicted vs observed MC - MW per cell type ---------------
    key = ["celltype", "bin_name", "pos", "mod"]
    hi_rows = rows[rows["cond"] == hi].set_index(key)
    lo_rows = rows[rows["cond"] == lo].set_index(key)
    both = hi_rows.join(lo_rows, lsuffix="_hi", rsuffix="_lo", how="inner")
    both["delta_pred"] = both["pred_hi"] - both["pred_lo"]
    both["delta_obs"] = both["obs_hi"] - both["obs_lo"]
    both["obs_both"] = both["covered_hi"] & both["covered_lo"]
    both = both.reset_index()

    summary["per_bin"] = {}
    summary["delta"] = {}
    for (mod, ct), sub in both.groupby(["mod", "celltype"], observed=True):
        ok = sub[sub["obs_both"]]
        bm = ok.groupby("bin_name", observed=True).agg(
            dp=("delta_pred", "mean"), do=("delta_obs", "mean"),
            n=("delta_pred", "size"))
        r = _corr(bm["dp"], bm["do"])
        entry = {
            "n_bins": int(len(bm)),
            "n_positions": int(len(sub)),
            "n_positions_obs_both": int(len(ok)),
            "delta_pred": _dist(bm["dp"]),
            "delta_obs": _dist(bm["do"]),
            "delta_pred_pos": _dist(sub["delta_pred"]),
            "delta_obs_pos": _dist(ok["delta_obs"]),
            "frac_bins_abs_pred_gt1": float((bm["dp"].abs() > 1).mean()),
            "frac_bins_abs_obs_gt2": float((bm["do"].abs() > 2).mean()),
            "pos_level": _corr(ok["delta_pred"], ok["delta_obs"]),
            "bin_level": r,
        }
        for thr in (1.0, 2.0):
            sel = bm[bm["do"].abs() > thr]
            k = int((np.sign(sel["dp"]) == np.sign(sel["do"])).sum())
            entry[f"sign_agree_abs_do_gt{int(thr)}"] = {
                "n": int(len(sel)), "k": k,
                "frac": float(k / len(sel)) if len(sel) else None}
        summary["delta"].setdefault(mod, {})[ct] = entry
        summary["per_bin"].setdefault(mod, {})[ct] = {
            "n_bins": int(len(bm)),
            "delta_pred": _dist(bm["dp"]),
            "delta_obs": _dist(bm["do"]),
            "frac_bins_abs_gt_1": float((bm["dp"].abs() > 1).mean()),
            "frac_bins_positive": float((bm["dp"] > 0).mean()),
        }

    # ---- aggregate across cell types -------------------------------------
    summary["delta_overall"] = {}
    for mod, by_ct in summary["delta"].items():
        rs = [e["bin_level"].get("pearson") for e in by_ct.values()]
        rhos = [e["bin_level"].get("spearman") for e in by_ct.values()]
        pos_r = [e["pos_level"].get("pearson") for e in by_ct.values()]
        summary["delta_overall"][mod] = {
            "n_celltypes": len(by_ct),
            "bin_level_pearson_per_ct": {ct: e["bin_level"].get("pearson")
                                         for ct, e in by_ct.items()},
            "bin_level_pearson_mean": float(np.nanmean(rs)) if rs else None,
            "bin_level_spearman_mean": float(np.nanmean(rhos)) if rhos else None,
            "pos_level_pearson_mean": float(np.nanmean(pos_r)) if pos_r else None,
        }
        # pooled correlation over all (cell type, bin) pairs
        pooled = both[(both["mod"] == mod) & both["obs_both"]]
        pb = pooled.groupby(["celltype", "bin_name"], observed=True).agg(
            dp=("delta_pred", "mean"), do=("delta_obs", "mean"))
        summary["delta_overall"][mod]["pooled_bin_level"] = _corr(pb["dp"], pb["do"])

    # do different cell types predict the same condition response?
    summary["celltype_consistency"] = {}
    for mod, by_ct in summary["per_bin"].items():
        wide = pd.DataFrame({
            ct: both[(both["mod"] == mod) & (both["celltype"] == ct) & both["obs_both"]]
            .groupby("bin_name", observed=True)["delta_pred"].mean()
            for ct in by_ct})
        cts = list(wide.columns)
        pairs = {}
        for i in range(len(cts)):
            for j in range(i + 1, len(cts)):
                pairs[f"{cts[i]}|{cts[j]}"] = _corr(wide[cts[i]], wide[cts[j]])
        summary["celltype_consistency"][mod] = pairs

    # annotate each emitted row with the MC - MW deltas at that position
    dmap = both.set_index(key)[["delta_pred", "delta_obs"]]
    ridx = rows.set_index(key).index
    rows["delta_pred"] = ridx.map(dmap["delta_pred"]).to_numpy()
    rows["delta_obs"] = ridx.map(dmap["delta_obs"]).to_numpy()

    summary["bins"] = {"n_bins": int(len(bins)),
                       "with_site_annotation": bool("n_sites" in bins.columns)}
    if "n_sites" in bins.columns:
        summary["bins"]["n_bins_with_site"] = int((bins["n_sites"].fillna(0) > 0).sum())
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_celltypes(spec: str, brain: str, conds: list[str]) -> list[str]:
    """`all` = every cell type with both conditions present in the L1 dir."""
    if spec.strip().lower() == "all":
        # file name is {brain}_{cond}_{celltype}_track.bw -> stem splits into 4 parts
        found = []
        for p in sorted(Path(L1_ATAC_DIR).glob(f"{brain}_*_*_track.bw")):
            parts = p.stem.split("_")
            if len(parts) != 4 or parts[0] != brain or parts[3] != "track":
                continue
            cts = parts[2]
            if all((p.parent / f"{brain}_{c}_{cts}_track.bw").exists() for c in conds):
                found.append(cts)
        return sorted(set(found))
    return [c.strip() for c in spec.split(",") if c.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conds", default="MC,MW",
                    help="condition tag(s), comma separated (default MC,MW)")
    ap.add_argument("--celltype", default=None,
                    help="deprecated alias of --conds (kept for old command lines)")
    ap.add_argument("--celltypes", default="Astrocyte,GABA,Glut",
                    help="cell type(s) for the L1 ATAC track, comma separated or 'all'")
    ap.add_argument("--atac-mode", choices=["l1", "bulk"], default="l1",
                    help="l1 = per-cell-type L1 tracks (default), bulk = AMY_MC_track.bw")
    ap.add_argument("--rna", choices=["zero", "bulk"], default="zero",
                    help="zero (default) feeds an all-zero RNA track, bulk the bulk RNA bw")
    ap.add_argument("--brain", default="AMY")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--bed", default=DEFAULT_BED)
    ap.add_argument("--site-map", default=DEFAULT_SITE_MAP)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--bin-stride", type=int, default=1,
                    help="take every k-th DMR bin (genome-wide subsample)")
    ap.add_argument("--extra-bed", default="",
                    help="extra 3-column BED of control windows (named NEG_<i>)")
    ap.add_argument("--out", default="deliverables/dmr_track_pilot_AMY_l1.tsv")
    ap.add_argument("--summary-out", default="")
    ap.add_argument("--device", default="cuda:6")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--absence", choices=["both", "self"], default="both",
                    help="both = BOTH query tracks absent (de-novo generation); "
                         "self = each generated with the other query visible")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (default fp32)")
    ap.add_argument("--meta-json", default="")
    ap.add_argument("--seed", type=int, default=7)
    opts = ap.parse_args()

    torch.manual_seed(opts.seed)
    np.random.seed(opts.seed)
    torch.set_grad_enabled(False)

    device = torch.device(opts.device)
    if device.type == "cuda" and device.index is not None:
        n_dev = torch.cuda.device_count()
        if device.index >= n_dev:
            print(f"[warn] {opts.device} not visible ({n_dev} device(s)); falling back to cuda:0 "
                  f"(set CUDA_VISIBLE_DEVICES to pin the physical GPU)", flush=True)
            device = torch.device("cuda:0")

    cond_spec = opts.conds if not opts.celltype else opts.celltype
    conds = [c.strip() for c in cond_spec.split(",") if c.strip()]
    celltypes = parse_celltypes(opts.celltypes, opts.brain, conds)
    if not celltypes:
        raise SystemExit(f"[error] no cell type with all of {conds} under {L1_ATAC_DIR}")
    print(f"[run] brain={opts.brain} celltypes={celltypes} conditions={conds} "
          f"atac={opts.atac_mode} rna={opts.rna} device={device} absence={opts.absence}",
          flush=True)

    args = load_run_args(opts.ckpt, opts.meta_json or None)
    q_tracks, c_tracks = R.resolve_track_layout(args)
    print(f"[layout] queries={q_tracks} context={c_tracks} seq_len={args.target_length} "
          f"hidden={args.hidden_dim} blocks={args.num_blocks} fusion={args.fusion_type} "
          f"posenc={args.use_positional_encoding} ctxmode={args.context_mode}", flush=True)

    bins = read_bins(opts.bed, opts.limit, int(args.target_length), args.genome_fasta,
                     stride=opts.bin_stride, extra_bed=opts.extra_bed or None)
    bins["bin_lo"] = bins["start"]                     # 1-based inclusive bin bounds
    bins["bin_hi"] = bins["end"]
    bins = site_annotation(opts.site_map, bins)
    print(f"[bins] {len(bins)} windows from {opts.bed} (limit={opts.limit} stride={opts.bin_stride}"
          f"{', +' + str(int(bins['bin_name'].astype(str).str.startswith('NEG_').sum())) + ' control windows' if opts.extra_bed else ''})",
          flush=True)
    bins_tsv = Path(opts.out).with_name(Path(opts.out).stem + "_bins.tsv")
    bins_tsv.parent.mkdir(parents=True, exist_ok=True)
    bins[["bin_name", "chr", "start", "end", "center", "start_expanded", "end_expanded"]].to_csv(
        bins_tsv, sep="\t", index=False)
    print(f"[bins] map -> {bins_tsv}", flush=True)

    model = R.MultiQueryMaskedPretrainingModel(
        seq_len=int(args.target_length), hidden_dim=int(args.hidden_dim),
        use_positional_encoding=bool(args.use_positional_encoding),
        num_blocks=int(args.num_blocks), fusion_type=args.fusion_type,
        num_queries=len(q_tracks), num_context_tracks=len(c_tracks),
        context_mode=args.context_mode,
    ).to(device)
    epoch, _ = R.load_model_from_checkpoint(model, opts.ckpt, device)
    model.eval()
    print(f"[model] loaded epoch={epoch} params="
          f"{sum(p.numel() for p in model.parameters()):,}", flush=True)

    frames = []
    for celltype in celltypes:
        for cond in conds:
            loader = build_loader(bins, cond, opts.brain, celltype, args,
                                  opts.batch_size, opts.num_workers,
                                  opts.atac_mode, opts.rna)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=opts.amp):
                frame = predict_condition(model, loader, bins, device, cond,
                                          q_tracks, c_tracks, opts.absence, celltype)
            print(f"[{celltype}/{cond}] {len(frame)} CpG-position rows "
                  f"(pred mean={frame['pred'].mean():.2f})", flush=True)
            frames.append(frame)
            torch.cuda.empty_cache()
    rows = pd.concat(frames, ignore_index=True)
    summary = summarize(rows, bins, tuple(conds[:2]) if len(conds) >= 2 else ("MC", "MW"))

    # ---- write per-position table ---------------------------------------
    cols = ["celltype", "bin_name", "chr", "pos", "mod", "cond", "pred", "obs",
            "delta_pred", "delta_obs", "covered", "offset"]
    rows = rows[[c for c in cols if c in rows.columns]]
    out = Path(opts.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        rows.to_parquet(out, index=False)
    elif out.suffix == ".gz":
        rows.to_csv(out, sep="\t", index=False, compression="gzip", float_format="%.6g")
    else:
        rows.to_csv(out, sep="\t", index=False, float_format="%.6g")
    print(f"[out] {out}", flush=True)

    summary["run"] = {
        "checkpoint": opts.ckpt, "epoch": int(epoch), "brain": opts.brain,
        "conditions": conds, "celltypes": celltypes, "absence": opts.absence,
        "atac_mode": opts.atac_mode, "rna_mode": opts.rna, "bed": opts.bed,
        "limit": opts.limit, "n_bins": int(len(bins)),
        "target_length": int(args.target_length), "device": str(device),
        "amp": bool(opts.amp),
    }
    spath = Path(opts.summary_out) if opts.summary_out else out.with_name(out.stem + "_summary.json")
    spath.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[summary] {spath}", flush=True)

    # ---- console report --------------------------------------------------
    print("\n=== predicted value scale ===")
    for mod, by_cond in summary["scale"].items():
        for cond, by_ct in by_cond.items():
            for ct, e in by_ct.items():
                print(f"  {mod:5s} {cond:2s} {ct:10s} n={e['n']:6d} mean={e['mean']:7.2f} "
                      f"sd={e['std']:6.2f} min={e['min']:7.2f} max={e['max']:7.2f} "
                      f"| obs_r={e['pred_vs_obs']['pearson']} uniq={e['n_unique_pred']}")
    print(f"\n=== per-bin {conds[0]} - {conds[-1]} ===")
    for mod, by_ct in summary["delta"].items():
        for ct, e in by_ct.items():
            dp, do = e["delta_pred"], e["delta_obs"]
            print(f"  {mod:5s} {ct:10s} dp mean={dp['mean']:6.2f} sd={dp['std']:5.2f} "
                  f"p05/95={dp['p05']:6.2f}/{dp['p95']:6.2f} | do mean={do['mean']:6.2f} "
                  f"sd={do['std']:5.2f} | bin r={e['bin_level'].get('pearson')} "
                  f"pos r={e['pos_level'].get('pearson')}")
    print("\n=== cell-type consistency of delta_pred ===")
    for mod, pairs in summary["celltype_consistency"].items():
        for pair, c in pairs.items():
            print(f"  {mod:5s} {pair:22s} r={c.get('pearson')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
