"""Per-DMR modality Shapley for the multi-query 5mC/5hmC model.

For every DMR, score the CpGs inside centre +/- window (option 1: mask them all),
attribute the prediction to four players (sequence, 5mC, ATAC, RNA; no self
channel).  4 players -> 16 coalitions, two heads run separately.

Output: dmr_shapley_<head>.csv, one row per DMR with phi / sd / n_cpg per player.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

import run_xai_modality_shapley as X
import data as D

CHR_KEYS = ("chr", "chrom", "chromosome", "seqname")
START_KEYS = ("start", "window_start", "win_start")
END_KEYS = ("end", "window_end", "win_end")


def pick(df, keys):
    for k in keys:
        if k in df.columns:
            return k
    low = {c.lower(): c for c in df.columns}
    for k in keys:
        if k in low:
            return low[k]
    raise SystemExit(f"cannot find any of {keys}; columns={list(df.columns)}")


def read_dmrs(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line[0] in "#t":
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 3:
                continue
            s, e = int(f[1]), int(f[2])
            chrom = f[0][3:] if f[0].startswith("chr") else f[0]
            rows.append((chrom, (s + e) // 2, f[3] if len(f) > 3 else f"{f[0]}:{s}-{e}"))
    return pd.DataFrame(rows, columns=["chr", "center", "dmr"]).drop_duplicates("dmr")


def pick_control(pos, keep, w0, seq_len, window_bp, control_bp, cpg_row, min_cpg):
    """Return (lo, hi) offsets of a DMR-free control segment, or None."""
    blocked = np.zeros(seq_len, dtype=bool)
    for c in keep:
        blocked |= np.abs(pos - c) <= window_bp
    for start in range(0, seq_len - control_bp + 1, 100):
        lo, hi = start, start + control_bp
        if blocked[lo:hi].any():
            continue
        if int(cpg_row[lo:hi].sum()) >= min_cpg:
            return lo, hi
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--results-json", default=None)
    p.add_argument("--dmr-bed", required=True)
    p.add_argument("--head", default="5hmc")
    p.add_argument("--players", default="seq,other,atac,rna")
    p.add_argument("--absence", default="permute")
    p.add_argument("--window-bp", type=int, default=250)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--input-group", type=int, default=None,
                   help="only use rows whose input_group == this index")
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--control-per-window", action="store_true",
                   help="also score a non-DMR control segment inside the same window")
    p.add_argument("--control-bp", type=int, default=500)
    p.add_argument("--control-min-cpg", type=int, default=2)
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    dmrs = read_dmrs(a.dmr_bed)
    by_chr = {c: np.sort(g["center"].values) for c, g in dmrs.groupby("chr")}
    name_by = {(r.chr, int(r.center)): r.dmr for r in dmrs.itertuples()}

    opts = argparse.Namespace(checkpoint=a.checkpoint, results_json=a.results_json,
                              seed=a.seed, mask_fraction=None, device=a.device,
                              test_regions_bed=None)
    ctx = X.prepare(opts)
    merged, model, device = ctx["merged"], ctx["model"], ctx["device"]
    split_df, split_idx = ctx["split_df"], ctx["split_idx"]
    query_tracks, context_tracks = ctx["query_tracks"], ctx["context_tracks"]
    track_order = ctx["track_order"]
    n_tracks, n_queries, n_context = len(track_order), len(query_tracks), len(context_tracks)
    head_idx = query_tracks.index(a.head)
    seq_len = int(merged["target_length"])

    ccol, scol = pick(split_df, CHR_KEYS), pick(split_df, START_KEYS)
    print(f"[dmr-xai] split cols chr={ccol} start={scol}; DMRs={len(dmrs)}", flush=True)

    rows = []
    for split in [s.strip() for s in a.splits.split(",") if s.strip()]:
        for idx in split_idx.get(split, []):
            r = split_df.iloc[int(idx)]
            chrom = str(r[ccol])
            chrom = chrom[3:] if chrom.startswith("chr") else chrom
            if chrom not in by_chr:
                continue
            w0 = int(r[scol])
            cent = by_chr[chrom]
            if np.searchsorted(cent, w0 + seq_len + a.window_bp) > np.searchsorted(cent, w0 - a.window_bp):
                rows.append((chrom, w0, int(idx)))
    win = pd.DataFrame(rows, columns=["chr", "start", "idx"])
    if a.input_group is not None:
        win = win[[int(split_df.iloc[i]["input_group"]) == a.input_group for i in win["idx"]]]
        print(f"[dmr-xai] input_group={a.input_group} -> {len(win)} windows", flush=True)
    win = win.drop_duplicates(["chr", "start"]).reset_index(drop=True)
    print(f"[dmr-xai] {len(win)} windows contain DMR centres", flush=True)
    if len(win) > a.limit:
        win = win.iloc[: a.limit].reset_index(drop=True)

    players = [X.Player("seq", None, "seq", "seq")]
    others = [t for t in query_tracks if t != a.head]
    for tok in [t.strip() for t in a.players.split(",") if t.strip()]:
        if tok == "seq":
            continue
        name = others[0] if tok == "other" else tok
        if name == a.head:
            raise SystemExit(f"player {tok!r} is the head itself; use 'other' for the "
                             f"cross-modality query ({others[0]})")
        players.append(X.Player(name, X.TRACK_INDEX[name], "track", name))
    print(f"[dmr-xai] players={players} coalitions={1 << len(players)}", flush=True)

    _, loader = X.make_loader(merged, split_df, win["idx"].values, track_order,
                              a.batch_size, a.num_workers)
    rng_seq = np.random.default_rng(int(merged["seed"]) + 11)
    rng_perm = np.random.default_rng(int(merged["seed"]) + 13)
    offs = np.arange(seq_len)

    out_rows, pos_rows, ctrl_rows, done = [], [], [], 0
    for batch in loader:
        tracks, sequence, base_ids = X.split_batch(batch, n_tracks)
        tracks = [t.to(device) for t in tracks]
        sequence, base_ids = sequence.to(device), base_ids.to(device)
        bsz = base_ids.shape[0]
        cpg_np = D.find_forward_cpg_positions(base_ids).detach().cpu().numpy()

        masks, meta = [], []
        for b in range(bsz):
            chrom = win["chr"].iloc[done + b]
            w0 = win["start"].iloc[done + b]
            cent = by_chr[chrom]
            lo = np.searchsorted(cent, w0 - a.window_bp)
            hi = np.searchsorted(cent, w0 + seq_len + a.window_bp)
            keep = cent[lo:hi]
            pos = w0 + offs
            m = np.zeros(seq_len, dtype=np.float32)
            for c in keep:
                m[np.abs(pos - c) <= a.window_bp] = 1.0
            ctrl = None
            if a.control_per_window:
                ctrl = pick_control(pos, keep, w0, seq_len, a.window_bp,
                                    a.control_bp, cpg_np[b], a.control_min_cpg)
                if ctrl is not None:
                    m[ctrl[0]:ctrl[1]] = 1.0
            masks.append(m)
            meta.append((chrom, w0, keep, ctrl))

        pm = torch.from_numpy(np.stack(masks)).unsqueeze(-1).to(device)
        absent = X.prepare_absences(players, tracks, sequence, base_ids, a.absence,
                                    None, None, rng_seq, rng_perm, "at", device)
        values = X.run_coalitions(model, players, absent, tracks, sequence, pm,
                                  head_idx, n_queries, n_context, a.absence, None)
        phi = X.shapley_values(values, len(players))
        inter = X.pairwise_shapley_interaction(values, len(players))
        scored = X.scored_positions(base_ids, pm, "cpg_forward")  # (B, L)
        scored_np = scored.detach().cpu().numpy().astype(bool)
        if scored_np.ndim == 3:
            scored_np = scored_np.reshape(bsz, seq_len)

        for b in range(bsz):
            chrom, w0, keep, ctrl = meta[b]
            m = scored_np[b]
            if not m.any():
                continue
            gp = w0 + np.flatnonzero(m)
            for c in keep:
                sel = np.abs(gp - c) <= a.window_bp
                if sel.sum() == 0:
                    continue
                row = {"dmr": name_by.get((chrom, int(c)), f"{chrom}:{int(c)}"),
                       "chr": chrom, "center": int(c), "n_cpg": int(sel.sum())}
                vals = {}
                for pi, pl in enumerate(players):
                    v = phi[pi][b].detach().cpu().numpy().reshape(-1)[m][sel]
                    vals[pl.name] = v
                    row[f"phi_{pl.name}"] = float(v.mean())
                    row[f"sd_{pl.name}"] = float(v.std(ddof=1)) if v.size > 1 else float("nan")
                for (pa, pb), iv in inter.items():
                    w = iv[b].detach().cpu().numpy().reshape(-1)[m][sel]
                    key = f"inter_{players[pa].name}_{players[pb].name}"
                    row[key] = float(w.mean())
                    row[f"sd_{key}"] = float(w.std(ddof=1)) if w.size > 1 else float("nan")
                out_rows.append(row)
                for j, gpos in enumerate(np.flatnonzero(m)[sel]):
                    prow = {"dmr": row["dmr"], "chr": chrom, "center": int(c), "pos": int(gp[j])}
                    for pname, v in vals.items():
                        prow[f"phi_{pname}"] = float(v[j])
                    pos_rows.append(prow)
            if ctrl is not None:
                lo, hi = ctrl
                csel = (np.flatnonzero(m) >= lo) & (np.flatnonzero(m) < hi)
                if csel.sum() >= a.control_min_cpg:
                    crow = {"dmr": f"CTRL|{chrom}:{w0 + lo}-{w0 + hi}", "chr": chrom,
                            "center": int(w0 + lo), "n_cpg": int(csel.sum())}
                    for pi, pl in enumerate(players):
                        v = phi[pi][b].detach().cpu().numpy().reshape(-1)[m][csel]
                        crow[f"phi_{pl.name}"] = float(v.mean())
                        crow[f"sd_{pl.name}"] = float(v.std(ddof=1)) if v.size > 1 else float("nan")
                    for (pa, pb), iv in inter.items():
                        w = iv[b].detach().cpu().numpy().reshape(-1)[m][csel]
                        key = f"inter_{players[pa].name}_{players[pb].name}"
                        crow[key] = float(w.mean())
                        crow[f"sd_{key}"] = float(w.std(ddof=1)) if w.size > 1 else float("nan")
                    ctrl_rows.append(crow)
        done += bsz
        print(f"[dmr-xai] windows {done}/{len(win)} rows {len(out_rows)}", flush=True)

    df = pd.DataFrame(out_rows).drop_duplicates("dmr")
    path = os.path.join(a.out_dir, f"dmr_shapley_{a.head}.csv")
    df.to_csv(path, index=False)
    ppath = os.path.join(a.out_dir, f"dmr_shapley_positions_{a.head}.csv")
    pd.DataFrame(pos_rows).to_csv(ppath, index=False)
    print(f"[dmr-xai] wrote {len(df)} DMR rows -> {path} | {len(pos_rows)} positions -> {ppath}", flush=True)
    if a.control_per_window:
        cpath = os.path.join(a.out_dir, f"dmr_shapley_control_{a.head}.csv")
        pd.DataFrame(ctrl_rows).to_csv(cpath, index=False)
        print(f"[dmr-xai] wrote {len(ctrl_rows)} control segments -> {cpath}", flush=True)
    print(df.head(10).to_string())


if __name__ == "__main__":
    main()
