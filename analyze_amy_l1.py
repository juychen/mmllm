#!/usr/bin/env python3
"""Analyse per-cell-type AMY ATAC track predictions produced by eval_atac_track_manifest.py.

Expected manifest rows: ``<name>\\t<atac_bw>\\t<label_group>`` with names such as
``AMY_MC_Glut__on_MC`` (cell-type track scored against its own sex label) or
``AMY_MC_Glut__on_MW`` (cross-sex control); ``BULK_AMY_MC`` is the pooled track.

npz layout: either one array per field (``<key>__p5mc`` ...) or one pickled dict
per key (older runs). Both are handled.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L1 = ["Glut", "GABA", "Astrocyte", "Microglia", "Oligo", "OPC", "Vascular", "Epen", "Immune"]
GROUP_NAME = {0: "0_MC_AMY", 1: "1_MW_AMY"}
COND_NAME = {0: "MC", 1: "MW"}
FIELDS = ("win", "pos", "t5mc", "p5mc", "t5hmc", "p5hmc")


def r2(p, t):
    if p.size < 2:
        return float("nan")
    return float(1.0 - ((t - p) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-12))


def pearson(p, t):
    if p.size < 2:
        return float("nan")
    x, y = p - p.mean(), t - t.mean()
    return float((x * y).sum() / max(np.sqrt((x * x).sum() * (y * y).sum()), 1e-12))


def window_mean(win, p, t):
    order = np.argsort(win, kind="stable")
    w = win[order]
    _, start = np.unique(w, return_index=True)
    cnt = np.diff(np.append(start, w.size))
    return np.add.reduceat(p[order], start) / cnt, np.add.reduceat(t[order], start) / cnt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--l1", default=",".join(L1), help="restrict to this subset (smoke tests)")
    args = ap.parse_args()
    l1 = [x for x in args.l1.split(",") if x]
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    meta = json.loads(Path(args.json).read_text())
    z = np.load(args.npz, allow_pickle=True)
    pickle_mode = not any(f.endswith("__win") for f in z.files)
    if pickle_mode:
        print("[info] pickled-dict npz (started before the writer fix); loading lazily")

    man = []
    for line in Path(args.manifest).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t")
        man.append(dict(name=f[0], path=f[1], g=int(f[2])))

    _cache: dict[str, dict] = {}

    def blk(key: str) -> dict:
        if key not in _cache:
            zk = key.replace("|", "__")
            if f"{zk}__win" in z.files:
                _cache[key] = {f: z[f"{zk}__{f}"] for f in FIELDS}
            else:
                v = z[zk]
                d = v.item() if v.shape == () else v[0]
                _cache[key] = {f: d[f] for f in FIELDS}
        return _cache[key]

    def pv(track: str, g: int, mark: str):
        return blk(f"{track}|{GROUP_NAME[g]}|atac")[f"p{mark}"]

    def truth(g: int, mark: str):
        return blk(f"{GROUP_NAME[g]}|seq")[f"t{mark}"]

    def blk_of(track: str, g: int):
        return blk(f"{track}|{GROUP_NAME[g]}|atac")

    # ---------------------------------------------------------------- table
    flat = []
    for g in sorted({m["g"] for m in man}):
        d = blk(f"{GROUP_NAME[g]}|seq")
        s = score_dict(d, f"SEQ_only_{COND_NAME[g]}")
        s.update(name=f"SEQ only ({COND_NAME[g]})", label=COND_NAME[g], kind="seq", g=g)
        flat.append(s)
    for m in man:
        d = blk_of(m["name"], m["g"])
        s = score_dict(d, m["name"])
        s.update(name=m["name"], label=COND_NAME[m["g"]],
                 kind="bulk" if "BULK" in m["name"] else "l1", g=m["g"])
        flat.append(s)

    hdr = (f"{'track':38s} {'lbl':3s} {'R2_5mC':>7s} {'r_5mC':>6s} {'R2_5hmC':>7s} {'r_5hmC':>6s} "
           f"{'R2w_5mC':>7s} {'R2w_5hmC':>8s} {'sd5mC':>6s} {'sd5hmC':>6s}")
    lines = [hdr]
    for s in sorted(flat, key=lambda x: -(x["r2_5mc"] or 0)):
        lines.append(f"{s['name'][:38]:38s} {s['label']:3s} {s['r2_5mc']:7.4f} {s['r_5mc']:6.3f} "
                     f"{s['r2_5hmc']:7.4f} {s['r_5hmc']:6.3f} {s['r2win_5mc']:7.4f} {s['r2win_5hmc']:8.4f} "
                     f"{s['sd_ratio_5mc']:6.3f} {s['sd_ratio_5hmc']:6.3f}")
    table = "\n".join(lines)
    (out / "amy_l1_table.txt").write_text(table + "\n")
    print(table)

    # ------------------------------------------------- per-group cell-type sets
    matched = {}
    for m in man:
        lbl = COND_NAME[m["g"]]
        if m["name"].startswith(f"AMY_{lbl}_") and m["name"].endswith(f"__on_{lbl}") and "BULK" not in m["name"]:
            ct = m["name"][len(f"AMY_{lbl}_"):-len(f"__on_{lbl}")]
            if ct in l1:
                matched.setdefault(m["g"], []).append(ct)
    for g in matched:
        matched[g] = [c for c in l1 if c in matched[g]]
    groups = sorted(matched)

    # ------------------------------------------------------- cross-track stats
    xstats = {}
    for g in groups:
        lbl = COND_NAME[g]
        cts = matched[g]
        bulk_track = f"BULK_AMY_{lbl}"
        has_bulk = any(m["name"] == bulk_track for m in man)
        for mark in ("5mc", "5hmc"):
            seqv = blk(f"{GROUP_NAME[g]}|seq")[f"p{mark}"]
            tr = truth(g, mark)
            bulk = blk_of(bulk_track, g)[f"p{mark}"] if has_bulk else None
            sub = {}
            for c in cts:
                p = pv(f"AMY_{lbl}_{c}__on_{lbl}", g, mark)
                sub[c] = dict(
                    r_with_bulk_pred=(pearson(p, bulk) if bulk is not None else None),
                    mean_abs_vs_bulk_pred=(float(np.abs(p - bulk).mean()) if bulk is not None else None),
                    mean_abs_vs_seq=float(np.abs(p - seqv).mean()),
                    r_with_seq=pearson(p, seqv),
                    mean_pred=float(p.mean()), mean_truth=float(tr.mean()),
                    delta_mean=float((p - seqv).mean()),
                    delta_sd=float((p - seqv).std()),
                )
            xstats[f"{lbl}_{mark}"] = sub

    # ----------------------------------------------------------- similarity
    sim = {}
    for g in groups:
        lbl = COND_NAME[g]
        cts = matched[g]
        for mark in ("5mc", "5hmc"):
            seqv = blk(f"{GROUP_NAME[g]}|seq")[f"p{mark}"]
            P = {c: pv(f"AMY_{lbl}_{c}__on_{lbl}", g, mark) for c in cts}
            mat = np.zeros((len(cts), len(cts)))
            dmat = np.zeros((len(cts), len(cts)))
            for i, a in enumerate(cts):
                for j, b in enumerate(cts):
                    mat[i, j] = pearson(P[a], P[b])
                    dmat[i, j] = pearson(P[a] - seqv, P[b] - seqv)
            off = ~np.eye(len(cts), dtype=bool)
            sim[f"{lbl}_{mark}"] = dict(
                celltypes=cts, pred=mat.tolist(), delta=dmat.tolist(),
                mean_offdiag_pred=float(mat[off].mean()) if off.any() else float("nan"),
                mean_offdiag_delta=float(dmat[off].mean()) if off.any() else float("nan"),
                delta_vs_seq_mean=float(np.mean([float(np.abs(P[c] - seqv).mean()) for c in cts])),
            )

    # ------------------------------------------------------------- mixture
    cells = {}
    civ = "/data2st1/junyi/output/atac1112/tracks_snapatac/manifest.tsv"
    if Path(civ).exists():
        for row in csv.DictReader(Path(civ).read_text().splitlines(), delimiter="\t"):
            if row["level"] != "sample_l1" or not row["group"].startswith("AMY"):
                continue
            cond = "MC" if "_MC_" in row["group"] else "MW"
            cells[(cond, row["group"].split("_", 2)[2])] = int(row["cells"])

    mix = {}
    for g in groups:
        lbl = COND_NAME[g]
        cts = matched[g]
        w = np.array([cells.get((lbl, c), 1) for c in cts], dtype=float)
        w = w / w.sum() if w.sum() > 0 else np.full(len(cts), 1 / len(cts))
        for mark, tkey in (("5mc", "t5mc"), ("5hmc", "t5hmc")):
            P = np.stack([pv(f"AMY_{lbl}_{c}__on_{lbl}", g, mark) for c in cts])
            Pm, Pw = P.mean(0), (P * w[:, None]).sum(0)
            tr = truth(g, mark)
            seqv = blk(f"{GROUP_NAME[g]}|seq")[f"p{mark}"]
            bulk_track = f"BULK_AMY_{lbl}"
            has_bulk = any(m["name"] == bulk_track for m in man)
            bulk = blk_of(bulk_track, g)[f"p{mark}"] if has_bulk else None
            per = [r2(P[i], tr) for i in range(len(cts))]
            win = blk_of(f"AMY_{lbl}_{cts[0]}__on_{lbl}", g)["win"]
            wm_mix, wm_true = window_mean(win, Pm, tr)
            mix[f"{lbl}_{mark}"] = dict(
                n_celltype=len(cts), weights={c: round(float(x), 4) for c, x in zip(cts, w)},
                r2_mean_mix=r2(Pm, tr), r2_cellweighted_mix=r2(Pw, tr),
                r2win_mean_mix=r2(wm_mix, wm_true),
                r2_seq=r2(seqv, tr), r2_bulk=(r2(bulk, tr) if bulk is not None else None),
                r_mix_truth=pearson(Pm, tr),
                r_mix_bulk=(pearson(Pm, bulk) if bulk is not None else None),
                r_cellweighted_mix_bulk=(pearson(Pw, bulk) if bulk is not None else None),
                mean_abs_mix_minus_bulk=(float(np.abs(Pm - bulk).mean()) if bulk is not None else None),
                mean_abs_cellweighted_minus_bulk=(float(np.abs(Pw - bulk).mean()) if bulk is not None else None),
                mean_abs_mix_minus_seq=float(np.abs(Pm - seqv).mean()),
                r2_best_single=float(np.max(per)), best_single=cts[int(np.argmax(per))],
                r2_worst_single=float(np.min(per)), worst_single=cts[int(np.argmin(per))],
                r2_mean_of_singles=float(np.mean(per)),
            )

    summary = dict(tag=meta["meta"]["tag"], elapsed_s=meta["meta"]["elapsed_s"],
                   n_window=int(flat[0]["n_win"]), n_cpg=int(flat[0]["n_cpg"]),
                   pickle_npz=pickle_mode, rows=flat, cross=xstats, sim=sim, mix=mix)
    (out / "amy_l1_analysis.json").write_text(json.dumps(summary, indent=2))

    # ------------------------------------------------------------- figures
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), sharex="col")
    for r, g in enumerate(groups):
        lbl = COND_NAME[g]
        cts = matched[g]
        bulk_track = f"BULK_AMY_{lbl}"
        order = [(f"AMY_{lbl}_{c}__on_{lbl}", c) for c in cts]
        order += [(bulk_track, f"{bulk_track} (pooled)"), (None, f"sequence only ({lbl})")]
        vals = {}
        for key, disp in order:
            if key is None:
                vals[disp] = score_dict(blk(f"{GROUP_NAME[g]}|seq"), disp)
            else:
                vals[disp] = score_dict(blk_of(key, g), disp)
        for c, mark in enumerate(("r2_5mc", "r2_5hmc")):
            a = axes[r, c]
            labels = list(vals.keys())
            yy = np.arange(len(labels))
            colors = ["#1f77b4"] * len(cts) + ["#d62728", "#7f7f7f"]
            a.barh(yy, [vals[k][mark] for k in labels], color=colors)
            for y, k in zip(yy, labels):
                a.text(vals[k][mark] + 0.004, y, f"{vals[k][mark]:.3f}", va="center", fontsize=8)
            a.set_yticks(yy)
            a.set_yticklabels(labels, fontsize=8.5)
            a.invert_yaxis()
            a.set_xlim(0, 0.75)
            a.set_xlabel(("mCG" if mark == "r2_5mc" else "5hmC") + " R² (CpG level)")
            a.grid(axis="x", alpha=0.3)
            a.set_title(f"{lbl} label · {('mCG' if mark == 'r2_5mc' else '5hmC')}", fontsize=10)
    fig.suptitle("pool6 · sequence + per-cell-type AMY ATAC → methylation\n"
                 "test split, 1991 windows (same window subset as the pooled evaluation)",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(out / "fig1_amy_l1_r2.png", dpi=170); plt.close(fig)

    ncol = max(len(matched[g]) for g in groups)
    fig, axes = plt.subplots(len(groups), 2, figsize=(6.2 * 2, 3.2 * len(groups) + 1.4), squeeze=False)
    for r, g in enumerate(groups):
        lbl = COND_NAME[g]
        cts = matched[g]
        for c, mark in enumerate(("5mc", "5hmc")):
            a = axes[r, c]
            m = np.array(sim[f"{lbl}_{mark}"]["pred"])
            im = a.imshow(m, vmin=min(0.9, float(np.nanmin(m))), vmax=1.0, cmap="viridis")
            a.set_xticks(range(len(cts))); a.set_xticklabels(cts, rotation=90, fontsize=7)
            a.set_yticks(range(len(cts))); a.set_yticklabels(cts, fontsize=7)
            a.set_title(f"{lbl} {mark}: pred-pred r (offdiag {sim[f'{lbl}_{mark}']['mean_offdiag_pred']:.4f})",
                        fontsize=9)
            plt.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout(); fig.savefig(out / "fig2_amy_l1_sim.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(len(groups), 2, figsize=(6.2 * 2, 3.2 * len(groups) + 1.4), squeeze=False)
    for r, g in enumerate(groups):
        lbl = COND_NAME[g]
        cts = matched[g]
        for c, mark in enumerate(("5mc", "5hmc")):
            a = axes[r, c]
            m = np.array(sim[f"{lbl}_{mark}"]["delta"])
            im = a.imshow(m, vmin=-0.1, vmax=1.0, cmap="RdBu_r")
            a.set_xticks(range(len(cts))); a.set_xticklabels(cts, rotation=90, fontsize=7)
            a.set_yticks(range(len(cts))); a.set_yticklabels(cts, fontsize=7)
            a.set_title(f"{lbl} {mark}: Δ(track−seq) correlation (offdiag "
                        f"{sim[f'{lbl}_{mark}']['mean_offdiag_delta']:.3f})", fontsize=9)
            plt.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout(); fig.savefig(out / "fig3_amy_l1_delta.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(len(groups), 2, figsize=(10, 4.2 * len(groups)), squeeze=False)
    for r, g in enumerate(groups):
        lbl = COND_NAME[g]
        cts = matched[g]
        for c, mark in enumerate(("5mc", "5hmc")):
            a = axes[r, c]
            P = np.stack([pv(f"AMY_{lbl}_{x}__on_{lbl}", g, mark) for x in cts]).mean(0)
            bulk_track = f"BULK_AMY_{lbl}"
            has_bulk = any(m["name"] == bulk_track for m in man)
            if has_bulk:
                bulk = blk_of(bulk_track, g)[f"p{mark}"]
                a.hexbin(bulk, P, gridsize=70, bins="log", cmap="magma", mincnt=1)
                lo, hi = float(min(bulk.min(), P.min())), float(max(bulk.max(), P.max()))
                a.plot([lo, hi], [lo, hi], "c--", lw=1)
                a.set_xlabel(f"pooled-bulk-ATAC prediction ({mark})")
                mm = mix[f"{lbl}_{mark}"]
                a.set_title(f"{lbl} {mark}: r={mm['r_mix_bulk']:.3f} | R²(cell-type mean)="
                            f"{mm['r2_mean_mix']:.3f} vs R²(bulk)={mm['r2_bulk']:.3f}", fontsize=9)
            else:
                a.hist(P, bins=80); a.set_title(f"{lbl} {mark}: cell-type mean prediction")
            a.set_ylabel("mean of cell-type predictions")
    fig.tight_layout(); fig.savefig(out / "fig4_amy_l1_mixture.png", dpi=160); plt.close(fig)

    # --------------------------------------------------------------- report
    rep = ["# pool6: 用 AMY 分细胞类型 ATAC 轨预测甲基化（test set）", ""]
    rep.append(f"- checkpoint: `{meta['meta']['checkpoint']}`")
    rep.append(f"- windows: {flat[0]['n_win']} · CpG: {flat[0]['n_cpg']:,} · "
               f"elapsed: {meta['meta']['elapsed_s']:.0f}s · protocol: seq + ATAC only "
               f"(query_present=[0,0], track_present=[1,0], no position mask)")
    rep += ["", "## 逐轨 CpG 级分数", "", "```", table, "```", "", "## 混合检验", ""]
    for k, v in mix.items():
        rep.append(f"- {k}: mean-of-cell-types vs truth R²={v['r2_mean_mix']:.4f} "
                   f"(window-mean {v['r2win_mean_mix']:.4f}), "
                   f"cell-weighted {v['r2_cellweighted_mix']:.4f}, seq-only {v['r2_seq']:.4f}"
                   + (f", bulk-track {v['r2_bulk']:.4f}" if v["r2_bulk"] is not None else "")
                   + (f"; r(mean-mix, bulk-pred)={v['r_mix_bulk']:.4f}, "
                      f"mean|Δ|={v['mean_abs_mix_minus_bulk']:.2f} pp"
                      if v["r_mix_bulk"] is not None else "")
                   + f"; best single={v['best_single']} ({v['r2_best_single']:.4f}), "
                     f"worst={v['worst_single']} ({v['r2_worst_single']:.4f})")
    rep += ["", "## 预测间相似度", ""]
    for k, v in sim.items():
        rep.append(f"- {k}: offdiag pred r={v['mean_offdiag_pred']:.4f}, "
                   f"offdiag Δ(track−seq) r={v['mean_offdiag_delta']:.4f}, "
                   f"mean|track−seq|={v['delta_vs_seq_mean']:.2f} pp")
    (out / "amy_l1_report.md").write_text("\n".join(rep) + "\n")

    print("\n== mixture ==")
    print(json.dumps(mix, indent=2, ensure_ascii=False))
    print("\n== sim ==")
    print({k: (round(v["mean_offdiag_pred"], 4), round(v["mean_offdiag_delta"], 4),
               round(v["delta_vs_seq_mean"], 3)) for k, v in sim.items()})
    print(f"\nwrote {out}")


def score_dict(d: dict, name: str) -> dict:
    ok5 = np.isfinite(d["p5mc"]) & np.isfinite(d["t5mc"])
    okh = np.isfinite(d["p5hmc"]) & np.isfinite(d["t5hmc"])
    wm5p, wm5t = window_mean(d["win"], d["p5mc"], d["t5mc"])
    wmhp, wmht = window_mean(d["win"], d["p5hmc"], d["t5hmc"])
    return dict(
        key=name, name=name,
        r2_5mc=r2(d["p5mc"][ok5], d["t5mc"][ok5]), r_5mc=pearson(d["p5mc"][ok5], d["t5mc"][ok5]),
        r2_5hmc=r2(d["p5hmc"][okh], d["t5hmc"][okh]), r_5hmc=pearson(d["p5hmc"][okh], d["t5hmc"][okh]),
        r2win_5mc=r2(wm5p, wm5t), r2win_5hmc=r2(wmhp, wmht),
        sd_ratio_5mc=float(d["p5mc"][ok5].std() / max(d["t5mc"][ok5].std(), 1e-9)),
        sd_ratio_5hmc=float(d["p5hmc"][okh].std() / max(d["t5hmc"][okh].std(), 1e-9)),
        mean_pred_5mc=float(d["p5mc"][ok5].mean()), mean_true_5mc=float(d["t5mc"][ok5].mean()),
        mean_pred_5hmc=float(d["p5hmc"][okh].mean()), mean_true_5hmc=float(d["t5hmc"][okh].mean()),
        n_cpg=int(ok5.sum()), n_win=int(np.unique(d["win"]).size),
    )


if __name__ == "__main__":
    main()
