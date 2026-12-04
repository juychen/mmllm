#!/usr/bin/env python3
"""Post-hoc analysis of eval_celltype_atac_only.py output.

Turns the raw per-CpG prediction dump into:
  * per-group / pooled metrics for every condition (CpG-level, window-level,
    within-window ordering)
  * all-pairs cell-type delta analysis (does ATAC reproduce a *difference*
    between two cell types, or only a shared accessibility prior?)
  * a markdown report and three figures
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

COND_LABELS = {
    "atac": "seq+ATAC (own)",
    "seq": "seq only",
    "atac_rna": "seq+ATAC+RNA",
    "atac_wrongregion": "seq+ATAC (other region)",
    "atac_wrongsex": "seq+ATAC (other sex)",
    "hmc_from_mc": "+5mC (5hmC hidden)",
    "mc_from_hmc": "+5hmC (5mC hidden)",
}
FIELDS = ("win", "pos", "spacing", "t5mc", "p5mc", "t5hmc", "p5hmc")
GROUP_ORDER = ["MC_AMY", "MW_AMY", "MC_HIP", "MW_HIP", "MC_PFC", "MW_PFC"]
REGION = ["AMY", "AMY", "HIP", "HIP", "PFC", "PFC"]


def r2(p, t):
    if p.size < 2:
        return float("nan")
    return 1.0 - float(((t - p) ** 2).sum()) / max(float(((t - t.mean()) ** 2).sum()), 1e-12)


def pearson(p, t):
    if p.size < 2:
        return float("nan")
    x, y = p - p.mean(), t - t.mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / max(den, 1e-12))


def nanpearson(p, t):
    ok = np.isfinite(p) & np.isfinite(t)
    return pearson(p[ok], t[ok]) if ok.sum() > 2 else float("nan")


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    out = {}
    pat = re.compile(r"^g(\d+)_(.+?)_(win|pos|spacing|t5mc|p5mc|t5hmc|p5hmc)$")
    for k in z.files:
        m = pat.match(k)
        if not m:
            continue
        g, cond, field = int(m.group(1)), m.group(2), m.group(3)
        out.setdefault((g, cond), {})[field] = z[k]
    return out


def window_agg(win, vals):
    """mean of vals per window -> (unique windows, means)"""
    wu, inv = np.unique(win, return_inverse=True)
    cnt = np.bincount(inv)
    s = np.bincount(inv, weights=vals)
    return wu, s / np.maximum(cnt, 1)


def within_window_spearman(win, pred, target):
    rho, n = [], 0
    order = np.argsort(win, kind="stable")
    w_sorted, p_sorted, t_sorted = win[order], pred[order], target[order]
    bounds = np.flatnonzero(np.diff(w_sorted)) + 1
    for a, b in zip(np.r_[0, bounds], np.r_[bounds, w_sorted.size]):
        if b - a < 8:
            continue
        pp, tt = p_sorted[a:b], t_sorted[a:b]
        if pp.std() < 1e-9 or tt.std() < 1e-9:
            continue
        rho.append(spearmanr(pp, tt).correlation)
        n += 1
    return (float(np.nanmean(rho)) if rho else float("nan")), n


def block_stats(d, track_prefix):
    """metrics for one (group, condition) track ('mc' -> t5mc/p5mc)."""
    tkey, pkey = f"t{track_prefix}", f"p{track_prefix}"
    if pkey not in d or tkey not in d:
        return None
    p, t, win = d[pkey], d[tkey], d["win"]
    ok = np.isfinite(p)
    if ok.sum() < 50:
        return None
    p, t, win = p[ok], t[ok], win[ok]
    wu, tm = window_agg(win, t)
    _, pm = window_agg(win, p)
    sp, nwin = within_window_spearman(win, p, t)
    return {
        "n_cpg": int(p.size),
        "n_window": int(wu.size),
        "r2": r2(p, t),
        "pearson": pearson(p, t),
        "spearman": float(spearmanr(p, t).correlation),
        "mae": float(np.abs(p - t).mean()),
        "rmse": float(np.sqrt(((p - t) ** 2).mean())),
        "mean_target": float(t.mean()),
        "mean_pred": float(p.mean()),
        "sd_target": float(t.std()),
        "sd_pred": float(p.std()),
        "r2_windowmean": r2(pm, tm),
        "pearson_windowmean": pearson(pm, tm),
        "sd_windowmean_target": float(tm.std()),
        "sd_windowmean_pred": float(pm.std()),
        "within_window_spearman": sp,
        "windows_scored": nwin,
    }


def strata(p, t, edges, label):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (t >= lo) & (t < hi) if hi < edges[-1] else (t >= lo) & (t <= hi)
        if sel.sum() >= 100:
            out[f"{label}[{lo:g},{hi:g})"] = {
                "n": int(sel.sum()), "r2": r2(p[sel], t[sel]),
                "pearson": pearson(p[sel], t[sel]),
                "mean_target": float(t[sel].mean()), "mean_pred": float(p[sel].mean()),
            }
    return out


def spacing_strata(d, pkey, tkey):
    sp = d["spacing"]
    bins = [(0, 2), (2, 11), (11, 51), (51, 10 ** 9)]
    out = {}
    for lo, hi in bins:
        sel = (sp >= lo) & (sp < hi)
        if sel.sum() >= 100:
            out[f"spacing[{lo},{hi})"] = {
                "n": int(sel.sum()),
                "r2": r2(d[pkey][sel], d[tkey][sel]),
                "pearson": pearson(d[pkey][sel], d[tkey][sel]),
            }
    return out


def pair_delta(A, B, track):
    tkey, pkey = f"t{track}", f"p{track}"
    ka = A["win"].astype(np.int64) * 100000 + A["pos"]
    kb = B["win"].astype(np.int64) * 100000 + B["pos"]
    common, ia, ib = np.intersect1d(ka, kb, return_indices=True)
    pa, pb = A[pkey][ia], B[pkey][ib]
    ta, tb = A[tkey][ia], B[tkey][ib]
    ok = np.isfinite(pa) & np.isfinite(pb)
    if ok.sum() < 200:
        return None
    dt, dp = tb[ok] - ta[ok], pb[ok] - pa[ok]
    slope = float(np.polyfit(dt, dp, 1)[0]) if dt.std() > 1e-9 else float("nan")
    return {
        "n": int(ok.sum()),
        "pearson_delta": pearson(dp, dt),
        "spearman_delta": float(spearmanr(dp, dt).correlation),
        "slope_delta": slope,
        "sign_agree": float((np.sign(dp) == np.sign(dt)).mean()),
        "sd_delta_true": float(dt.std()),
        "sd_delta_pred": float(dp.std()),
        "sd_ratio": float(dp.std() / max(dt.std(), 1e-9)),
        "mean_delta_true": float(dt.mean()),
        "mean_delta_pred": float(dp.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-prefix", required=True, help="path prefix, no extension")
    ap.add_argument("--figdir", default="")
    args = ap.parse_args()

    raw = json.load(open(args.json))
    data = load_npz(args.npz)
    groups = sorted({g for g, _ in data})
    conds = [c for c in COND_LABELS if any((g, c) in data for g in groups)]
    out_prefix = Path(args.out_prefix)
    figdir = Path(args.figdir or out_prefix.parent)

    res = {"meta": raw["meta"], "groups": {}, "pooled": {}, "strata": {},
           "pair_delta": {}, "delta_summary": {}}

    for g in groups:
        name = f"{g}_{GROUP_ORDER[g] if g < len(GROUP_ORDER) else g}"
        res["groups"][name] = {}
        for cond in conds:
            d = data.get((g, cond))
            if not d:
                continue
            rec = {}
            for tag, prefix in (("mc", "5mc"), ("hmc", "5hmc")):
                st = block_stats(d, prefix)
                if st:
                    rec[tag] = st
            if not rec:
                continue
            res["groups"][name][cond] = rec
            # how much do the ATAC variants actually move the prediction?
            for other in (() if cond != "atac" else ("seq", "atac_wrongregion", "atac_wrongsex")):
                d0 = data.get((g, "atac"))
                d1 = data.get((g, other))
                if not d0 or not d1:
                    continue
                sim = {}
                for track in ("5mc", "5hmc"):
                    p0, p1 = d0[f"p{track}"], d1[f"p{track}"]
                    if p0.size != p1.size:
                        continue
                    ok = np.isfinite(p0) & np.isfinite(p1)
                    if ok.sum() < 100:
                        continue
                    sim[track] = {
                        "pearson_pred": pearson(p0[ok], p1[ok]),
                        "sd_pred_atac": float(p0[ok].std()),
                        "sd_pred_other": float(p1[ok].std()),
                        "mean_abs_delta": float(np.abs(p0[ok] - p1[ok]).mean()),
                        "sd_delta": float((p0[ok] - p1[ok]).std()),
                    }
                if sim:
                    res["groups"][name][f"pred_similarity_vs_{other}"] = sim
            # strata use the same ok-mask as block_stats
            for tag, prefix, edges in (("mc", "5mc", [-0.01, 0.01, 20, 40, 60, 80, 100]),
                                       ("hmc", "5hmc", [-0.01, 0.01, 10, 20, 40, 100])):
                p, t = d[f"p{prefix}"], d[f"t{prefix}"]
                ok = np.isfinite(p)
                if ok.sum() < 100:
                    continue
                key = f"{name}:{cond}:{tag}"
                dd = {f"p{prefix}": p[ok], f"t{prefix}": t[ok],
                      "spacing": d["spacing"][ok]}
                st = strata(p[ok], t[ok], edges, tag)
                st.update(spacing_strata(dd, f"p{prefix}", f"t{prefix}"))
                res["strata"][key] = st

    # pooled across groups
    for cond in conds:
        agg = {}
        for tag, prefix in (("mc", "5mc"), ("hmc", "5hmc")):
            ps, ts = [], []
            for g in groups:
                d = data.get((g, cond))
                if not d:
                    continue
                p, t = d[f"p{prefix}"], d[f"t{prefix}"]
                ok = np.isfinite(p)
                ps.append(p[ok])
                ts.append(t[ok])
            if ps:
                p, t = np.concatenate(ps), np.concatenate(ts)
                if p.size >= 50:
                    agg[tag] = {"n_cpg": int(p.size), "r2": r2(p, t),
                                "pearson": pearson(p, t),
                                "spearman": float(spearmanr(p, t).correlation)}
        if agg:
            res["pooled"][cond] = agg

    # all-pairs cell-type deltas
    for a, b in itertools.combinations(groups, 2):
        pair = f"g{a}_{GROUP_ORDER[a] if a < len(GROUP_ORDER) else a}__vs__g{b}_{GROUP_ORDER[b] if b < len(GROUP_ORDER) else b}"
        res["pair_delta"][pair] = {}
        for cond in conds:
            if (a, cond) not in data or (b, cond) not in data:
                continue
            for track in ("5mc", "5hmc"):
                st = pair_delta(data[(a, cond)], data[(b, cond)], track)
                if st:
                    res["pair_delta"][pair][f"{cond}:{track}"] = st

    # compact summary of the delta analysis: region pairs, atac condition
    for track in ("5mc", "5hmc"):
        sel = {k: v for k, v in res["pair_delta"].items()
               if any(f"atac:{track}" in vv for vv in [v])}
        rows = []
        for pair, vv in sel.items():
            st = vv.get(f"atac:{track}")
            if st:
                rows.append({"pair": pair, **{k: st[k] for k in
                                              ("n", "pearson_delta", "spearman_delta", "slope_delta",
                                               "sign_agree", "sd_ratio")}})
        if rows:
            res["delta_summary"][track] = {
                "n_pairs": len(rows),
                "mean_pearson_delta": float(np.mean([r["pearson_delta"] for r in rows])),
                "mean_sd_ratio": float(np.mean([r["sd_ratio"] for r in rows])),
                "mean_sign_agree": float(np.mean([r["sign_agree"] for r in rows])),
                "rows": rows,
            }

    with open(f"{out_prefix}_analysis.json", "w") as fh:
        json.dump(res, fh, indent=2)

    # ------------------------------------------------------------------ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[analysis] matplotlib unavailable: {exc}")
        plt = None

    if plt is not None:
        figdir.mkdir(parents=True, exist_ok=True)
        # Fig 1: R2 per group per condition
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
        for ax, tag, title in zip(axes, ("mc", "hmc"), ("mCG (5mC)", "5hmC")):
            x = np.arange(len(groups))
            show = [c for c in conds if c in ("seq", "atac", "atac_rna",
                                              "atac_wrongregion", "atac_wrongsex")]
            w = 0.8 / max(len(show), 1)
            for i, cond in enumerate(show):
                vals = [res["groups"].get(f"{g}_{GROUP_ORDER[g]}", {}).get(cond, {}).get(tag, {}).get("r2", np.nan)
                        for g in groups]
                ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=COND_LABELS.get(cond, cond))
            ax.set_xticks(x)
            ax.set_xticklabels([GROUP_ORDER[g] for g in groups], rotation=30)
            ax.set_title(title)
            ax.set_ylabel("CpG-level $R^2$ (both methylation tracks hidden)")
            ax.grid(axis="y", alpha=.3)
        axes[0].legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(figdir / "fig1_r2_by_group_condition.png", dpi=180)
        plt.close(fig)

        # Fig 2: delta scatter (region pairs) for 5mC and 5hmC
        pairs_region = [(a, b) for a, b in itertools.combinations(groups, 2) if REGION[a] != REGION[b]]
        if pairs_region:
            n = min(len(pairs_region), 6)
            fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6.2), squeeze=False)
            for col, (a, b) in enumerate(pairs_region[:n]):
                for row, track in enumerate(("5mc", "5hmc")):
                    ax = axes[row][col]
                    A, B = data.get((a, "atac")), data.get((b, "atac"))
                    if not A or not B:
                        ax.axis("off")
                        continue
                    ka = A["win"].astype(np.int64) * 100000 + A["pos"]
                    kb = B["win"].astype(np.int64) * 100000 + B["pos"]
                    common, ia, ib = np.intersect1d(ka, kb, return_indices=True)
                    tkey, pkey = f"t{track}", f"p{track}"
                    ok = np.isfinite(A[pkey][ia]) & np.isfinite(B[pkey][ib])
                    dt = B[tkey][ib][ok] - A[tkey][ia][ok]
                    dp = B[pkey][ib][ok] - A[pkey][ia][ok]
                    ax.hexbin(dt, dp, gridsize=40, cmap="Blues", mincnt=1)
                    ax.axhline(0, color="k", lw=.5)
                    ax.axvline(0, color="k", lw=.5)
                    ax.set_title(f"{GROUP_ORDER[a]} vs {GROUP_ORDER[b]}\nr={pearson(dp, dt):.3f}",
                                 fontsize=8)
                    ax.set_xlabel(f"true $\\Delta$ {track}", fontsize=8)
                    if col == 0:
                        ax.set_ylabel(f"pred $\\Delta$ {track}", fontsize=8)
            fig.suptitle("Cell-type difference prediction (own ATAC, both methylation tracks hidden)")
            fig.tight_layout()
            fig.savefig(figdir / "fig2_delta_scatter.png", dpi=180)
            plt.close(fig)

        # Fig 3: calibration + within-bin discrimination by true methylation level
        fig, axes = plt.subplots(2, 2, figsize=(9.5, 7))
        for col, tag in enumerate(("mc", "hmc")):
            axc, axp = axes[0, col], axes[1, col]
            key_prefix = f"0_{GROUP_ORDER[0]}:"
            axc.plot([0, 100], [0, 100], "k--", lw=.8, label="y = x")
            for cond in ("seq", "atac"):
                k = f"{key_prefix}{cond}:{tag}"
                if k not in res["strata"]:
                    continue
                items = [(kk, vv) for kk, vv in res["strata"][k].items() if kk.startswith(tag)]
                if not items:
                    continue
                labs = [i[0].split("[")[1].split(")")[0] for i in items]
                mt = [i[1]["mean_target"] for i in items]
                mp = [i[1]["mean_pred"] for i in items]
                lab = COND_LABELS.get(cond, cond)
                axc.plot(mt, mp, "o-", label=lab, ms=4)
                axp.plot(range(len(items)), [i[1]["pearson"] for i in items], "o-",
                         label=lab, ms=4)
                axp.set_xticks(range(len(items)))
                axp.set_xticklabels(labs, rotation=45, fontsize=7)
            axc.set_xlabel(f"true {tag} mean (%)", fontsize=8)
            axc.set_ylabel(f"predicted {tag} mean (%)", fontsize=8)
            axc.set_title(f"{tag} calibration by methylation bin (MC_AMY GC)", fontsize=9)
            axc.grid(alpha=.3); axc.legend(fontsize=7)
            axp.set_ylabel("Pearson r within bin", fontsize=8)
            axp.set_title(f"{tag} within-bin discrimination", fontsize=9)
            axp.set_ylim(min(0, axp.get_ylim()[0]), 0.55)
            axp.grid(alpha=.3); axp.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figdir / "fig3_strata.png", dpi=180)
        plt.close(fig)

    # ------------------------------------------------------------------- report
    L = []
    A = L.append
    A("# pool6 per-cell-type ATAC-only prediction (sequence + own ATAC -> mCG / 5hmC)\n")
    A(f"- checkpoint: `{res['meta']['checkpoint']}`")
    A(f"- test windows: `{res['meta']['regions_bed']}` "
      f"(sampled {res['meta']['n_windows_requested']} windows, shared across groups; "
      f"seed {res['meta']['seed']})")
    A(f"- seq_len {res['meta']['seq_len']}; both methylation query tracks hidden "
      f"(`query_present=[0,0]`), RNA hidden unless stated\n")
    A("## Per-group CpG-level metrics\n")
    hdr = "| group | condition | n CpG | R2 mCG | r mCG | R2 5hmC | r 5hmC | R2 mCG (window mean) |"
    A(hdr)
    A("|---|---|---|---|---|---|---|---|")
    for g in groups:
        name = f"{g}_{GROUP_ORDER[g]}"
        for cond in conds:
            rec = res["groups"].get(name, {}).get(cond)
            if not rec:
                continue
            mc, hm = rec.get("mc", {}), rec.get("hmc", {})
            A(f"| {GROUP_ORDER[g]} | {COND_LABELS.get(cond, cond)} | {mc.get('n_cpg', hm.get('n_cpg', 0))} | "
              f"{mc.get('r2', float('nan')):.4f} | {mc.get('pearson', float('nan')):.4f} | "
              f"{hm.get('r2', float('nan')):.4f} | {hm.get('pearson', float('nan')):.4f} | "
              f"{mc.get('r2_windowmean', float('nan')):.4f} |")
    A("\n## Pooled across the six groups\n")
    A("| condition | n CpG | R2 mCG | r mCG | R2 5hmC | r 5hmC |")
    A("|---|---|---|---|---|---|")
    for cond in conds:
        rec = res["pooled"].get(cond)
        if not rec:
            continue
        mc, hm = rec.get("mc", {}), rec.get("hmc", {})
        A(f"| {COND_LABELS.get(cond, cond)} | {mc.get('n_cpg', hm.get('n_cpg', 0))} | "
          f"{mc.get('r2', float('nan')):.4f} | {mc.get('pearson', float('nan')):.4f} | "
          f"{hm.get('r2', float('nan')):.4f} | {hm.get('pearson', float('nan')):.4f} |")
    A("\n## Cell-type difference reproduction (`atac` condition)\n")
    A("| mark | pairs | mean r(Δpred, Δtrue) | mean sd(Δpred)/sd(Δtrue) | mean sign agreement |")
    A("|---|---|---|---|---|")
    for track, s in res["delta_summary"].items():
        A(f"| {track} | {s['n_pairs']} | {s['mean_pearson_delta']:.4f} | "
          f"{s['mean_sd_ratio']:.3f} | {s['mean_sign_agree']:.3f} |")
    A("\n### region-vs-region pairs\n")
    A("| pair | mark | n | r(Δpred,Δtrue) | sd ratio | sign agree |")
    A("|---|---|---|---|---|---|")
    for pair, vv in res["pair_delta"].items():
        ga = pair.split("__vs__")[0].split("_")[1]
        gb = pair.split("__vs__")[1].split("_")[1]
        if ga == gb:
            continue
        for track in ("5mc", "5hmc"):
            st = vv.get(f"atac:{track}")
            if st:
                A(f"| {pair} | {track} | {st['n']} | {st['pearson_delta']:.4f} | "
                  f"{st['sd_ratio']:.3f} | {st['sign_agree']:.3f} |")
    A("\n## Window-level view and prediction compression (pooled)\n")
    A("| mark | condition | R2 CpG | R2 window-mean | within-window Spearman | sd(pred)/sd(true) |")
    A("|---|---|---|---|---|---|")
    for tag, prefix in (("5mC", "5mc"), ("5hmC", "5hmc")):
        for cond in ("atac", "seq", "atac_rna"):
            rs, rm, ws, sd, sdt, n = [], [], [], [], [], 0
            for g in groups:
                rec = res["groups"].get(f"{g}_{GROUP_ORDER[g]}", {}).get(cond, {}).get(
                    "mc" if prefix == "5mc" else "hmc")
                if not rec:
                    continue
                rs.append(rec["r2"]); rm.append(rec["r2_windowmean"])
                ws.append(rec["within_window_spearman"])
                sd.append(rec["sd_pred"]); sdt.append(rec["sd_target"]); n += rec["n_cpg"]
            if not rs:
                continue
            A(f"| {tag} | {COND_LABELS.get(cond, cond)} | {np.mean(rs):.4f} | {np.mean(rm):.4f} | "
              f"{np.mean(ws):.4f} | {np.mean(sd) / np.mean(sdt):.3f} |")
    A("\n## Does the identity of the ATAC track matter? (pooled, `atac` condition)\n")
    A("| comparison | mark | r(pred) | mean abs delta (pp) | sd delta (pp) |")
    A("|---|---|---|---|---|")
    for other in ("seq", "atac_wrongregion", "atac_wrongsex"):
        for tag in ("5mc", "5hmc"):
            rs, md, sdd = [], [], []
            for g in groups:
                sim = res["groups"].get(f"{g}_{GROUP_ORDER[g]}", {}).get(
                    f"pred_similarity_vs_{other}", {}).get(tag)
                if not sim:
                    continue
                rs.append(sim["pearson_pred"]); md.append(sim["mean_abs_delta"])
                sdd.append(sim["sd_delta"])
            if rs:
                A(f"| own ATAC vs {COND_LABELS.get(other, other)} | {tag} | {np.mean(rs):.4f} | "
                  f"{np.mean(md):.2f} | {np.mean(sdd):.2f} |")

    A("\n## Calibration by true methylation level (MC_AMY, GC window)\n")
    A("| bin | n | mean true | mean pred (seq+ATAC) | mean pred (seq only) |")
    A("|---|---|---|---|---|")
    k_atac = f"0_{GROUP_ORDER[0]}:atac:mc"
    k_seq = f"0_{GROUP_ORDER[0]}:seq:mc"
    if k_atac in res["strata"]:
        for bk, vv in res["strata"][k_atac].items():
            if not bk.startswith("mc"):
                continue
            vv2 = res["strata"].get(k_seq, {}).get(bk, {})
            A(f"| {bk} | {vv['n']} | {vv['mean_target']:.1f} | {vv['mean_pred']:.1f} | "
              f"{vv2.get('mean_pred', float('nan')):.1f} |")

    text = "\n".join(L) + "\n"
    Path(f"{out_prefix}_report.md").write_text(text)
    print(text[:3000])
    print(f"[analysis] wrote {out_prefix}_analysis.json / _report.md")


if __name__ == "__main__":
    main()
