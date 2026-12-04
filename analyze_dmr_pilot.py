#!/usr/bin/env python
"""Post-hoc statistics for the DMR whole-track generation pilot (L1 ATAC).

Reads the per-CpG table written by ``predict_dmr_tracks.py`` and adds the
numbers that the forward pass does not compute itself:

  1. per (mod, celltype) distributions of ``pred_MC - pred_MW`` and of the
     observed ``obs_MC - obs_MW``, plus their position-level / bin-level
     correlation (independent re-computation, cross-checks the summary json);
  2. the same contrast restricted to the called DMR sites from the site map;
  3. how much the *inputs* differ between MC and MW for each cell type
     (L1 ATAC profile correlation) -- i.e. is the condition signal there at
     all, or is the model being asked for something invisible?

Usage
-----
  python analyze_dmr_pilot.py \
      --table deliverables/dmr_track_pilot_AMY_l1.tsv \
      --bins /data1st1/junyi/output/mmllm/dmr_16kb_bins/AMY.16kb_bins.bed \
      --site-map /data1st1/junyi/output/mmllm/dmr_16kb_bins/AMY.16kb_site_map.tsv \
      --limit 200 --brain AMY --celltypes Astrocyte,GABA,Glut \
      --out deliverables/dmr_track_pilot_AMY_l1_stats.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest

L1_ATAC = "/data2st1/junyi/output/atac1112/l1_tracks/{brain}_{tag}_{ct}_track.bw"
BULK_ATAC = "/data1st1/junyi/methdata/atac/{brain}_{tag}_track.bw"


def _dist(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std()),
            "min": float(v.min()), "max": float(v.max()),
            "p05": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4])}


def _corr(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return {"n": int(x.size)}
    pr, sr = pearsonr(x, y), spearmanr(x, y)
    return {"n": int(x.size), "pearson": float(pr[0]), "pearson_p": float(pr[1]),
            "spearman": float(sr[0]), "spearman_p": float(sr[1])}


def wide_table(table):
    """pred/obs per condition in separate pivots, so column order can never be
    silently swapped (this bit the first version of this script)."""
    df = pd.read_csv(table, sep="\t")
    df["covered"] = df["covered"].astype(str).str.lower() == "true"
    key = [c for c in ("celltype", "bin_name", "chr", "pos", "mod") if c in df.columns]
    p = df.pivot_table(index=key, columns="cond", values="pred", aggfunc="first").add_prefix("pred_")
    o = df.pivot_table(index=key, columns="cond", values="obs", aggfunc="first").add_prefix("obs_")
    wide = p.join(o).reset_index()
    wide["delta_pred"] = wide["pred_MC"] - wide["pred_MW"]
    wide["delta_obs"] = wide["obs_MC"] - wide["obs_MW"]
    return df, wide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="deliverables/dmr_track_pilot_AMY_l1.tsv")
    ap.add_argument("--bins", default="/data1st1/junyi/output/mmllm/dmr_16kb_bins/AMY.16kb_bins.bed")
    ap.add_argument("--site-map", default="/data1st1/junyi/output/mmllm/dmr_16kb_bins/AMY.16kb_site_map.tsv")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--brain", default="AMY")
    ap.add_argument("--celltypes", default="Astrocyte,GABA,Glut")
    ap.add_argument("--atac-mode", choices=["l1", "bulk"], default="l1")
    ap.add_argument("--out", default="deliverables/dmr_track_pilot_AMY_l1_stats.json")
    ap.add_argument("--no-bigwig", action="store_true")
    a = ap.parse_args()

    df, wide = wide_table(a.table)
    has_ct = "celltype" in wide.columns
    cts = sorted(wide["celltype"].unique()) if has_ct else [""]
    stats = {"table": a.table, "n_rows": int(len(df)), "celltypes": cts}

    ok = wide.dropna(subset=["obs_MC", "obs_MW"]).copy()
    group_keys = ["mod"] + (["celltype"] if has_ct else [])
    delta, site_stats = {}, {}
    for keys, g in ok.groupby(group_keys, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        mod, ct = keys[0], (keys[1] if len(keys) > 1 else "")
        bm = g.groupby("bin_name", observed=True)[["delta_pred", "delta_obs"]].mean()
        e = {
            "n_bins": int(len(bm)), "n_positions": int(len(g)),
            "delta_pred_pos": _dist(g["delta_pred"]),
            "delta_obs_pos": _dist(g["delta_obs"]),
            "delta_pred_bin": _dist(bm["delta_pred"]),
            "delta_obs_bin": _dist(bm["delta_obs"]),
            "mean_abs_delta_pred_bin": float(bm["delta_pred"].abs().mean()),
            "mean_abs_delta_obs_bin": float(bm["delta_obs"].abs().mean()),
            "pos_level": _corr(g["delta_pred"], g["delta_obs"]),
            "bin_level": _corr(bm["delta_pred"], bm["delta_obs"]),
            "frac_bins_abs_dobs_gt1": float((bm["delta_obs"].abs() > 1).mean()),
            "frac_bins_abs_dpred_gt1": float((bm["delta_pred"].abs() > 1).mean()),
        }
        for thr in (1.0, 2.0):
            sel = bm[bm["delta_obs"].abs() > thr]
            k = int((np.sign(sel["delta_pred"]) == np.sign(sel["delta_obs"])).sum())
            e[f"sign_agree_abs_do_gt{int(thr)}"] = {
                "n": int(len(sel)), "k": k,
                "frac": float(k / len(sel)) if len(sel) else None,
                "binom_p": float(binomtest(k, len(sel), 0.5).pvalue) if len(sel) else None}
        delta.setdefault(mod, {})[ct] = e
    stats["delta"] = delta

    # ---- DMR-site-restricted contrast -----------------------------------
    try:
        sm = pd.read_csv(a.site_map, sep="\t")
        sm = sm[sm["bin_name"].isin(ok["bin_name"].unique())]
        modmap = {"5mC": "5mc", "5hmC": "5hmc"}
        for keys, sub in ok.groupby(group_keys, observed=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            mod, ct = keys[0], (keys[1] if len(keys) > 1 else "")
            s = sm[sm["mod"] == {v: k for k, v in modmap.items()}[mod]]
            mask = np.zeros(len(sub), dtype=bool)
            bin_v = sub["bin_name"].to_numpy()
            pos_v = sub["pos"].to_numpy()
            for _, r in s.iterrows():
                mask |= (bin_v == r["bin_name"]) & (pos_v >= r["start"]) & (pos_v <= r["end"])
            ss = sub[mask]
            if len(ss) < 20:
                continue
            bm = ss.groupby("bin_name", observed=True)[["delta_pred", "delta_obs"]].mean()
            site_stats.setdefault(mod, {})[ct] = {
                "n_sites": int(len(s)), "n_positions": int(len(ss)), "n_bins": int(len(bm)),
                "mean_abs_delta_obs": float(bm["delta_obs"].abs().mean()),
                "mean_abs_delta_pred": float(bm["delta_pred"].abs().mean()),
                "bin_level": _corr(bm["delta_pred"], bm["delta_obs"]),
            }
        stats["dmr_site_restricted"] = site_stats
    except Exception as exc:                                   # pragma: no cover
        stats["dmr_site_restricted"] = {"error": f"{type(exc).__name__}: {exc}"}

    # ---- does the ATAC input carry a condition difference? --------------
    if not a.no_bigwig:
        import pyBigWig
        bins = pd.read_csv(a.bins, sep="\t", header=None,
                           names=["chr", "start", "end", "name", "score", "strand"]).head(a.limit)
        rows_out = {}
        for ct in cts:
            tpl = L1_ATAC if a.atac_mode == "l1" else BULK_ATAC
            try:
                h = [pyBigWig.open(tpl.format(brain=a.brain, tag=t, ct=ct)) for t in ("MC", "MW")]
            except Exception as exc:                           # pragma: no cover
                rows_out[ct] = {"error": f"{type(exc).__name__}: {exc}"}
                continue
            rs, rels, frac = [], [], []
            for _, r in bins.iterrows():
                c = str(r["chr"])
                try:
                    x = np.nan_to_num(h[0].values(c, int(r["start"]), int(r["end"])), nan=0.0)
                    y = np.nan_to_num(h[1].values(c, int(r["start"]), int(r["end"])), nan=0.0)
                except RuntimeError:
                    c = "chr" + c.removeprefix("chr")
                    x = np.nan_to_num(h[0].values(c, int(r["start"]), int(r["end"])), nan=0.0)
                    y = np.nan_to_num(h[1].values(c, int(r["start"]), int(r["end"])), nan=0.0)
                if x.std() > 1e-9 and y.std() > 1e-9:
                    rs.append(float(np.corrcoef(x, y)[0, 1]))
                rels.append(float(np.abs(x - y).mean() / max(x.mean(), y.mean(), 1e-9)))
                frac.append(float(((x > 0) | (y > 0)).mean()))
            rows_out[ct] = {"profile_r": _dist(rs), "rel_abs_diff": _dist(rels),
                            "frac_bp_nonzero": _dist(frac)}
        stats["atac_input_divergence_MC_vs_MW"] = rows_out

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(stats, indent=2), encoding="utf-8")

    for mod, by_ct in stats["delta"].items():
        for ct, e in by_ct.items():
            bl, pl = e["bin_level"], e["pos_level"]
            print(f"{mod:5s} {ct:10s} bins={e['n_bins']:4d} |dp|={e['mean_abs_delta_pred_bin']:5.2f} "
                  f"|do|={e['mean_abs_delta_obs_bin']:5.2f} bin_r={bl.get('pearson')} "
                  f"pos_r={pl.get('pearson')} sign_gt1={e['sign_agree_abs_do_gt1']['frac']}")
    print(f"\n[out] {a.out}")


if __name__ == "__main__":
    main()
