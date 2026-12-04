#!/usr/bin/env python
"""Per-DMR window statistics and cell-type "explanatory power" ranking.

For every called DMR site (``AMY.16kb_site_map.tsv``) we take the window
``center +- 250 bp`` and average the generated / observed signal over the CpG
positions scored inside it.  That gives one ``pred`` and one ``obs`` per
(celltype, mod, DMR, condition); the disease - control difference (MC - MW)
is then correlated with the real bedGraph difference, separately for each
cell type, and the cell types are ranked by r^2 / explained variance.

Negative control: 500 held-out test windows (``cpg_test.bed``, chr8/9/X/Y,
zero overlap with the DMR bins) are treated exactly the same way -- their
centre +- 250 bp window is a pseudo-site where no real disease-control
difference is expected, so their r^2 is the noise floor.

Usage
-----
  python dmr_celltype_ranking.py \
      --tables deliverables/dmr_ranking_AMY_l1.tsv:l1_zero_rna \
      --site-map /data1st1/junyi/output/mmllm/dmr_16kb_bins/AMY.16kb_site_map.tsv \
      --bins-tsv deliverables/dmr_ranking_AMY_l1_bins.tsv \
      --window 250 \
      --out-tsv deliverables/dmr_celltype_window_stats_AMY.tsv \
      --out-json deliverables/dmr_celltype_ranking_AMY.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

MODMAP = {"5mC": "5mc", "5hmC": "5hmc"}


def parse_tables(spec):
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        path, _, tag = item.partition(":")
        out.append((path, tag or Path(path).stem))
    return out


def load_positions(path):
    df = pd.read_csv(path, sep="\t")
    df["covered"] = df["covered"].astype(str).str.lower().isin(("true", "1"))
    return df


def build_units(sites, bins_tsv, window):
    """sites: rows with bin_name/chr/center/mod(tag)/name; returns the unit table."""
    b = pd.read_csv(bins_tsv, sep="\t")
    b = b[["bin_name", "chr", "center"]].drop_duplicates("bin_name")
    s = sites.merge(b, on=["bin_name", "chr"], how="inner", suffixes=("", "_bin"))
    s["unit"] = s["bin_name"] + ":" + s["site_id"].astype(str)
    s["win_lo"] = s["center"] - window
    s["win_hi"] = s["center"] + window
    return s


def index_positions(df):
    """(celltype, cond, mod, bin_name) -> (pos, pred, obs, covered) arrays."""
    idx = {}
    for key, g in df.groupby(["celltype", "cond", "mod", "bin_name"], observed=True):
        g = g.sort_values("pos")
        idx[key] = (g["pos"].to_numpy(),
                    g["pred"].to_numpy(float),
                    g["obs"].to_numpy(float),
                    g["covered"].to_numpy(bool))
    return idx


def window_mean(idx, celltype, cond, mod, bin_name, lo, hi):
    arrays = idx.get((celltype, cond, mod, bin_name))
    if arrays is None:
        return np.nan, np.nan, 0
    pos, pred, obs, cov = arrays
    i0 = int(np.searchsorted(pos, lo, side="left"))
    i1 = int(np.searchsorted(pos, hi, side="right"))
    if i1 <= i0:
        return np.nan, np.nan, 0
    return (float(pred[i0:i1].mean()),
            float(obs[i0:i1][cov[i0:i1]].mean()) if cov[i0:i1].any() else np.nan,
            int(i1 - i0))


def metrics(dp, do):
    dp = np.asarray(dp, float)
    do = np.asarray(do, float)
    ok = np.isfinite(dp) & np.isfinite(do)
    n = int(ok.sum())
    if n < 3:
        return {"n": n}
    dp, do = dp[ok], do[ok]
    r, p = pearsonr(dp, do)
    rho, sp = spearmanr(dp, do)
    ss_res = float(np.sum((do - dp) ** 2))
    ss_tot = float(np.sum(do ** 2))
    ss_tot_c = float(np.sum((do - do.mean()) ** 2))
    agree = float((np.sign(dp) == np.sign(do)).mean())
    return {
        "n": n,
        "mean_abs_dpred": float(np.abs(dp).mean()),
        "sd_dpred": float(dp.std(ddof=1)),
        "mean_dpred": float(dp.mean()),
        "mean_abs_dobs": float(np.abs(do).mean()),
        "sd_dobs": float(do.std(ddof=1)),
        "r": float(r), "r2": float(r * r), "p": float(p),
        "spearman": float(rho), "spearman_p": float(sp),
        "sign_agree": agree,
        "ev": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "ev_centered": float(1.0 - ss_res / ss_tot_c) if ss_tot_c > 0 else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True,
                    help="comma list of per-CpG TSVs, optionally 'path:tag'")
    ap.add_argument("--site-map", default="/data1st1/junyi/output/mmllm/dmr_16kb_bins/AMY.16kb_site_map.tsv")
    ap.add_argument("--bins-tsv", required=True, help="*_bins.tsv written by predict_dmr_tracks.py")
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--out-tsv", default="deliverables/dmr_celltype_window_stats_AMY.tsv")
    ap.add_argument("--out-json", default="deliverables/dmr_celltype_ranking_AMY.json")
    ap.add_argument("--min-obs-frac", type=float, default=0.0,
                    help="drop sites whose window has fewer covered CpGs than this fraction of scored ones")
    a = ap.parse_args()

    site_map = pd.read_csv(a.site_map, sep="\t")
    site_map["mod"] = site_map["mod"].map(lambda m: MODMAP.get(m, m))
    # the site map uses bare chromosome names ("1"), the bins use "chr1"
    site_map["chr"] = site_map["chr"].map(
        lambda c: c if str(c).startswith("chr") else "chr" + str(c))
    site_map["site_id"] = np.arange(len(site_map))

    tables = parse_tables(a.tables)
    frames = []
    for path, tag in tables:
        d = load_positions(path)
        d["set"] = tag
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    b = pd.read_csv(a.bins_tsv, sep="\t")
    b = b[["bin_name", "chr", "center"]].drop_duplicates("bin_name")
    neg_bins = set(b.loc[b["bin_name"].astype(str).str.startswith("NEG_"), "bin_name"])
    dmr_bins = set(b["bin_name"]) - neg_bins
    print(f"[units] {len(dmr_bins)} DMR bins, {len(neg_bins)} control windows", flush=True)

    sm = site_map[site_map["bin_name"].isin(dmr_bins)].copy()
    sm = sm.merge(b, on=["bin_name", "chr"], how="inner", suffixes=("", "_bin"))
    sm["unit"] = sm["bin_name"] + ":" + sm["site_id"].astype(str)
    sm["win_lo"] = sm["center"] - a.window
    sm["win_hi"] = sm["center"] + a.window
    print(f"[units] {len(sm)} DMR sites "
          f"({sm['mod'].value_counts().to_dict()})", flush=True)

    nb = b[b["bin_name"].isin(neg_bins)].copy()
    nb = pd.concat([nb.assign(mod=m) for m in ("5mc", "5hmc")], ignore_index=True)
    nb["unit"] = nb["bin_name"] + ":" + nb["mod"]
    nb["site_id"] = -1
    nb["win_lo"] = nb["center"] - a.window
    nb["win_hi"] = nb["center"] + a.window
    print(f"[units] {len(nb) // 2} control windows (x2 mods)", flush=True)

    unit_frames = {"DMR": sm, "NEG": nb}
    records = []
    for tag, dsub in df.groupby("set", observed=True):
        idx = index_positions(dsub)
        cts = sorted(dsub["celltype"].unique())
        for which, units in unit_frames.items():
            for ct in cts:
                for mod in ("5mc", "5hmc"):
                    u = units[units["mod"] == mod]
                    if u.empty:
                        continue
                    per_unit = []
                    for unit in u.itertuples():
                        p_mc, o_mc, n_mc = window_mean(idx, ct, "MC", mod, unit.bin_name, unit.win_lo, unit.win_hi)
                        p_mw, o_mw, n_mw = window_mean(idx, ct, "MW", mod, unit.bin_name, unit.win_lo, unit.win_hi)
                        per_unit.append((unit.unit, p_mc, p_mw, o_mc, o_mw, n_mc, n_mw))
                    pu = pd.DataFrame(per_unit, columns=["unit", "p_mc", "p_mw", "o_mc", "o_mw", "n_mc", "n_mw"])
                    pu = pu[(pu["n_mc"] > 0) & (pu["n_mw"] > 0)]
                    m = metrics(pu["dp"] if "dp" in pu else (pu["p_mc"] - pu["p_mw"]),
                                pu["do"] if "do" in pu else (pu["o_mc"] - pu["o_mw"]))
                    if "n" not in m:
                        continue
                    lvl = metrics(pu["p_mc"], pu["o_mc"])
                    rec = {"set": which, "input": tag, "celltype": ct,
                           "mod": mod or "5mc", "window_bp": a.window}
                    rec.update(m)
                    rec["r_level"] = lvl.get("r", np.nan)
                    rec["r2_level"] = lvl.get("r2", np.nan)
                    rec["n_level"] = lvl.get("n", 0)
                    rec["_pu"] = pu.assign(unit=pu["unit"])
                    records.append(rec)
    per_unit_tables = {(r["input"], r["set"], r["celltype"], r["mod"]): r.pop("_pu") for r in records}
    stats = pd.DataFrame(records).sort_values(["set", "mod", "r2"], ascending=[True, True, False])

    # --- DMR r vs the noise floor (independent-sample Fisher z) -------------
    z_vs_null = []
    for _, row in stats[stats["set"] == "DMR"].iterrows():
        null = stats[(stats["set"] == "NEG") & (stats["input"] == row["input"])
                     & (stats["mod"] == row["mod"]) & (stats["celltype"] == row["celltype"])]
        if null.empty or not np.isfinite(row["r"]):
            z_vs_null.append((np.nan, np.nan))
            continue
        r0 = float(null["r"].iloc[0])
        n1, n2 = float(row["n"]), float(null["n"].iloc[0])
        z1 = np.arctanh(np.clip(row["r"], -0.999999, 0.999999))
        z0 = np.arctanh(np.clip(r0, -0.999999, 0.999999))
        se = np.sqrt(1.0 / max(n1 - 3, 1) + 1.0 / max(n2 - 3, 1))
        z = (z1 - z0) / se if se > 0 else np.nan
        from scipy.stats import norm
        z_vs_null.append((float(z), float(2 * (1 - norm.cdf(abs(z))))))
    stats["r_null_same_ct"] = np.nan
    stats["z_vs_null"] = np.nan
    stats["p_vs_null"] = np.nan
    dmr_idx = stats.index[stats["set"] == "DMR"]
    for i, (z, pv) in zip(dmr_idx, z_vs_null):
        stats.loc[i, "z_vs_null"], stats.loc[i, "p_vs_null"] = z, pv
        stats.loc[i, "r_null_same_ct"] = r0
    Path(a.out_tsv).parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(a.out_tsv, sep="\t", index=False, float_format="%.6g")
    print(f"[out] {a.out_tsv}", flush=True)

    payload = {"window_bp": a.window, "tables": [list(t) for t in tables],
               "n_dmr_bins": len(dmr_bins), "n_control_windows": len(neg_bins),
               "n_dmr_sites": int(len(sm)), "stats": stats.to_dict(orient="records"),
               "ranking": {}, "null": {}}
    for tag in stats["input"].unique():
        for mod in ("5mc", "5hmc"):
            key = f"{tag}|{mod}"
            d = stats[(stats["input"] == tag) & (stats["mod"] == mod) & (stats["set"] == "DMR")]
            d = d.sort_values("r2", ascending=False)
            payload["ranking"][key] = d[["celltype", "n", "r", "r2", "p", "spearman", "ev",
                                         "mean_abs_dpred", "sd_dpred"]].to_dict(orient="records")
            nn = stats[(stats["input"] == tag) & (stats["mod"] == mod) & (stats["set"] == "NEG")]
            payload["null"][key] = nn[["celltype", "n", "r", "r2", "p", "spearman", "sign_agree"]].to_dict(orient="records")
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[out] {a.out_json}", flush=True)

    for tag in stats["input"].unique():
        for mod in ("5mc", "5hmc"):
            for which in ("DMR", "NEG"):
                d = stats[(stats["input"] == tag) & (stats["mod"] == mod) & (stats["set"] == which)]
                if d.empty:
                    continue
                print(f"\n--- {tag} {mod} {which} (n={int(d['n'].iloc[0])}) ---")
                for r in d.sort_values("r2", ascending=False).itertuples():
                    print(f"  {r.celltype:11s} r={r.r:+.3f} r2={r.r2:.4f} p={r.p:.3g} "
                          f"rho={r.spearman:+.3f} sign={r.sign_agree:.2f} EV={r.ev:+.3f} "
                          f"|dp|={r.mean_abs_dpred:.2f} sd={r.sd_dpred:.2f}")


if __name__ == "__main__":
    main()
