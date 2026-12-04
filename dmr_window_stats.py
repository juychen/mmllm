#!/usr/bin/env python
"""Per-DMR +-200 bp window statistics, cell-type ranking and mixed-model fit.

Everything is recomputed from the per-CpG prediction table, so no re-inference
is needed when the window changes -- ``--windows 200,250`` produces both.

For every called DMR site (``AMY.16kb_site_map.tsv``) the window
``center +- W`` is averaged over the CpG positions scored inside it, giving one
``pred`` / ``obs`` per (celltype, mod, site, condition).  The disease - control
difference (MC - MW) is then:

  * summarised per celltype x mod (mean|dpred|, sd, sign agreement, r, r2, EV);
  * ranked (which cell type explains the DMR delta best);
  * fitted jointly:  dobbs ~ sum_c w_c * dpred_c ,  w >= 0, sum_c w_c = 1
    (non-negative least squares, exact simplex) -- if several cell types carry
    complementary information the joint R2 should beat every single one;
  * and compared with 500 held-out control windows (``cpg_test.bed``) that
    contain no DMR, which give the noise floor for every one of those numbers.

Usage
-----
  python dmr_window_stats.py \
      --tables deliverables/dmr_ranking_AMY_l1.tsv:l1_zero_rna \
      --bins-tsv deliverables/dmr_ranking_AMY_l1_bins.tsv \
      --windows 200,250 \
      --out-tsv deliverables/dmr_celltype_window_stats_AMY.tsv \
      --out-json deliverables/dmr_celltype_ranking_AMY.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

import dmr_celltype_ranking as R


COLS = ["celltype", "bin_name", "pos", "mod", "cond", "pred", "obs", "covered"]


def load_fast(path):
    """Read only what the window statistics need, with compact dtypes (the full table is ~14M rows)."""
    d = pd.read_csv(path, sep="\t", usecols=lambda c: c in COLS,
                    dtype={"pos": np.int64, "pred": np.float32, "obs": np.float32})
    d["covered"] = d["covered"].astype(str).str.lower().isin(("true", "1"))
    for c in ("celltype", "bin_name", "mod", "cond"):
        d[c] = d[c].astype("category")
    print(f"[load] {path}: {len(d)} rows", flush=True)
    return d


def simplex_fit(y, X):
    """min ||y - X w||^2 s.t. w >= 0, sum(w) = 1.  Returns (w, r2_centered, r2_uncentered)."""
    k = X.shape[1]
    x0 = np.full(k, 1.0 / k)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    bounds = [(0.0, 1.0)] * k
    res = minimize(lambda w: float(np.sum((y - X @ w) ** 2)), x0,
                   method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0.0, None)
    w = w / w.sum() if w.sum() > 0 else x0
    pred = X @ w
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_tot0 = float(np.sum(y ** 2))
    return (w,
            float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
            float(1 - ss_res / ss_tot0) if ss_tot0 > 0 else np.nan)


def mixed_rec(per_ct, cts):
    """Simplex-constrained joint fit on the sites shared by all cell types."""
    common = None
    for ct in cts:
        u = per_ct[ct].set_index("unit")
        common = u.index if common is None else common.intersection(u.index)
    if common is None or len(common) < 20:
        return None
    y = per_ct[cts[0]].set_index("unit").loc[common, "delta_obs"].to_numpy(float)
    X = np.column_stack([per_ct[ct].set_index("unit").loc[common, "delta_pred"].to_numpy(float)
                         for ct in cts])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, common = y[ok], X[ok], common[ok]
    if len(common) < 20:
        return None
    w, r2c, r2u = simplex_fit(y, X)
    rec = {"n_sites": int(len(common)), "r2_centered": r2c, "r2_uncentered": r2u,
           "weights": dict(zip(cts, [float(x) for x in w])), "single_best": {}}
    for ct in cts:
        col = per_ct[ct].set_index("unit").loc[common]
        mm = R.metrics(col["delta_pred"], col["delta_obs"])
        rec["single_best"][ct] = {"r2": mm.get("r2"), "r": mm.get("r"), "p": mm.get("p")}
    return rec


def window_units(site_map, bins, window, only_neg=False):
    sm = site_map.copy()
    sm["win_lo"] = sm["center"] - window
    sm["win_hi"] = sm["center"] + window
    sm["unit"] = sm["dmr"].astype(str)
    if sm["unit"].duplicated().any():
        sm["unit"] = sm["unit"] + "#" + sm["site_id"].astype(str)
    return sm


def per_site(df, bins_sub, idx, ct, mod, window):
    rows = []
    for u in bins_sub.itertuples():
        p_mc, o_mc, n_mc = R.window_mean(idx, ct, "MC", mod, u.bin_name, u.center - window, u.center + window)
        p_mw, o_mw, n_mw = R.window_mean(idx, ct, "MW", mod, u.bin_name, u.center - window, u.center + window)
        rows.append((u.unit, u.chr, u.center, p_mc, p_mw, o_mc, o_mw, min(n_mc, n_mw)))
    d = pd.DataFrame(rows, columns=["unit", "chr", "center", "pred_MC", "pred_MW",
                                    "obs_MC", "obs_MW", "n_cpg"])
    d["delta_pred"] = d["pred_MC"] - d["pred_MW"]
    d["delta_obs"] = d["obs_MC"] - d["obs_MW"]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True, help="comma list 'path:tag'")
    ap.add_argument("--site-map", default="/data1st1/junyi/output/mmllm/dmr_16kb_bins/AMY.16kb_site_map.tsv")
    ap.add_argument("--bins-tsv", required=True)
    ap.add_argument("--windows", default="200,250")
    ap.add_argument("--primary-window", type=int, default=200)
    ap.add_argument("--out-tsv", default="deliverables/dmr_celltype_window_stats_AMY.tsv")
    ap.add_argument("--out-json", default="deliverables/dmr_celltype_ranking_AMY.json")
    ap.add_argument("--out-sites", default="deliverables/dmr_site_delta_AMY_pm200.tsv")
    a = ap.parse_args()
    windows = [int(w) for w in a.windows.split(",") if w.strip()]

    site_map = pd.read_csv(a.site_map, sep="\t")
    site_map["mod"] = site_map["mod"].map(lambda m: R.MODMAP.get(m, m))
    site_map["chr"] = site_map["chr"].map(
        lambda c: c if str(c).startswith("chr") else "chr" + str(c))
    site_map["site_id"] = np.arange(len(site_map))
    site_map["dmr"] = site_map["dmr"].astype(str)

    b = pd.read_csv(a.bins_tsv, sep="\t").drop_duplicates("bin_name")
    neg_bins = b[b["bin_name"].astype(str).str.startswith("NEG_")].copy()
    dmr_bins = b[~b["bin_name"].astype(str).str.startswith("NEG_")].copy()

    sm = site_map.merge(b[["bin_name", "chr", "center"]], on=["bin_name", "chr"],
                        how="inner", suffixes=("", "_bin"))
    print(f"[units] {len(dmr_bins)} DMR bins -> {len(sm)} sites "
          f"({sm['mod'].value_counts().to_dict()}); {len(neg_bins)} control windows", flush=True)

    # units for each window size
    dmr_units = {w: window_units(sm, b, w) for w in windows}
    neg_units = {w: pd.DataFrame({
        "bin_name": neg_bins["bin_name"], "chr": neg_bins["chr"],
        "center": neg_bins["center"], "unit": neg_bins["bin_name"],
        "mod": "5mc"}) for w in windows}

    tables = R.parse_tables(a.tables)
    frames = []
    for path, tag in tables:
        d = load_fast(path)
        d["set"] = tag
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    del frames

    stats_rows, mixed_rows, site_out = [], [], {}
    for tag, dsub in df.groupby("set", observed=True):
        idx = R.index_positions(dsub)
        cts = sorted(dsub["celltype"].unique())
        for window in windows:
            for mod in ("5mc", "5hmc"):
                # ---- DMR sites -------------------------------------------
                per_ct = {}
                for ct in cts:
                    d = per_site(dsub, dmr_units[window][dmr_units[window]["mod"] == mod],
                                 idx, ct, mod, window)
                    d = d[(d["n_cpg"] > 0)]
                    per_ct[ct] = d
                    m = R.metrics(d["delta_pred"], d["delta_obs"])
                    stats_rows.append({"set": "DMR", "input": tag, "celltype": ct, "mod": mod,
                                       "window_bp": window, **m})
                    if window == a.primary_window:
                        site_out.setdefault(tag, []).append(
                            d.assign(celltype=ct, mod=mod)[
                                ["celltype", "chr", "center", "mod", "unit", "pred_MC",
                                 "pred_MW", "obs_MC", "obs_MW", "delta_pred", "delta_obs", "n_cpg"]])
                # ---- negative control ------------------------------------
                neg_ct = {}
                if len(neg_bins):
                    nn = pd.DataFrame({
                        "bin_name": neg_bins["bin_name"], "chr": neg_bins["chr"],
                        "center": neg_bins["center"], "unit": neg_bins["bin_name"]})
                    for ct in cts:
                        d = per_site(dsub, nn, idx, ct, mod, window)
                        d = d[(d["n_cpg"] > 0)]
                        neg_ct[ct] = d
                        m = R.metrics(d["delta_pred"], d["delta_obs"])
                        stats_rows.append({"set": "NEG", "input": tag, "celltype": ct, "mod": mod,
                                           "window_bp": window, **m})

                # ---- mixed model (DMR + negative control) ----------------
                for which, tab in (("DMR", per_ct), ("NEG", neg_ct)):
                    rec = mixed_rec(tab, cts) if tab else None
                    if rec is None:
                        continue
                    rec.update({"set": which, "input": tag, "mod": mod, "window_bp": window})
                    mixed_rows.append(rec)

    stats = pd.DataFrame(stats_rows)
    out_tsv = Path(a.out_tsv)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out_tsv, sep="\t", index=False, float_format="%.6g")
    print(f"[out] {out_tsv}", flush=True)

    # ---- per-site table (primary window) ---------------------------------
    sites_path = Path(a.out_sites)
    for tag, frames_ in site_out.items():
        cols = ["celltype", "chr", "center", "mod", "dmr", "pred_MC", "pred_MW",
                "obs_MC", "obs_MW", "delta_pred", "delta_obs", "n_cpg"]
        for i, d in enumerate(frames_):
            frames_[i] = d.rename(columns={"unit": "dmr"})[cols]
        all_sites = pd.concat(frames_, ignore_index=True)
        if i == 0:
            pass
        p = sites_path if len(site_out) == 1 else sites_path.with_name(
            f"{sites_path.stem}_{tag}{sites_path.suffix}")
        p.parent.mkdir(parents=True, exist_ok=True)
        all_sites.to_csv(p, sep="\t", index=False, float_format="%.6g")
        print(f"[out] {p} ({len(all_sites)} rows)", flush=True)

    # ---- json -------------------------------------------------------------
    payload = {"primary_window_bp": a.primary_window, "windows": windows,
               "tables": [list(t) for t in tables],
               "n_dmr_bins": int(len(dmr_bins)), "n_control_windows": int(len(neg_bins)),
               "n_dmr_sites": {m: int((sm["mod"] == m).sum()) for m in ("5mc", "5hmc")},
               "stats": stats.to_dict(orient="records"),
               "mixed_model": mixed_rows}
    payload["ranking"] = {}
    for tag in stats["input"].unique():
        payload["ranking"][tag] = {}
        for window in windows:
            payload["ranking"][tag][str(window)] = {}
            for mod in ("5mc", "5hmc"):
                d = stats[(stats["input"] == tag) & (stats["mod"] == mod) &
                          (stats["set"] == "DMR") & (stats["window_bp"] == window)]
                d = d.sort_values("r2", ascending=False)
                payload["ranking"][tag][str(window)][mod] = d[
                    ["celltype", "n", "r", "r2", "p", "spearman", "sign_agree", "ev",
                     "mean_abs_dpred", "sd_dpred", "mean_abs_dobs"]].to_dict(orient="records")
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[out] {a.out_json}", flush=True)

    # ---- console ---------------------------------------------------------
    for tag in stats["input"].unique():
        for window in windows:
            for mod in ("5mc", "5hmc"):
                for which in ("DMR", "NEG"):
                    d = stats[(stats["input"] == tag) & (stats["mod"] == mod) &
                              (stats["set"] == which) & (stats["window_bp"] == window)]
                    if d.empty:
                        continue
                    print(f"\n--- {tag} {mod} +/-{window}bp {which} (n={int(d['n'].iloc[0])}) ---")
                    for r in d.sort_values("r2", ascending=False).itertuples():
                        print(f"  {r.celltype:11s} r={r.r:+.3f} r2={r.r2:.4f} p={r.p:.3g} "
                              f"rho={r.spearman:+.3f} sign={r.sign_agree:.2f} EV={r.ev:+.3f} "
                              f"|dp|={r.mean_abs_dpred:.2f} sd={r.sd_dpred:.2f} |do|={r.mean_abs_dobs:.2f}")
    for rec in mixed_rows:
        if rec["window_bp"] != a.primary_window:
            continue
        ws = sorted(rec["weights"].items(), key=lambda kv: -kv[1])
        print(f"\n=== mixed model {rec['input']} {rec['mod']} +/-{rec['window_bp']}bp "
              f"n={rec['n_sites']} R2c={rec['r2_centered']:+.4f} R2u={rec['r2_uncentered']:+.4f}")
        print("   " + "  ".join(f"{c}={w:.3f}" for c, w in ws[:5]))


if __name__ == "__main__":
    main()
