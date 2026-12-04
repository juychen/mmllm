#!/usr/bin/env python
"""Does the generated MC-MW shift track the ATAC MC-MW input shift?

Two questions that the DMR correlation analysis cannot answer on its own:

1. per 16 kb window, is the generated ``delta_pred`` correlated with the
   cell-type-specific L1 ATAC ``delta_ATAC`` (= MC - MW mean signal)?  If yes,
   the model *is* condition-responsive; it just does not convert that response
   into the right methylation difference.
2. how similar are the 9 cell types' ``delta_pred`` profiles to each other
   (consistency matrix)?  Cell types with similar ATAC should give similar
   ``delta_pred`` while the (shared) bedGraph ``delta_obs`` stays the same for
   all of them.

Usage
-----
  python dmr_atac_response.py --tsv deliverables/dmr_ranking_AMY_l1.tsv \
      --bins-tsv deliverables/dmr_ranking_AMY_l1_bins.tsv \
      --out deliverables/dmr_atac_response_AMY.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

L1 = "/data2st1/junyi/output/atac1112/l1_tracks/{brain}_{cond}_{ct}_track.bw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default="deliverables/dmr_ranking_AMY_l1.tsv")
    ap.add_argument("--bins-tsv", default="deliverables/dmr_ranking_AMY_l1_bins.tsv")
    ap.add_argument("--brain", default="AMY")
    ap.add_argument("--out", default="deliverables/dmr_atac_response_AMY.json")
    a = ap.parse_args()

    import pyBigWig

    d = pd.read_csv(a.tsv, sep="\t",
                    usecols=lambda c: c in ("celltype", "bin_name", "mod", "cond", "pred"),
                    dtype={"pred": np.float32})
    g = d.groupby(["celltype", "mod", "cond", "bin_name"], observed=True)["pred"].mean().unstack("cond")
    dp = (g["MC"] - g["MW"]).rename("dpred").reset_index()
    print(f"[pred] {len(dp)} (celltype, mod, bin) bin means", flush=True)

    bins = pd.read_csv(a.bins_tsv, sep="\t").drop_duplicates("bin_name")
    bins = bins[["bin_name", "chr", "center", "start_expanded", "end_expanded"]]
    bins = bins[bins["bin_name"].astype(str).str.startswith("NEG_") == False]
    dp = dp.merge(bins, on="bin_name", how="inner")

    cts = sorted(d["celltype"].unique())
    atac = {}
    for ct in cts:
        h = {c: pyBigWig.open(L1.format(brain=a.brain, cond=c, ct=ct)) for c in ("MC", "MW")}
        atac[ct] = h

    rows = []
    for ct in cts:
        h = atac[ct]
        for mod in ("5mc", "5hmc"):
            sub = dp[(dp["celltype"] == ct) & (dp["mod"] == mod)]
            dmc = np.array([h["MC"].stats(c, int(s), int(e), type="mean")
                            for c, s, e in zip(sub["chr"], sub["start_expanded"], sub["end_expanded"])],
                           float)
            dmw = np.array([h["MW"].stats(c, int(s), int(e), type="mean")
                            for c, s, e in zip(sub["chr"], sub["start_expanded"], sub["end_expanded"])],
                           float)
            d_atac = np.asarray(dmc, float).reshape(-1) - np.asarray(dmw, float).reshape(-1)
            d_pred = np.asarray(sub["dpred"].to_numpy(), float).reshape(-1)
            ok = np.isfinite(d_atac) & np.isfinite(d_pred)
            r, p = pearsonr(d_pred[ok], d_atac[ok])
            rows.append({"celltype": ct, "mod": mod, "n_bins": int(ok.sum()),
                         "r_dpred_dATAC": float(r), "p": float(p),
                         "mean_abs_dpred": float(np.abs(d_pred)[ok].mean()),
                         "mean_abs_dATAC": float(np.abs(d_atac)[ok].mean()),
                         "sd_dATAC": float(d_atac[ok].std(ddof=1)),
                         "mean_dATAC": float(d_atac[ok].mean())})
    for ct in cts:
        atac[ct]["MC"].close()
        atac[ct]["MW"].close()
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

    # cell-type consistency of the per-bin delta_pred
    mat = {}
    for mod in ("5mc", "5hmc"):
        wide = dp[dp["mod"] == mod].pivot_table(index="bin_name", columns="celltype", values="dpred")
        wide = wide.dropna()
        cm = wide.corr(method="pearson")
        mat[mod] = cm
        off = cm.to_numpy()[np.triu_indices(len(cts), 1)]
        print(f"\n[{mod}] consistency: mean off-diagonal r = {off.mean():+.3f} "
              f"(range {off.min():+.3f} .. {off.max():+.3f})", flush=True)
        print(cm.round(2).to_string(), flush=True)

    payload = {"per_celltype": rows,
               "consistency_matrix": {m: {c: {c2: float(v) for c2, v in row.items()}
                                          for c, row in mat[m].iterrows()} for m in mat},
               "consistency_offdiag_mean": {
                   m: float(mat[m].to_numpy()[np.triu_indices(len(cts), 1)].mean()) for m in mat},
               "n_bins": int(dp["bin_name"].nunique())}
    Path(a.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[out] {a.out}", flush=True)


if __name__ == "__main__":
    main()
