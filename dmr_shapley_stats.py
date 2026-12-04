"""p-values for per-DMR modality Shapley.

Two independent nulls per (brain, head, player):

1. within-DMR CpG bootstrap  -- z = phi / (sd / sqrt(n_cpg)), normal tail.
2. empirical null from the matched control segments scored in the same forward
   pass (dmr_shapley_control_<head>.csv) -- p = (# |ctrl phi| >= |phi| + 1) / (N + 1).

Both are BH-FDR corrected across DMRs, per player.  Output long table
dmr_shapley_stats_<head>.csv plus a one-line summary per player.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats


def bh(p):
    p = np.asarray(p, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="dir with dmr_shapley_<head>.csv")
    ap.add_argument("--head", required=True)
    ap.add_argument("--min-cpg", type=int, default=3)
    ap.add_argument("--players", default=None)
    a = ap.parse_args()

    d = pd.read_csv(os.path.join(a.dir, f"dmr_shapley_{a.head}.csv"))
    cpath = os.path.join(a.dir, f"dmr_shapley_control_{a.head}.csv")
    ctrl = pd.read_csv(cpath) if os.path.exists(cpath) else pd.DataFrame()
    players = a.players.split(",") if a.players else \
        [c[4:] for c in d.columns if c.startswith("phi_")]

    d = d[d.n_cpg >= a.min_cpg].reset_index(drop=True)
    rows, summary = [], []
    for pl in players:
        phi = d[f"phi_{pl}"].values.astype(float)
        sd = d[f"sd_{pl}"].values.astype(float)
        n = d["n_cpg"].values.astype(float)
        se = sd / np.sqrt(np.maximum(n, 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = phi / se
        p_boot = 2 * stats.norm.sf(np.abs(z))
        p_boot = np.where(np.isfinite(p_boot), p_boot, 1.0)
        q_boot = bh(p_boot)

        if len(ctrl) and f"phi_{pl}" in ctrl.columns:
            cn = ctrl["n_cpg"].values >= a.min_cpg
            cvals = np.abs(ctrl.loc[cn, f"phi_{pl}"].values.astype(float))
            cvals = cvals[np.isfinite(cvals)]
            if cvals.size >= 10:
                s = np.sort(cvals)
                p_emp = (cvals.size - np.searchsorted(s, np.abs(phi), side="left") + 1) / (cvals.size + 1)
            else:
                p_emp = np.full(phi.shape, np.nan)
        else:
            p_emp = np.full(phi.shape, np.nan)
        q_emp = bh(p_emp) if np.isfinite(p_emp).all() else np.full(phi.shape, np.nan)

        for i in range(len(d)):
            rows.append({"dmr": d["dmr"].iloc[i], "chr": d["chr"].iloc[i],
                         "center": int(d["center"].iloc[i]), "n_cpg": int(n[i]),
                         "player": pl, "phi": phi[i], "sd": sd[i], "z": z[i],
                         "p_boot": p_boot[i], "q_boot": q_boot[i],
                         "p_emp": p_emp[i], "q_emp": q_emp[i]})
        summary.append({"head": a.head, "player": pl, "n_dmr": len(d),
                        "mean_phi": float(np.nanmean(phi)),
                        "mean_abs_phi": float(np.nanmean(np.abs(phi))),
                        "q_boot_lt05": float(np.nanmean(q_boot < 0.05)),
                        "q_emp_lt05": float(np.nanmean(q_emp < 0.05))
                        if np.isfinite(q_emp).any() else np.nan,
                        "n_ctrl": int(len(ctrl))})

    out = pd.DataFrame(rows)
    path = os.path.join(a.dir, f"dmr_shapley_stats_{a.head}.csv")
    out.to_csv(path, index=False)
    summ = pd.DataFrame(summary)
    spath = os.path.join(a.dir, f"dmr_shapley_stats_summary_{a.head}.csv")
    summ.to_csv(spath, index=False)
    print(summ.to_string(index=False))
    print(f"[stats] wrote {len(out)} rows -> {path}")


if __name__ == "__main__":
    main()
