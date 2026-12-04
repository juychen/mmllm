#!/usr/bin/env python3
"""How much of the CpG-level methylation variance is between-group?

ANOVA-style decomposition on the CpG sites that are observed in all six groups:
  total var = between-group var (var of the 6 group means) + within-group var
Reported for the true tracks and for the predictions (own-ATAC condition).
"""
import argparse
import itertools

import numpy as np


def load_npz(path):
    import re
    z = np.load(path, allow_pickle=False)
    data = {}
    pat = re.compile(r"^g(\d+)_(.+?)_(win|pos|spacing|t5mc|p5mc|t5hmc|p5hmc)$")
    for k in z.files:
        m = pat.match(k)
        if not m:
            continue
        g, cond, field = int(m.group(1)), m.group(2), m.group(3)
        data.setdefault((g, cond), {})[field] = z[k]
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--cond", default="atac")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    data = load_npz(args.npz)
    groups = sorted({g for g, c in data if c == args.cond})
    res = {}
    for track in ("5mc", "5hmc"):
        keys, mats, pmats = None, [], []
        for g in groups:
            d = data[(g, args.cond)]
            k = d["win"].astype(np.int64) * 100000 + d["pos"]
            t, p = d[f"t{track}"], d[f"p{track}"]
            ok = np.isfinite(t) & np.isfinite(p)
            k, t, p = k[ok], t[ok], p[ok]
            order = np.argsort(k, kind="stable")
            k, t, p = k[order], t[order], p[order]
            uk, idx = np.unique(k, return_index=True)
            keys = uk if keys is None else keys
            mats.append((uk, t[idx]))
            pmats.append((uk, p[idx]))
        # common keys across groups
        common = keys
        for uk, _ in mats:
            common = np.intersect1d(common, uk, assume_unique=True)
        T = np.stack([t[np.searchsorted(uk, common)] for uk, t in mats])
        P = np.stack([p[np.searchsorted(uk, common)] for uk, p in pmats])
        total_var = T.var()
        site_mean = T.mean(axis=0)
        vsite = float(site_mean.var())                 # shared landscape across CpGs
        vgroup = float((T - site_mean).var())          # cell-type/group-specific part
        res[track] = {
            "n_cpg": int(common.size),
            "sd_true": float(np.sqrt(total_var)),
            "sd_pred": float(P.std()),
            "var_frac_shared_site_true": vsite / total_var,
            "var_frac_group_true": vgroup / total_var,
            "sd_group_specific_true": float(np.sqrt(vgroup)),
            "sd_group_specific_pred": float(np.sqrt((P - P.mean(axis=0)).var())),
            "group_specific_pearson": float(np.corrcoef(
                (T - T.mean(axis=0)).ravel(), (P - P.mean(axis=0)).ravel())[0, 1]),
            "pred_true_groupmean_pearson": float(
                np.corrcoef(P.mean(axis=0), T.mean(axis=0))[0, 1]),
        }
        # per-group-pair: sd of true delta and sd of pred delta
        rows = []
        for a, b in itertools.combinations(range(len(groups)), 2):
            dt = T[b] - T[a]
            dp = P[b] - P[a]
            rows.append({"pair": f"{groups[a]}-{groups[b]}",
                         "sd_true_delta": float(dt.std()),
                         "sd_pred_delta": float(dp.std()),
                         "sd_ratio": float(dp.std() / max(dt.std(), 1e-9))})
        res[track]["pairs"] = rows
    import json
    summ = {k: {kk: (float(vv) if not isinstance(vv, str) else vv)
                for kk, vv in v.items() if kk != "pairs"} for k, v in res.items()}
    print(json.dumps(summ, indent=1))
    for track, v in res.items():
        print(f"\n{track} per-pair sd(true delta) / sd(pred delta):")
        for r in v["pairs"]:
            print(f"  {r['pair']:12s} true {r['sd_true_delta']:6.2f}  pred {r['sd_pred_delta']:6.2f}  ratio {r['sd_ratio']:.3f}")
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
