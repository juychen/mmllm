"""Extra views: label breakdown, closer-with-CI, representative/example rows."""
from pathlib import Path
import numpy as np
import pandas as pd

import g6_metrics as M

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
BRAINS = M.BRAINS


def label_breakdown(r):
    rows = []
    arms = ["A", "C", "D", "E", "F", "swap_ATAC_r1", "swap_other_r1", "swap_both_r1",
            "NAIVE_copy_other", "MAJORITY_rule"]
    for mk in ("5hmC", "5mC"):
        t = r[(r.mark == mk) & (r.pilot == "candidate")].copy()
        t["lsign"] = [M.label_parts(l)[1] for l in t.label]
        t["lbrain"] = [M.label_parts(l)[0] for l in t.label]
        for arm in arms:
            a = t
            lab = a[a.brain == a.lbrain]
            for lb, g in lab.groupby("label"):
                rows.append(dict(mark=mk, arm=arm, label=lb, n_units=len(g),
                                 dir_acc=float(np.mean(np.sign(g[arm] - g["obs"]) == 0) * 0 + np.mean(np.sign(g["dP"]) * g.lsign > 0)) if False else np.nan))
        # simpler: compute with long table
    return pd.DataFrame(rows)


def main():
    r = M.load()
    r["dP"] = np.nan
    # use long table for dP/dY per arm
    long = M.long_table(r)
    long.to_pickle(ROOT / "long.pkl")
    cand = long[(long.pilot == "candidate") & (long.arm != "A")].copy()
    cand["lsign"] = [M.label_parts(l)[1] for l in cand.label]
    cand["lbrain"] = [M.label_parts(l)[0] for l in cand.label]
    arms = ["E", "F", "swap_ATAC_r1", "swap_other_r1", "swap_both_r1", "NAIVE_copy_other", "MAJORITY_rule"]
    print("=== per-label dir_acc (labeled units) and pattern/top per label ===")
    rows = []
    for mk in ("5hmC", "5mC"):
        for arm in arms:
            a = cand[(cand.mark == mk) & (cand.arm == arm)]
            labidx = a[a.brain == a.lbrain]
            for lb in sorted(a.label.unique()):
                g = labidx[labidx.label == lb]
                if len(g) == 0:
                    continue
                rows.append(dict(mark=mk, arm=arm, label=lb, n=len(g),
                                 dir_acc=float(np.mean(np.sign(g.dP) * g.lsign > 0)),
                                 mean_dP=float(np.mean(g.dP)), mean_dY=float(np.mean(g.dY)),
                                 abs_err=float(np.mean(np.abs(g.dP - g.dY)))))
    lb = pd.DataFrame(rows)
    lb.to_csv(ROOT / "label_breakdown.tsv", sep="\t", index=False, float_format="%.4f")
    for mk in ("5hmC", "5mC"):
        print("\n---", mk, "dir_acc by label ---")
        print(lb[lb.mark == mk].pivot_table(index="label", columns="arm", values="dir_acc").round(3).to_string())
        print("n units per label:", lb[(lb.mark == mk) & (lb.arm == "E")][["label", "n"]].to_dict("records"))

    # closer with bootstrap CI on candidate windows (closer = matched E closer to observed than arm)
    print("\n=== matched-closer fractions (candidate, per window x unit) with 95% window bootstrap CI ===")
    E = long[(long.pilot == "candidate") & (long.arm == "E")].set_index(["mark", "chrom", "start0", "unit"])
    out = []
    rng = np.random.default_rng(20261216)
    for mk in ("5hmC", "5mC"):
        for arm in ["A", "C", "D", "F", "swap_ATAC_r1", "swap_ATAC_r2", "swap_other_r1", "swap_other_r2",
                    "swap_both_r1", "swap_both_r2", "swap_ATAC_cond", "swap_other_cond"]:
            A = long[(long.pilot == "candidate") & (long.mark == mk) & (long.arm == arm)]
            if A.empty:
                continue
            A = A.set_index(["mark", "chrom", "start0", "unit"])
            idx = E.index.intersection(A.index)
            e = E.loc[idx]
            a = A.loc[idx]
            closer = (np.abs(e["P"] - e["Y"]) < np.abs(a["P"] - a["Y"])).to_numpy()
            lbrain = np.array([M.label_parts(l)[0] for l in e["label"]])
            labmask = lbrain == np.array([u.split("_")[0] for u in e.index.get_level_values("unit")])
            tmp = pd.DataFrame({"chrom": e.index.get_level_values("chrom"), "start0": e.index.get_level_values("start0"),
                                "closer": closer.astype(float),
                                "lab": np.where(labmask, closer.astype(float), np.nan)})
            win = tmp.groupby(["chrom", "start0"]).agg(closer=("closer", "mean"), lab=("lab", "mean"))
            n = len(win)
            bs = np.array([win.sample(n, replace=True, random_state=int(rng.integers(1e9))).mean().to_numpy() for _ in range(2000)])
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            out.append(dict(mark=mk, arm=arm, n_windows=n, closer=float(win.closer.mean()),
                            closer_lo=float(lo[0]), closer_hi=float(hi[0]),
                            closer_labeled=float(win.lab.mean()), closer_labeled_lo=float(lo[1]), closer_labeled_hi=float(hi[1])))
    cl = pd.DataFrame(out)
    cl.to_csv(ROOT / "closer_ci.tsv", sep="\t", index=False, float_format="%.4f")
    for mk in ("5hmC", "5mC"):
        print("\n", mk)
        print(cl[cl.mark == mk][["arm", "n_windows", "closer", "closer_lo", "closer_hi", "closer_labeled", "closer_labeled_lo", "closer_labeled_hi"]].round(3).to_string(index=False))

    # representative / example values
    print("\n=== representative & example regions ===")
    sel = r[r.pilot.isin(["example"]) | r.representative]
    for mk in ("5hmC", "5mC"):
        for (chrom, s0), g in sel[sel.mark == mk].groupby(["chrom", "start0"]):
            g = g.sort_values(["cond", "brain"])
            print(f"\n[{mk}] {chrom}:{s0} pilot={g.pilot.iloc[0]} label={g.label.iloc[0]} n_cpg={g.n_cpg.iloc[0]}")
            for row in g.to_dict("records"):
                print(f"  {row['unit']}: obs={row['obs']:.2f} ctx={row['ctx']:.2f} E={row['E']:.2f} F={row['F']:.2f} C={row['C']:.2f} D={row['D']:.2f} swATAC={row['swap_ATAC_r1']:.2f} swOther={row['swap_other_r1']:.2f}")
    # mean obs vs E vs F for AMY_high candidates, by brain
    print("\n=== candidate AMY_high: mean obs/E/F across units by brain (5hmC & 5mC) ===")
    for mk in ("5hmC", "5mC"):
        t = r[(r.mark == mk) & (r.pilot == "candidate") & (r.label == "AMY_high")]
        if len(t) == 0:
            continue
        print(mk, "n_windows", t[["chrom", "start0"]].drop_duplicates().shape[0])
        print(t.groupby("unit")[["obs", "ctx", "E", "F", "C", "D", "A"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
