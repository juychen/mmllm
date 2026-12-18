"""Coverage/candidate definition variants on the 6-unit cache (measured data only)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/junyichen/code/mmllm")
import g6_data as G

CACHE = Path("/tmp/g6_cache")
BRAINS, CONDS, UNITS = G.BRAINS, G.CONDS, G.UNITS
LABELS = tuple(f"{b}_{d}" for b in BRAINS for d in ("high", "low"))


def classify3(v, tol=1e-9):
    v = np.asarray(v, float)
    if np.ptp(v) <= 3 + tol:
        return "stable"
    for i, b in enumerate(BRAINS):
        other = np.delete(v, i)
        if np.ptp(other) <= 5 + tol:
            if v[i] - other.max() >= 10 - tol:
                return b + "_high"
            if other.min() - v[i] >= 10 - tol:
                return b + "_low"
    return "other"


def main():
    e = pd.read_csv(CACHE / "bins.tsv", sep="\t")
    e = e[e.added].reset_index(drop=True)
    d = np.load(CACHE / "counts18.npz", allow_pickle=True)
    pos, counts, samples = d["pos"], d["counts"], [str(s) for s in d["samples"]]
    gv = np.load(CACHE / "group_values.npz")
    member_idx = {uk: [samples.index(s) for s in G.MEMBERS[(uk.split("_")[0], uk.split("_")[1])]] for uk in (f"{b}_{c}" for b, c in UNITS)}
    marks = {"h": ("5hmC", 0), "m": ("5mC", 2)}

    def unit_booleans(mk, off, mode):
        valid = counts[:, :, off]
        out = {}
        for b, c in UNITS:
            uk = f"{b}_{c}"
            v = valid[:, member_idx[uk]]
            if mode == "all3":
                ok = (v >= 5).all(axis=1)
            elif mode == "ge1":
                ok = (v >= 5).any(axis=1)
            elif mode == "sum5":
                ok = v.sum(axis=1) >= 5
            elif mode == "sum15":
                ok = v.sum(axis=1) >= 15
            ok = ok & np.isfinite(gv[f"{uk}_{mk}"])
            out[uk] = ok
        return out

    def per_unit_vals(row, mk, off, mask):
        o, n = row.offset, row.n_ref
        mm = mask[o:o+n]
        valid = counts[:, :, off]
        vals = {}
        for b, c in UNITS:
            uk = f"{b}_{c}"
            vals[uk] = float(np.mean([100.0 * counts[o:o+n, j, off + 1][mm] / valid[o:o+n, j][mm] for j in member_idx[uk]]))
        return vals

    for mk, (name, off) in marks.items():
        print("=" * 25, name, "=" * 25)
        for mode in ("all3", "ge1", "sum5", "sum15"):
            ok = unit_booleans(mk, off, mode)
            common = np.ones(len(pos), bool)
            for v in ok.values():
                common &= v
            recs = []
            for row in e.itertuples():
                o, n = row.offset, row.n_ref
                n6 = int(common[o:o+n].sum())
                if n6 < 8:
                    continue
                vals = per_unit_vals(row, mk, off, common)
                lMW = classify3([vals[f"{b}_MW"] for b in BRAINS])
                lMC = classify3([vals[f"{b}_MC"] for b in BRAINS])
                recs.append(dict(chrom=row.chrom, start0=row.start0, n6=n6, lMW=lMW, lMC=lMC, **vals))
            df = pd.DataFrame(recs)
            if not len(df):
                print(f"[{mode}] none")
                continue
            cons = df[(df.lMW == df.lMC) & df.lMW.isin(LABELS)]
            print(f"[{mode}] bins n6>=8: {len(df)} | lMW {df.lMW.value_counts().to_dict()}")
            print(f"    lMC {df.lMC.value_counts().to_dict()}")
            print(f"    consistent labels: {cons.lMW.value_counts().to_dict()} | consistent stable: {int(((df.lMW=='stable')&(df.lMC=='stable')).sum())} | either label: {int((df.lMW.isin(LABELS)|df.lMC.isin(LABELS)).sum())} | mean n6 {df.n6.mean():.1f}")
            if mode == "all3":
                df.to_csv(CACHE / f"explore2_{mk}.tsv", sep="\t", index=False)
                print("    crosstab:\n", pd.crosstab(df.lMW, df.lMC).to_string())
                ex = df[(df.chrom == "chr8") & (df.start0 == 119634500)]
                print("    example chr8:119634500:", "not in set" if not len(ex) else {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ex.to_dict("records")[0].items()})
                print("    consistent candidates:\n", cons[["chrom", "start0", "n6", "lMW"]].sort_values(["lMW", "start0"]).to_string(index=False))
        # condition-wise (MW 9 animals / MC 9 animals)
        okall = unit_booleans(mk, off, "all3")
        for cond in ("MW", "MC"):
            cm = np.ones(len(pos), bool)
            for b in BRAINS:
                cm &= okall[f"{b}_{cond}"]
            recs = []
            for row in e.itertuples():
                o, n = row.offset, row.n_ref
                n9 = int(cm[o:o+n].sum())
                if n9 < 8:
                    continue
                vals = per_unit_vals(row, mk, off, cm)
                recs.append(dict(chrom=row.chrom, start0=row.start0, n9=n9, label=classify3([vals[f"{b}_{cond}"] for b in BRAINS]),
                                 n6_other=0))
            df = pd.DataFrame(recs)
            print(f"[{cond}9 only] bins n9>=8: {len(df)} | labels {df.label.value_counts().to_dict()}")
            if cond == "MW":
                mw = df[["chrom", "start0", "label"]].rename(columns={"label": "lMW"})
            else:
                mc = df[["chrom", "start0", "label"]].rename(columns={"label": "lMC"})
        both = mw.merge(mc, on=["chrom", "start0"])
        cons = both[(both.lMW == both.lMC) & both.lMW.isin(LABELS)]
        print(f"[MW9 & MC9] overlap bins: {len(both)} | consistent labels: {cons.lMW.value_counts().to_dict()} | consistent stable: {int(((both.lMW=='stable')&(both.lMC=='stable')).sum())} | either label: {int((both.lMW.isin(LABELS)|both.lMC.isin(LABELS)).sum())}")
        # strict effect distribution
        ok = unit_booleans(mk, off, "all3")
        common = np.ones(len(pos), bool)
        for v in ok.values():
            common &= v
        rows = []
        for row in e.itertuples():
            o, n = row.offset, row.n_ref
            mm = common[o:o+n]
            if int(mm.sum()) < 8:
                continue
            vals = per_unit_vals(row, mk, off, common)
            vMW = np.array([vals[f"{b}_MW"] for b in BRAINS])
            vMC = np.array([vals[f"{b}_MC"] for b in BRAINS])
            rows.append((np.ptp(vMW), np.ptp(vMC), max(vMW.max(), vMC.max()) - min(vMW.min(), vMC.min())))
        rows = np.array(rows)
        print("effect dist (all3 bins): MW-ptp q50/90/95/99:", np.round(np.quantile(rows[:, 0], [.5, .9, .95, .99]), 2),
              "MC-ptp:", np.round(np.quantile(rows[:, 1], [.5, .9, .95, .99]), 2),
              "range6 q90/95/99:", np.round(np.quantile(rows[:, 2], [.9, .95, .99]), 2))
        print("  bins MW-ptp>=10:", int((rows[:, 0] >= 10).sum()), "MC-ptp>=10:", int((rows[:, 1] >= 10).sum()), "range6>=10:", int((rows[:, 2] >= 10).sum()))


if __name__ == "__main__":
    main()
