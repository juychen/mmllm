"""Candidate definitions at multiple thresholds on common-6 sites."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/junyichen/code/mmllm")
import g6_data as G

CACHE = Path("/tmp/g6_cache")
BRAINS = G.BRAINS
UNITS = G.UNITS
LABELS = tuple(f"{b}_{d}" for b in BRAINS for d in ("high", "low"))


def classify3(v, stable_tol=3.0, diff_tol=10.0, other_tol=5.0):
    v = np.asarray(v, float)
    if np.ptp(v) <= stable_tol + 1e-9:
        return "stable"
    for i, b in enumerate(BRAINS):
        other = np.delete(v, i)
        if np.ptp(other) <= other_tol + 1e-9:
            if v[i] - other.max() >= diff_tol - 1e-9:
                return b + "_high"
            if other.min() - v[i] >= diff_tol - 1e-9:
                return b + "_low"
    return "other"


def main():
    e = pd.read_csv(CACHE / "bins.tsv", sep="\t")
    e = e[e.added].reset_index(drop=True)
    d = np.load(CACHE / "counts18.npz", allow_pickle=True)
    pos, counts, samples = d["pos"], d["counts"], [str(s) for s in d["samples"]]
    gv = np.load(CACHE / "group_values.npz")
    member_idx = {f"{b}_{c}": [samples.index(s) for s in G.MEMBERS[(b, c)]] for b, c in UNITS}

    def unit_vals(mk, off, mask_global):
        valid = counts[:, :, off]
        v = {}
        for b, c in UNITS:
            uk = f"{b}_{c}"
            v[uk] = np.array([np.mean([100.0 * counts[o:o+n, j, off + 1][mask_global[o:o+n]] / valid[o:o+n, j][mask_global[o:o+n]]
                                       for j in member_idx[uk]]) for o, n in zip(e.offset, e.n_ref)]) if False else None
        return v

    for mk, (name, off) in (("h", ("5hmC", 0)), ("m", ("5mC", 2))):
        print("=" * 25, name, "=" * 25)
        ok = {}
        valid = counts[:, :, off]
        for b, c in UNITS:
            uk = f"{b}_{c}"
            ok[uk] = (valid[:, member_idx[uk]] >= 5).all(axis=1) & np.isfinite(gv[f"{uk}_{mk}"])
        common = np.ones(len(pos), bool)
        for vv in ok.values():
            common &= vv
        recs = []
        for row in e.itertuples():
            o, n = row.offset, row.n_ref
            mm = common[o:o+n]
            n6 = int(mm.sum())
            if n6 < 8:
                continue
            vals = {}
            for b, c in UNITS:
                uk = f"{b}_{c}"
                vals[uk] = float(np.mean([100.0 * counts[o:o+n, j, off + 1][mm] / valid[o:o+n, j][mm] for j in member_idx[uk]]))
            recs.append(dict(chrom=row.chrom, start0=row.start0, n6=n6, **vals))
        df = pd.DataFrame(recs)
        print("bins n6>=8:", len(df))
        vMW = df[[f"{b}_MW" for b in BRAINS]].to_numpy()
        vMC = df[[f"{b}_MC" for b in BRAINS]].to_numpy()
        vMean = df[[f"{b}_{c}" for b in BRAINS for c in ("MW", "MC")]].to_numpy().reshape(-1, 3, 2).mean(axis=2)
        for D in (5, 6, 7, 8, 10):
            for O in (5,):
                lMW = np.array([classify3(v, diff_tol=D, other_tol=O) for v in vMW])
                lMC = np.array([classify3(v, diff_tol=D, other_tol=O) for v in vMC])
                lMn = np.array([classify3(v, diff_tol=D, other_tol=O) for v in vMean])
                print(f"D={D} O={O}: MW effect {int(np.isin(lMW, LABELS).sum())} | MC effect {int(np.isin(lMC, LABELS).sum())} | consistent {int(((lMW==lMC)&np.isin(lMW,LABELS)).sum())} | MW-only {int((np.isin(lMW,LABELS)&~np.isin(lMC,LABELS)).sum())} | mean-label effect {int(np.isin(lMn, LABELS).sum())} | both stable {int(((lMW=='stable')&(lMC=='stable')).sum())}")
        # consistent direction (same region & sign) with effect >=D in both, other-two spread <=O in at least one
        for D in (5, 7, 10):
            cand = []
            for i in range(len(df)):
                for j, b in enumerate(BRAINS):
                    oth = np.delete(vMW[i], j)
                    oth2 = np.delete(vMC[i], j)
                    dMW = vMW[i][j] - oth.mean()
                    dMC = vMC[i][j] - oth2.mean()
                    if np.sign(dMW) == np.sign(dMC) and min(abs(dMW), abs(dMC)) >= D and (np.ptp(oth) <= 5 or np.ptp(oth2) <= 5):
                        cand.append((b + ("_high" if dMW > 0 else "_low"), i))
            from collections import Counter
            print(f"consistent-direction D={D} (other spread<=5 in >=1 cond): {Counter(x[0] for x in cand)}")
        # MW-only candidates D=10 O=5 details at D=7/5 for 5mC
        D = 10 if name == "5hmC" else 5
        lMW = np.array([classify3(v, diff_tol=D, other_tol=5) for v in vMW])
        lMC = np.array([classify3(v, diff_tol=D, other_tol=5) for v in vMC])
        df["lMW"] = lMW
        df["lMC"] = lMC
        print(f"MW effect regions (D={D}):")
        print(df[np.isin(lMW, LABELS)][["chrom", "start0", "n6", "lMW", "lMC"]].sort_values(["lMW", "start0"]).to_string(index=False))
        if name == "5hmC":
            df.to_csv(CACHE / "explore3_h.tsv", sep="\t", index=False)
        else:
            df.to_csv(CACHE / "explore3_m.tsv", sep="\t", index=False)
        # example
        exrow = e[(e.chrom == "chr8") & (e.start0 == 119634500)]
        if len(exrow):
            row = exrow.iloc[0]
            o, n = row.offset, row.n_ref
            print("example bin: n_ref", row.n_ref, "n6", int(common[o:o+n].sum()))
            for c in ("MW", "MC"):
                print("  ", c, {b: round(float(gv[f"{b}_{c}_{mk}"][o:o+n].mean()), 2) for b in BRAINS},
                      "valid sites", int((valid[o:o+n, member_idx[f'{BRAINS[0]}_{c}']] >= 5).all(axis=1).sum()))


if __name__ == "__main__":
    main()
