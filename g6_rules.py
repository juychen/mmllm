"""Quick candidate-rule counts (both-conditions other-spread variants)."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "/home/junyichen/code/mmllm")
import g6_data as G
C = __import__("pathlib").Path("/tmp/g6_cache")
BRAINS = G.BRAINS
e = pd.read_csv(C / "bins.tsv", sep="\t"); e = e[e.added].reset_index(drop=True)
d = np.load(C / "counts18.npz", allow_pickle=True); pos, counts, samples = d["pos"], d["counts"], [str(s) for s in d["samples"]]
gv = np.load(C / "group_values.npz")
mi = {f"{b}_{c}": [samples.index(s) for s in G.MEMBERS[(b, c)]] for b, c in G.UNITS}
for mk, (name, off) in (("h", ("5hmC", 0)), ("m", ("5mC", 2))):
    valid = counts[:, :, off]
    ok = {f"{b}_{c}": (valid[:, mi[f"{b}_{c}"]] >= 5).all(axis=1) & np.isfinite(gv[f"{b}_{c}_{mk}"]) for b, c in G.UNITS}
    common = np.ones(len(pos), bool)
    for v in ok.values(): common &= v
    rows = []
    for row in e.itertuples():
        o, n = row.offset, row.n_ref
        mm = common[o:o+n]
        if int(mm.sum()) < 8: continue
        v = {f"{b}_{c}": float(np.mean([100.0 * counts[o:o+n, j, off + 1][mm] / valid[o:o+n, j][mm] for j in mi[f"{b}_{c}"]])) for b, c in G.UNITS}
        rows.append(dict(chrom=row.chrom, start0=row.start0, n6=int(mm.sum()), **v))
    df = pd.DataFrame(rows)
    for D in (5, 7, 10):
        for O in (4, 5):
            cnt = {}
            for b in BRAINS:
                oth = [x for x in BRAINS if x != b]
                dMW = df[f"{b}_MW"] - df[[f"{x}_MW" for x in oth]].mean(axis=1)
                dMC = df[f"{b}_MC"] - df[[f"{x}_MC" for x in oth]].mean(axis=1)
                s = np.sign(dMW) == np.sign(dMC)
                spreadMW = df[[f"{x}_MW" for x in oth]].max(axis=1) - df[[f"{x}_MW" for x in oth]].min(axis=1)
                spreadMC = df[[f"{x}_MC" for x in oth]].max(axis=1) - df[[f"{x}_MC" for x in oth]].min(axis=1)
                both = s & (np.abs(dMW) >= D) & (np.abs(dMC) >= D) & (spreadMW <= O) & (spreadMC <= O)
                cnt[b + ("_high" if True else "")] = int((both & (dMW > 0)).sum())
                cnt[b + "_low"] = int((both & (dMW < 0)).sum())
            tot = sum(cnt.values())
            print(f"{name} D={D} O={O} other<=O both conds: total {tot} {cnt}")
        # strict label same both D,O=5
        import itertools
    print()
