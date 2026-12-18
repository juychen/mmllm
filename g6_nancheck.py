import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/junyichen/code/mmllm")
import g6_data as G
from g6_screen import classify, UNITS, region_stats

C = Path("/tmp/g6_cache")
b = pd.read_csv(C / "bins.tsv", sep="\t")
d = np.load(C / "counts18.npz", allow_pickle=True)
pos, counts = d["pos"], d["counts"]
samples = [str(s) for s in d["samples"]]
gv = np.load(C / "group_values.npz")
mem = {u: [samples.index(s) for s in G.MEMBERS[u]] for u in UNITS}
valid = counts[:, :, 0]
common = np.ones(len(pos), bool)
for u in UNITS:
    common &= (valid[:, mem[u]] >= 5).all(axis=1)
nanbins = []
rows = []
for r in b.itertuples(index=False):
    sl = slice(r.offset, r.offset + r.n_ref)
    if common[sl].sum() < 8:
        continue
    bad = []
    for mk in "hm":
        for u in UNITS:
            v = gv[f"{u[0]}_{u[1]}_{mk}"][sl][common[sl]]
            if not np.isfinite(v).all():
                bad.append((mk, f"{u[0]}_{u[1]}", int(np.isnan(v).sum()), int(common[sl].sum())))
    nanbins.extend([(r.chrom, r.start0)] + x for x in bad)
    v = {u: float(np.nanmean(gv[f"{u[0]}_{u[1]}_h"][sl][common[sl]])) for u in UNITS}
    v2 = {u: float(np.nanmean(gv[f"{u[0]}_{u[1]}_m"][sl][common[sl]])) for u in UNITS}
    rows.append(dict(chrom=r.chrom, start0=r.start0, lab_h=classify(v), lab_m=classify(v2)))
print("bins with nan group value:", sum(1 for x in nanbins if isinstance(x[0], str) and x[0].startswith("chr")))
print(nanbins[:8])
df = pd.DataFrame(rows)
print(df["lab_h"].value_counts(dropna=False).to_dict())
print(df["lab_m"].value_counts(dropna=False).to_dict())
# find the bin where PFC_low/other differs from earlier g6_rules count (54)
print(df[df.lab_h == "PFC_low"])
# bins where label with nanmean gives label but strict-nan classify differs
alt = []
for r in b.itertuples(index=False):
    sl = slice(r.offset, r.offset + r.n_ref)
    if common[sl].sum() < 8:
        continue
    for mk in "hm":
        v = {u: float(np.mean(gv[f"{u[0]}_{u[1]}_{mk}"][sl][common[sl]])) for u in UNITS}
        vn = {u: float(np.nanmean(gv[f"{u[0]}_{u[1]}_{mk}"][sl][common[sl]])) for u in UNITS}
        if classify(v) != classify(vn):
            alt.append((r.chrom, r.start0, mk, classify(v), classify(vn)))
print("nanmean diff:", alt)
