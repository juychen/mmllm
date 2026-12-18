"""Island:outside = 75:25 replay bed, companion to build_mix25.py (25:75) and build_mix50.py (50:50).

The island train-eligible pool is only ~68.9k (all of cCRE_cpg minus the shared
holdout), so 75% cannot be reached at the 126,406 total used by the 25/50 arms.
Instead we use ALL available islands as the 75% side and shrink the total to
keep the ratio exact: total = round(n_island / 0.75), outside = total - n_island.
Same seed (7) and same holdout file as the other arms, so every arm's test bed
is identical (mix50_holdout.bed -> the runner splits it the same way).
"""
import bisect, random

CRE = "/data2st1/junyi/generegion_vM23/cCRE_cpg.bed"
POOL = "deliverables/genomewide_2026-12-03/genomewide_pool.bed"
VBED = "output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-30_val_regions.bed"
TBED = "output/holdout_testchroms/cpg_test.bed"
OUT_HOLD = "deliverables/genomewide_2026-12-03/mix50_holdout.bed"
OUT = "deliverables/genomewide_2026-12-03/mix75_7525.bed"

ISLAND_SHARE = 0.75

def read(path, dedup=True):
    rows = []
    for line in open(path):
        p = line.split("\t")
        if len(p) < 3:
            continue
        rows.append((p[0], int(p[1]), int(p[2])))
    if dedup:
        rows = sorted(set(rows))
    return rows

val = read(VBED)
test = read(TBED)
hold = sorted(set(val) | set(test))

hold_by_chr = {}
for c, s, e in hold:
    hold_by_chr.setdefault(c, []).append((s, e))
for c in hold_by_chr:
    hold_by_chr[c].sort()

def in_hold(c, s, e):
    iv = hold_by_chr.get(c, [])
    if not iv:
        return False
    i = bisect.bisect_right([x[0] for x in iv], s) - 1
    return i >= 0 and iv[i][1] > s

isl_tr = [r for r in read(CRE) if not in_hold(*r)]
print("island train-eligible", len(isl_tr))

merged = {}
for c, s, e in isl_tr:
    merged.setdefault(c, []).append((s, e))
for c in merged:
    merged[c].sort()
    out = []
    for s, e in merged[c]:
        if out and s <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    merged[c] = out

def hits_island(c, s, e):
    iv = merged.get(c)
    if not iv:
        return False
    i = bisect.bisect_right([x[0] for x in iv], e) - 1
    return i >= 0 and iv[i][1] > s

tiles = read(POOL, dedup=False)
keep = [t for t in tiles if not hits_island(*t)]
print("pool tiles", len(tiles), "non-island", len(keep))

n_island = len(isl_tr)
total = round(n_island / ISLAND_SHARE)
n_out = total - n_island

random.seed(7)
isl = sorted(isl_tr, key=lambda t: (t[0], t[1]))
out = sorted(random.sample(keep, n_out), key=lambda t: (t[0], t[1]))
rows = isl + out
random.shuffle(rows)

with open(OUT_HOLD, "w") as fh:
    for c, s, e in hold:
        fh.write(f"{c}\t{s}\t{e}\n")
with open(OUT, "w") as fh:
    for c, s, e in rows:
        fh.write(f"{c}\t{s}\t{e}\n")
print(f"island {n_island} + outside {n_out} = {len(rows)}  share {n_island/len(rows):.3f}")
