import bisect, random

CRE = "/data2st1/junyi/generegion_vM23/cCRE_cpg.bed"
POOL = "deliverables/genomewide_2026-12-03/genomewide_pool.bed"
VBED = "output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-30_val_regions.bed"
TBED = "output/holdout_testchroms/cpg_test.bed"
OUT_HOLD = "deliverables/genomewide_2026-12-03/mix50_holdout.bed"
OUT_ALL = "deliverables/genomewide_2026-12-03/mix50_5050.bed"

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
print("val windows", len(val), "test windows", len(test), "holdout", len(hold))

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
random.seed(7)
sample = sorted(random.sample(keep, len(isl_tr)),
                key=lambda t: (t[0], t[1]))
print("outside sample", len(sample))

def dump(path, rows):
    with open(path, "w") as fh:
        for c, s, e in rows:
            fh.write(f"{c}\t{s}\t{e}\n")

dump(OUT_HOLD, hold)
perm = isl_tr + sample
random.shuffle(perm)
dump(OUT_ALL, perm)
print("mix total", len(perm), "island share", round(len(isl_tr) / len(perm), 3))
