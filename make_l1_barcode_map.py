#!/usr/bin/env python
"""Build per-(REGION, COND, L1) barcode lists from the snRNA L2 barcode CSVs.

Sources
-------
barcode CSVs : /data2st2/junyi/output/sn0615/sample_barcodes/{sample}/{REGION}_{L2}_barcodes.csv
L2 -> L1 map : /data2st1/junyi/output/atac1112/3REGIONS_5mc_new.h5ads  (obs celltype.L2 / celltype.L1_ct)
truth counts : /data2st1/junyi/output/atac1112/tracks_snapatac/manifest.tsv  (per sample/L1 cell numbers)

Outputs (--outdir, default /data2st2/junyi/output/sn0615/l1_barcodes)
---------------------------------------------------------------------
{REGION}_{COND}_{L1}.txt   plain barcode list (16nt-1), union over the mice of that group
summary.tsv                region cond L1 n_unique n_by_sample
sample_map.tsv             sample_dir  region cond  rg_sm  matched_by
check_vs_atac.tsv          region cond L1  n_barcode  n_atac_manifest  diff
"""
import argparse
import collections
import glob
import os
import re
import subprocess

L1_ORDER = ["Glut", "GABA", "Astrocyte", "Microglia", "Oligo", "OPC",
            "Vascular", "Epen", "Immune"]

# fallback rules when an L2 name is not in the h5ad table
FALLBACK = [
    ("Glut", ["Glut"]),
    ("GABA", ["GABA"]),
    ("Astrocyte", ["Astrocyte"]),
    ("Microglia", ["Microglia", "Macrophage"]),
    ("OPC", ["OPC"]),
    ("Oligo", ["MOL", "MFOL", "NFOL", "COP", "Oligo"]),
    ("Vascular", ["Endothelial", "Pericyte", "VLMC", "Arachnoid", "VSMC", "Vascular"]),
    ("Epen", ["Ependymal", "Tanycyte", "Hypendymal", "Choroid"]),
    ("Immune", ["Lymphocyte", "Immune"]),
]


def load_l2_to_l1(h5ads):
    """Exact L2 -> L1 mapping as used for the ATAC L1 tracks."""
    import h5py
    import numpy as np
    with h5py.File(h5ads, "r") as f:
        def cats(g):
            c = f[f"obs/{g}/categories"][:]
            return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in c])

        l1c, l2c = cats("celltype.L1_ct"), cats("celltype.L2")
        l1 = f["obs/celltype.L1_ct/codes"][:]
        l2 = f["obs/celltype.L2/codes"][:]
    tab = collections.defaultdict(collections.Counter)
    for a, b in zip(l2, l1):
        if a >= 0 and b >= 0:
            tab[l2c[a]][l1c[b]] += 1
    return {k: v.most_common(1)[0][0] for k, v in tab.items()}, tab


def norm_l2(name):
    """strip repeated region prefix and unify -/_ so CSV names meet h5ad names."""
    parts = name.split("_")
    for reg in ("AMY", "HPF", "HIP", "PFC"):
        if parts and parts[0] == reg:
            parts = parts[1:]
            if parts and parts[0] == reg:
                parts = parts[1:]
            break
    return "_".join(parts)


def l2_to_l1(name, table):
    n = norm_l2(name)
    if n in table:
        return table[n], "h5ad"
    n2 = n.replace("_", "-")
    if n2 in table:
        return table[n2], "h5ad-dash"
    for l1, keys in FALLBACK:
        if any(k in n for k in keys):
            return l1, "rule"
    return None, "unmapped"


def sample_region_cond(sample):
    region = sample.split("_")[1]
    cond = "MC" if "MC" in sample.split("_")[0] else "MW"
    return region, cond


def rg_samples(bam):
    """distinct RG SM values of a merged BAM (header only, cheap)."""
    out = subprocess.run(["samtools", "view", "-H", bam], capture_output=True, text=True)
    sms = set()
    for ln in out.stdout.splitlines():
        if ln.startswith("@RG"):
            m = re.search(r"\tSM:([^\t]+)", ln)
            if m:
                sms.add(m.group(1))
    return sms


def match_sample(sample_dir, sms):
    """match a barcode-CSV sample dir to the RG SM it was merged under."""
    parts = sample_dir.split("_")
    tok, batch = parts[0], parts[-1]
    hit = [s for s in sms if tok in s]
    if len(hit) == 1:
        return hit[0], "token"
    hit2 = [s for s in hit if batch in s]
    if len(hit2) == 1:
        return hit2[0], "token+batch"
    hit3 = [s for s in sms if batch in s]
    if len(hit3) == 1:
        return hit3[0], "batch"
    return None, "unmatched"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--barcode-dir", default="/data2st2/junyi/output/sn0615/sample_barcodes")
    ap.add_argument("--h5ads", default="/data2st1/junyi/output/atac1112/3REGIONS_5mc_new.h5ads")
    ap.add_argument("--bulk-dir", default="/data2st2/junyi/output/sn0615")
    ap.add_argument("--atac-manifest", default="/data2st1/junyi/output/atac1112/tracks_snapatac/manifest.tsv")
    ap.add_argument("--outdir", default="/data2st2/junyi/output/sn0615/l1_barcodes")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    table, tab = load_l2_to_l1(args.h5ads)
    print(f"[l2->l1] {len(table)} L2 categories from {os.path.basename(args.h5ads)}")

    dirs = sorted(d for d in glob.glob(os.path.join(args.barcode_dir, "*")) if os.path.isdir(d))
    print(f"[barcodes] {len(dirs)} sample dirs")

    # group -> L1 -> set(barcodes);  group -> sample -> L1 -> count
    pool = collections.defaultdict(lambda: collections.defaultdict(set))
    per_sample = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    maps, unmapped = [], collections.Counter()

    for d in dirs:
        sample = os.path.basename(d)
        region, cond = sample_region_cond(sample)
        g = f"{region}_{cond}"
        for csv in sorted(glob.glob(os.path.join(d, "*_barcodes.csv"))):
            l2name = os.path.basename(csv)[: -len("_barcodes.csv")]
            l1, how = l2_to_l1(l2name, table)
            if l1 is None:
                unmapped[l2name] += 1
                continue
            with open(csv) as fh:
                bcs = [ln.strip() for ln in fh if ln.strip()]
            pool[g][l1].update(bcs)
            per_sample[g][sample][l1] += len(bcs)

    # ---- sample dir -> RG SM, verified against the merged BAM headers ----
    bams = {}
    for g in sorted(pool):
        region, cond = g.split("_")
        p = os.path.join(args.bulk_dir, f"BULK_{region}", f"{region}_{cond}.bam")
        bams[g] = p
    with open(os.path.join(args.outdir, "sample_map.tsv"), "w") as fh:
        fh.write("group\tsample_dir\trg_sm\tmatched_by\tn_csv_barcodes\n")
        for g in sorted(bams):
            sms = rg_samples(bams[g]) if os.path.exists(bams[g]) else set()
            for sample in sorted(per_sample[g]):
                sm, how = match_sample(sample, sms)
                n = sum(per_sample[g][sample].values())
                maps.append((g, sample, sm, how))
                fh.write(f"{g}\t{sample}\t{sm}\t{how}\t{n}\n")
                print(f"[map] {g:7s} {sample:24s} -> {sm}  ({how})")
            missing = sms - {m[2] for m in maps if m[0] == g}
            if missing:
                print(f"[warn] {g}: RG SM without barcode dir: {sorted(missing)}")

    # ---- write union barcode lists ----
    rows = []
    for g in sorted(pool):
        region, cond = g.split("_")
        for l1 in L1_ORDER:
            bcs = pool[g].get(l1, set())
            if not bcs:
                print(f"[skip] {g} {l1}: 0 barcodes")
                continue
            out = os.path.join(args.outdir, f"{region}_{cond}_{l1}.txt")
            with open(out, "w") as fh:
                fh.write("\n".join(sorted(bcs)) + "\n")
            per = ",".join(f"{s}:{per_sample[g][s][l1]}" for s in sorted(per_sample[g]) if per_sample[g][s][l1])
            rows.append((g, l1, len(bcs), per))
            print(f"[write] {region}_{cond}_{l1}.txt  {len(bcs)} barcodes")
    with open(os.path.join(args.outdir, "summary.tsv"), "w") as fh:
        fh.write("group\tL1\tn_unique_barcodes\tn_by_sample\n")
        for g, l1, n, per in rows:
            fh.write(f"{g}\t{l1}\t{n}\t{per}\n")

    # ---- compare with the ATAC L1 manifest (same labels, per sample) ----
    if os.path.exists(args.atac_manifest):
        atac = {}
        with open(args.atac_manifest) as fh:
            hdr = fh.readline()
            for ln in fh:
                f = ln.rstrip("\n").split("\t")
                if len(f) >= 3 and f[0] == "sample_l1":
                    # group like AMY_MC_Glut
                    parts = f[1].split("_")
                    g, l1 = "_".join(parts[:2]), parts[2]
                    atac.setdefault((g, l1), 0)
                    atac[(g, l1)] += int(f[2])
        with open(os.path.join(args.outdir, "check_vs_atac.tsv"), "w") as fh:
            fh.write("group\tL1\tn_barcode\tn_atac_manifest\tdiff\n")
            for g, l1, n, per in rows:
                a = atac.get((g, l1))
                fh.write(f"{g}\t{l1}\t{n}\t{a}\t{'' if a is None else n - a}\n")
        print("[check] wrote check_vs_atac.tsv")

    if unmapped:
        print(f"[warn] unmapped L2 names ({len(unmapped)}): {dict(unmapped)}")


if __name__ == "__main__":
    main()
