#!/usr/bin/env python
"""Convert per-L1 RNA coverage count blocks (.bin/.meta.tsv from rna_l1_coverage)
into genome-wide bigWigs, on the same numerical scale as the existing deeptools
bulk bigWigs.

counts are "reads overlapping each bin" (deeptools bamCoverage semantics), so the
scale factor k is calibrated by regressing the *sum over all L1* counts against
the existing bulk bigWig on a few sampled windows: value = count * k.

usage:
  rna_l1_bins_to_bw.py --prefix counts/AMY_MC --bulk /data2st1/junyi/output/sn0615/BULK_AMY/AMY_MC.bw \
      --out-dir /data2st1/junyi/output/rna1112/l1_tracks [--l1 Glut,GABA,...] [--threads 4]
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

L1_ALL = ["Glut", "GABA", "Astrocyte", "Microglia", "Oligo", "OPC", "Vascular", "Epen", "Immune"]


def read_meta(path):
    bin_size = None
    chroms = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("#"):
                parts = line.split("\t")
                if len(parts) > 1 and parts[1].strip().isdigit():
                    bin_size = int(parts[1])
                continue
            n, ln = line.split("\t")[:2]
            chroms.append((n, int(ln)))
    if bin_size is None:
        raise SystemExit(f"no bin size in {path}")
    return bin_size, chroms


def read_bins(path):
    """-> (dict chrom -> float64 counts array, set of complete chroms)

    a chromosome that is still being written by the coverage pass shows up as a
    truncated block; its counts are zero-padded and the chrom is reported as
    incomplete so callers can skip it.
    """
    out, complete = {}, set()
    with open(path, "rb") as f:
        while True:
            b = f.read(4)
            if len(b) < 4:
                break
            (nl,) = struct.unpack("<I", b)
            name = f.read(nl).decode()
            hdr = f.read(4)
            if len(hdr) < 4:
                break
            (nbin,) = struct.unpack("<I", hdr)
            buf = f.read(4 * nbin)
            if len(buf) % 4:
                buf = buf[: len(buf) - len(buf) % 4]
            arr = np.frombuffer(buf, dtype="<u4").astype(np.float64)
            if arr.size < nbin:
                arr = np.pad(arr, (0, nbin - arr.size))
            else:
                complete.add(name)
            out[name] = arr
    return out, complete


def calibrate(bin_size, chroms, sums, bulk_path, samples):
    """median(bulk / sum_counts) over sampled bins -> (k, diagnostics)"""
    import pyBigWig
    bw = pyBigWig.open(bulk_path)
    bwnames = set(bw.chroms())
    ratios, refs, cnts = [], [], []
    for chrom, clen in chroms:
        if chrom not in bwnames or chrom not in samples:
            continue
        nwin, width = samples[chrom]
        blen = bw.chroms()[chrom]
        for w in range(nwin):
            s = w * width * bin_size
            e = min(s + width * bin_size, clen, blen)
            if e <= s:
                continue
            v = np.nan_to_num(np.asarray(bw.values(chrom, s, e), dtype=np.float64))
            v = v[::bin_size][: (e - s) // bin_size]
            c = sums[chrom][s // bin_size: (s // bin_size) + v.size]
            m = (c > 0) & (v > 0)
            if m.sum() < 50:
                continue
            ratios.append(v[m] / c[m])
            refs.append(v[m])
            cnts.append(c[m])
    if not ratios:
        raise SystemExit("calibration failed: no overlapping non-zero bins")
    r = np.concatenate(ratios)
    ref = np.concatenate(refs)
    cnt = np.concatenate(cnts)
    k = float(np.median(r))
    cv = float(r.std() / r.mean())
    corr = float(np.corrcoef(ref, cnt)[0, 1])
    return k, {"n_bin": int(r.size), "median_ratio": k, "cv_ratio": cv,
               "corr_sumL1_vs_bulk": corr,
               "ref_mean": float(ref.mean()), "count_mean": float(cnt.mean())}


def write_bw(path, bin_size, chroms, per_l1, l1, scale, chrom_keep=None):
    import pyBigWig
    if os.path.exists(path):
        os.remove(path)
    bw = pyBigWig.open(path, "w")
    hdr = [(c, ln) for c, ln in chroms if chrom_keep is None or c in chrom_keep]
    bw.addHeader(hdr, maxZooms=0)
    step = 20_000_000  # bins per chunk when streaming a chromosome
    for chrom, clen in hdr:
        arr = per_l1[chrom] * scale
        n = arr.size
        pos = 0
        while pos < n:
            end = min(pos + step, n)
            seg = arr[pos:end]
            nz = np.flatnonzero(seg)
            if nz.size:
                starts = (pos + nz) * bin_size
                ends = starts + bin_size
                bw.addEntries([chrom] * nz.size, starts.astype("int64").tolist(),
                              ends=ends.astype("int64").tolist(),
                              values=seg[nz].astype("float32").tolist())
            pos = end
    bw.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--bulk", required=True, help="existing deeptools bulk bigWig for this group")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--l1", default=",".join(L1_ALL))
    ap.add_argument("--calib-windows", type=int, default=6)
    ap.add_argument("--calib-width-bp", type=int, default=3_000_000)
    ap.add_argument("--bin", type=int, default=25)
    ap.add_argument("--chroms", default="", help="comma list; default all in meta")
    ap.add_argument("--scale-json", default="", help="reuse a previously calibrated scale")
    args = ap.parse_args()

    l1s = [x for x in args.l1.split(",") if x]
    meta = args.prefix + ".meta.tsv"
    if os.path.exists(meta):
        bin_size, chroms = read_meta(meta)
    else:
        # meta.tsv is only written when a pass finishes; derive header from a .bin file
        bin_size = args.bin
        probe, _pc = read_bins(f"{args.prefix}.{l1s[0]}.bin")
        chroms = [(c, a.size * bin_size) for c, a in probe.items()]
        print(f"[warn] no meta.tsv; derived {len(chroms)} chroms from .bin (bin={bin_size})", flush=True)
    if args.chroms:
        keep = set(args.chroms.split(","))
        chroms = [(c, ln) for c, ln in chroms if c in keep]
    print(f"[info] bin={bin_size} chroms={len(chroms)} l1={l1s}", flush=True)

    per_l1 = {}
    for l1 in l1s:
        p = f"{args.prefix}.{l1}.bin"
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
        per_l1[l1], comp = read_bins(p)
        missing, incomplete = [], []
        for c, ln in chroms:
            nb = (ln + bin_size - 1) // bin_size
            if c not in per_l1[l1]:
                # chromosomes with no reads at all are never flushed by the C pass
                per_l1[l1][c] = np.zeros(nb, dtype=np.float64)
                missing.append(c)
            elif per_l1[l1][c].size < nb:
                per_l1[l1][c] = np.pad(per_l1[l1][c], (0, nb - per_l1[l1][c].size))
                incomplete.append(c)
        if missing:
            print(f"[info] {os.path.basename(p)}: {len(missing)} zero-read chroms -> zeros "
                  f"{sorted(missing)[:4]}", flush=True)
        if incomplete:
            print(f"[warn] {os.path.basename(p)}: zero-padded short chroms {sorted(incomplete)[:4]}", flush=True)

    sums = {c: sum(per_l1[l1][c] for l1 in l1s) for c, _ in chroms}

    if args.scale_json and os.path.exists(args.scale_json):
        with open(args.scale_json) as f:
            cal = json.load(f)
        scale = cal["scale"]
        print(f"[info] reused scale={scale:.6e}", flush=True)
    else:
        # sample windows spread over a few big chromosomes
        order = ["chr1", "chr4", "chr8", "chr11", "chr15", "chr19"]
        samples = {}
        for i, c in enumerate([x for x in order if any(x == cc for cc, _ in chroms)]):
            samples[c] = (max(1, args.calib_windows // 2), args.calib_width_bp // bin_size)
        scale, diag = calibrate(bin_size, chroms, sums, args.bulk, samples)
        cal = {"prefix": args.prefix, "bulk": args.bulk, "scale": scale, "bin": bin_size,
               "diag": diag}
        print(f"[info] calib {diag}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    for l1 in l1s:
        out = os.path.join(args.out_dir, f"{os.path.basename(args.prefix)}_{l1}_track.bw")
        write_bw(out, bin_size, chroms, per_l1[l1], l1, scale)
        sz = os.path.getsize(out) / 1e6
        print(f"[write] {out} {sz:.1f} MB", flush=True)

    cal.setdefault("outputs", {})[os.path.basename(args.prefix)] = args.out_dir
    with open(os.path.join(args.out_dir, f"{os.path.basename(args.prefix)}_scale.json"), "w") as f:
        json.dump(cal, f, indent=2)


if __name__ == "__main__":
    main()
