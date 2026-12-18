"""Per-window paired bootstrap CIs for the 6-unit three-brain experiment."""
from pathlib import Path
import numpy as np
import pandas as pd

import g6_metrics as M

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
BRAINS = M.BRAINS


def window_table(df):
    """One row per (mark, chrom, start0, arm) with window-level metrics."""
    rows = []
    for (mk, chrom, s0, arm), d in df.groupby(["mark", "chrom", "start0", "arm"], sort=False):
        if len(d) != 6:
            continue
        lab = d.label.iloc[0]
        lb, ls = M.label_parts(lab)
        d = d.set_index("brain") if False else d
        dd = d.copy()
        dd["lsign"] = [M.label_parts(x)[1] for x in dd.label]
        dd["lbrain"] = [M.label_parts(x)[0] for x in dd.label]
        labu = dd[dd.brain == dd.lbrain]
        r = dict(mark=mk, chrom=chrom, start0=int(s0), arm=arm, n=len(d), pilot=d.pilot.iloc[0])
        r["dmae"] = float(np.mean(np.abs(d.dP - d.dY)))
        r["dmae_label"] = float(np.mean(np.abs(labu.dP - labu.dY))) if len(labu) else np.nan
        degenerate = float(d.dP.abs().max()) < 1e-9
        if degenerate:
            r["r"] = np.nan
            r["r_label"] = np.nan
            r["dir_acc"] = np.nan
            r["dir_acc_all"] = np.nan
        else:
            r["r"] = float(np.corrcoef(d.dP, d.dY)[0, 1]) if d.dP.std() > 0 else np.nan
            r["r_label"] = float(np.corrcoef(labu.dP, labu.dY)[0, 1]) if len(labu) > 2 and labu.dP.std() > 0 else np.nan
            r["dir_acc"] = float(np.mean(np.sign(labu.dP) * labu.lsign > 0)) if len(labu) else np.nan
            r["dir_acc_all"] = float(np.mean(np.sign(d.dP) * np.sign(d.dY) > 0))
        r["amp_ratio"] = float(np.mean(np.abs(d.dP)) / np.mean(np.abs(d.dY))) if np.mean(np.abs(d.dY)) > 0 else np.nan
        pat, top, pair = [], [], []
        for c, w in dd.groupby("cond"):
            w = w.set_index("brain")
            ob = w["Y"].to_dict()
            pb = w["dP"].to_dict() if w["P"].isna().all() else w["P"].to_dict()
            pat.append((max(ob, key=ob.get), min(ob, key=ob.get)) == (max(pb, key=pb.get), min(pb, key=pb.get)))
            top.append(max(ob, key=ob.get) == max(pb, key=pb.get))
            for i in range(3):
                for j in range(i + 1, 3):
                    a, b = BRAINS[i], BRAINS[j]
                    do = ob[a] - ob[b]
                    dp = pb[a] - pb[b]
                    pair.append(0.5 if abs(do) < 1e-9 else (0.0 if abs(dp) < 1e-9 else float(np.sign(dp) == np.sign(do))))
        r["pattern"] = float(np.mean(pat))
        r["top"] = float(np.mean(top))
        r["pair"] = float(np.mean(pair))
        rows.append(r)
    return pd.DataFrame(rows)


def paired_boot(win, metrics, pairs, n_boot=5000, seed=20261216):
    rng = np.random.default_rng(seed)
    res = []
    for mk in ("5hmC", "5mC"):
        w = win[(win.mark == mk) & (win.pilot == "candidate")]
        for a, b in pairs:
            wa = w[w.arm == a].set_index(["chrom", "start0"])[metrics]
            wb = w[w.arm == b].set_index(["chrom", "start0"])[metrics]
            idx = wa.index.intersection(wb.index)
            if len(idx) == 0:
                continue
            diff = (wa.loc[idx] - wb.loc[idx]).to_numpy()
            n = len(idx)
            for j, m in enumerate(metrics):
                v = diff[:, j]
                v = v[np.isfinite(v)]
                if len(v) == 0:
                    continue
                boots = np.array([np.mean(rng.choice(v, size=len(v), replace=True)) for _ in range(n_boot)])
                lo, hi = np.percentile(boots, [2.5, 97.5])
                res.append(dict(mark=mk, contrast=f"{a} - {b}", metric=m, n_windows=len(v),
                                mean_diff=float(np.mean(v)), ci_lo=float(lo), ci_hi=float(hi),
                                mean_a=float(np.nanmean(wa.loc[idx, m])), mean_b=float(np.nanmean(wb.loc[idx, m]))))
    return pd.DataFrame(res)


def main():
    r = M.load()
    df = M.long_table(r)
    win = window_table(df)
    win.to_csv(ROOT / "window_metrics.tsv", sep="\t", index=False, float_format="%.5f")
    metrics = ["dmae", "r", "dir_acc", "pattern", "top", "pair"]
    pairs = [("E", "A"), ("E", "C"), ("E", "D"), ("E", "F"),
             ("E", "swap_ATAC_r1"), ("E", "swap_ATAC_r2"),
             ("E", "swap_other_r1"), ("E", "swap_other_r2"),
             ("E", "swap_both_r1"), ("E", "swap_both_r2"),
             ("E", "swap_ATAC_cond"), ("E", "swap_other_cond"),
             ("E", "NAIVE_copy_other"), ("E", "MAJORITY_rule"),
             ("F", "MAJORITY_rule"), ("F", "NAIVE_copy_other"),
             ("swap_both_r1", "MAJORITY_rule")]
    boot = paired_boot(win, metrics, pairs)
    boot.to_csv(ROOT / "boot_paired.tsv", sep="\t", index=False, float_format="%.5f")
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 400)
    for mk in ("5hmC", "5mC"):
        print("\n===============", mk, "candidate: window-level means ===============")
        wc = win[(win.mark == mk) & (win.pilot == "candidate")]
        w = wc.groupby("arm")[metrics].mean().round(3)
        w["n"] = wc.groupby("arm").size()
        print(w.to_string())
        print("--- paired bootstrap (E - arm), candidate windows ---")
        b = boot[(boot.mark == mk) & (boot.contrast.str.startswith("E - ") | boot.contrast.isin(
            ["F - MAJORITY_rule", "F - NAIVE_copy_other", "swap_both_r1 - MAJORITY_rule"]))]
        piv = b.pivot_table(index="contrast", columns="metric", values=["mean_diff"])
        # compact: mean [lo,hi]
        lines = []
        for _, row in b.iterrows():
            lines.append(f"{row.contrast:28s} {row.metric:8s} {row.mean_diff:+.3f} [{row.ci_lo:+.3f},{row.ci_hi:+.3f}] n={int(row.n_windows)}")
        print("\n".join(lines))
    return win, boot


if __name__ == "__main__":
    main()
