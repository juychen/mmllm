"""Balanced-by-label direction accuracy, non-AMY_high subset, and report tables."""
from pathlib import Path
import numpy as np
import pandas as pd

import g6_metrics as M

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"


def balanced_dir(df):
    d = df[df.arm.isin(M.METRIC_ARMS)].copy()
    d["lsign"] = [M.label_parts(l)[1] for l in d.label]
    d["lbrain"] = [M.label_parts(l)[0] for l in d.label]
    lab = d[d.brain == d.lbrain]
    lab = lab.assign(ok=np.where(lab.dP.abs() < 1e-9, np.nan, (np.sign(lab.dP) * lab.lsign > 0).astype(float)))
    g = lab.groupby(["mark", "arm", "label"])["ok"].mean().groupby(["mark", "arm"]).mean()
    return g.rename("balanced_dir").reset_index()


def main():
    r = M.load()
    df = M.long_table(r)
    df.to_pickle(ROOT / "long.pkl")
    arms = ["A", "C", "D", "E", "F", "swap_ATAC_r1", "swap_ATAC_r2", "swap_other_r1", "swap_other_r2",
            "swap_both_r1", "swap_both_r2", "swap_ATAC_cond", "swap_other_cond",
            "NAIVE_copy_other", "NAIVE_inverse_other", "MAJORITY_rule"]
    rows = []
    for mk in ("5hmC", "5mC"):
        d = df[df.mark == mk]
        for arm in arms:
            for sub in ("candidate", "stable", "random"):
                m = M.metric_block(d, arm, sub)
                if m:
                    rows.append(dict(mark=mk, arm=arm, subset=sub, **m))
    tab = pd.DataFrame(rows)
    bd = balanced_dir(df)
    tab = tab.merge(bd, on=["mark", "arm"], how="left")
    tab.to_csv(ROOT / "metrics_by_arm.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    cols = ["arm", "n_win", "dmae", "dmae_label", "r", "r_label", "dir_acc", "balanced_dir", "pattern_acc", "top_acc", "pair_acc", "amp_ratio", "level_mae"]
    for mk in ("5hmC", "5mC"):
        print("\n==============", mk, "candidate ==============")
        print(tab[(tab.mark == mk) & (tab.subset == "candidate")][cols].round(3).to_string(index=False))

    # non-AMY_high candidate subset
    print("\n=== non-AMY_high candidate windows ===")
    for mk in ("5hmC", "5mC"):
        d = df[(df.mark == mk) & (df.pilot == "candidate")]
        non = d[~d.label.eq("AMY_high")]
        wins = non[["chrom", "start0"]].drop_duplicates()
        print(f"\n{mk}: {len(wins)} windows {wins.values.tolist()}")
        rows2 = []
        for arm in arms:
            m = M.metric_block(non, arm, "candidate")
            if m:
                rows2.append(dict(arm=arm, **m))
        t2 = pd.DataFrame(rows2)
        t2.to_csv(ROOT / f"non_amy_{mk}.tsv", sep="\t", index=False, float_format="%.4f")
        print(t2[["arm", "n_win", "dmae", "r", "dir_acc", "pattern_acc", "top_acc", "pair_acc", "amp_ratio"]].round(3).to_string(index=False))
    return tab


if __name__ == "__main__":
    main()
