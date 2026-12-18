"""Side-by-side analysis of the 5mC- and 5hmC-target three-brain pilots."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
P5MC = pd.read_csv(OUT / "pool6/contrasts.tsv", sep="\t")
P5HMC = pd.read_csv(ROOT / "ref/metrics_5hmc.tsv", sep="\t")
R5MC = pd.read_csv(OUT / "pool6/regions.tsv", sep="\t")
R5HMC = pd.read_csv(ROOT / "ref/regions_5hmc.tsv", sep="\t")
CONC = pd.read_csv(ROOT / "ref/contrasts_5hmc.tsv", sep="\t")
RNG = np.random.default_rng(20261215)
REPS = 5000
PAIRS = [("AMY", "HIP"), ("AMY", "PFC"), ("HIP", "PFC")]


def boot(diff, reps=REPS):
    diff = np.asarray(diff, float)
    idx = RNG.integers(0, len(diff), size=(reps, len(diff)))
    ms = diff[idx].mean(axis=1)
    return diff.mean(), np.percentile(ms, [2.5, 97.5])


def add_conc(df):
    """Per-window pairwise sign concordance (sign of predicted delta == observed)."""
    vals = []
    for _, row in df.iterrows():
        ok = []
        for a, b in PAIRS:
            d, t = row[f"d_{a}_{b}"], row[f"t_{a}_{b}"]
            if abs(d) > 1e-9 and abs(t) > 1e-9:
                ok.append(np.sign(d) == np.sign(t))
        vals.append(np.mean(ok) if ok else np.nan)
    return np.asarray(vals, float)


def window_table(target):
    df = P5MC if target == "5mC" else CONC
    df = df[~df["arm"].str.endswith("_1") & ~df["arm"].str.endswith("_2")].copy()
    df["conc"] = np.nan
    for (s, c, st, a), g in df.groupby(["sample", "chrom", "start0", "arm"]):
        df.loc[g.index, "conc"] = add_conc(g)
    df["sub"] = df["pilot"]
    cand = df[df["pilot"] == "candidate"]
    for name, m in [("candidate_no_boundary", ~cand["boundary"].astype(bool)),
                    ("AMY_high", cand["label"] == "AMY_high")]:
        c2 = cand[m].copy()
        c2["sub"] = name
        df = pd.concat([df, c2], ignore_index=True)
    return df


def arm_rows(target, df, subset, sample):
    x = df[(df["sub"] == subset) & (df["sample"] == sample)]
    arms = ["A", "C", "D", "E", "F", "swap_ATAC", "swap_ctx", "swap_both"]
    out = {}
    for a in arms:
        g = x[x["arm"] == a]
        if g.empty:
            continue
        out[a] = dict(n=len(g), delta_mae=g.delta_mae.mean(), level_mae=g.level_mae.mean(),
                      acc=g.accuracy.mean(), conc=g.conc.mean(),
                      replicated=g.replicated.mean(), strict=g.strict_replication.mean(),
                      amp_ratio=(g.amplitude / g.obs_amplitude).mean(),
                      r=g[[f"r_{p[0]}_{p[1]}" for p in PAIRS]].mean(axis=1).mean()
                      if f"r_{PAIRS[0][0]}_{PAIRS[0][1]}" in g.columns else np.nan)
    return out


def main():
    dfs = {"5mC": window_table("5mC"), "5hmC": window_table("5hmC")}
    for k, d in dfs.items():
        # arm swap_ctx = the other modification's swap
        sw = "swap_5hmC" if k == "5mC" else "swap_5mC"
        d["arm"] = d["arm"].replace({sw: "swap_ctx"})

    # ---- summary table (candidate subset, both samples, both targets)
    rows = []
    for target, d in dfs.items():
        for subset in ["candidate", "stable", "random", "candidate_no_boundary", "AMY_high"]:
            for sample in ["MW51E", "MC39B"]:
                x = d[(d["sub"] == subset) & (d["sample"] == sample)]
                if x.empty:
                    continue
                for a, m in arm_rows(target, d, subset, sample).items():
                    rows.append(dict(target=target, subset=subset, sample=sample, arm=a, **m))
    s = pd.DataFrame(rows)
    s.to_csv(ROOT / "metrics_summary.tsv", sep="\t", index=False)

    print("==== candidate subset ====")
    cols = ["n", "delta_mae", "level_mae", "acc", "conc", "replicated", "strict", "r", "amp_ratio"]
    order = ["A", "C", "D", "E", "F", "swap_ATAC", "swap_ctx", "swap_both"]
    for target in ["5mC", "5hmC"]:
        for sample in ["MW51E", "MC39B"]:
            t = s[(s["target"] == target) & (s["subset"] == "candidate") & (s["sample"] == sample)].set_index("arm")
            print(f"\n-- {target} {sample}")
            print(t.reindex([a for a in order if a in t.index])[cols].round(2).to_string())

    # ---- majority baseline for candidate labels
    print("\n==== candidate label majority ====")
    for target in ["5mC", "5hmC"]:
        for sample in ["MW51E", "MC39B"]:
            x = dfs[target][(dfs[target]["sub"] == "candidate") & (dfs[target]["sample"] == sample) & (dfs[target]["arm"] == "A")]
            vc = x["label"].value_counts()
            print(f"{target} {sample}: n={len(x)}, majority={vc.index[0]} {vc.iloc[0]}/{len(x)}={vc.iloc[0]/len(x):.2f}, classes={dict(vc)}")

    # ---- region bootstrap CIs for key contrasts (candidate subset)
    print("\n==== candidate region bootstrap 95% CI ====")
    for target in ["5mC", "5hmC"]:
        d = dfs[target]
        for sample in ["MW51E", "MC39B"]:
            x = d[(d["sub"] == "candidate") & (d["sample"] == sample)]
            piv = {a: x[x.arm == a].set_index(["chrom", "start0"]) for a in order}
            common = piv["A"].index
            print(f"-- {target} {sample} n={len(common)}")
            for metric in ["delta_mae", "conc", "accuracy"]:
                if metric == "accuracy":
                    aa = piv["A"]["accuracy"]
                    valid = aa.notna()
                else:
                    valid = pd.Series(True, index=common)
                for label, a, b in [("E-A", "E", "A"), ("C-A", "C", "A"), ("D-A", "D", "A"),
                                    ("F-A", "F", "A"), ("swapATAC-E", "swap_ATAC", "E"),
                                    ("swapctx-E", "swap_ctx", "E"), ("swapboth-E", "swap_both", "E")]:
                    if a not in piv or b not in piv:
                        continue
                    va, vb = piv[a][metric].reindex(common), piv[b][metric].reindex(common)
                    m = valid & va.notna() & vb.notna()
                    if m.sum() < 3:
                        continue
                    diff, ci = boot((va - vb)[m])
                    print(f"   {metric:9s} {label:11s} {diff:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  n={int(m.sum())}")

    # ---- sign concordance per pair, candidates
    print("\n==== pairwise sign concordance (all 3 brain pairs, candidate subset) ====")
    for target in ["5mC", "5hmC"]:
        d = dfs[target]
        reg = R5MC if target == "5mC" else R5HMC
        sw_ctx = "swap_5hmC" if target == "5mC" else "swap_5mC"
        for sample in ["MW51E", "MC39B"]:
            x = d[(d["sub"] == "candidate") & (d["sample"] == sample)]
            out = []
            for a in order:
                g = x[x.arm == a]
                if g.empty:
                    continue
                if a in ("A", "C", "D", "E", "F"):
                    ok = []
                    for p1, p2 in PAIRS:
                        dd, tt = g[f"d_{p1}_{p2}"], g[f"t_{p1}_{p2}"]
                        m = (dd.abs() > 1e-9) & (tt.abs() > 1e-9)
                        ok.append((np.sign(dd[m]) == np.sign(tt[m])).mean() if m.sum() else np.nan)
                    out.append(f"{a}={np.nanmean(ok):.2f}")
                else:
                    # swap arms: per-window prediction columns in regions.tsv (two realisations)
                    base = a.replace("swap_ctx", sw_ctx)
                    rr = reg[(reg["sample"] == sample) & (reg["pilot"] == "candidate")]
                    wide = rr.pivot_table(index=["chrom", "start0"], columns="brain",
                                          values=[f"{base}_1", f"{base}_2", "obs"], aggfunc="mean")
                    vals = []
                    for real in (1, 2):
                        for p1, p2 in PAIRS:
                            dd = wide[(f"{base}_{real}", p1)] - wide[(f"{base}_{real}", p2)]
                            tt = wide[("obs", p1)] - wide[("obs", p2)]
                            m = (dd.abs() > 1e-9) & (tt.abs() > 1e-9)
                            vals.append((np.sign(dd[m]) == np.sign(tt[m])).mean())
                    out.append(f"{a}={np.mean(vals):.2f}")
            print(f"{target} {sample}: " + " ".join(out))

    # ---- tiny example / representative region levels
    print("\n==== regions: example + representative ====")
    for target, r in [("5mC", R5MC), ("5hmC", R5HMC)]:
        sw_ctx = "swap_5hmC" if target == "5mC" else "swap_5mC"
        ctx_col = "ctx" if "ctx" in r.columns else "m"
        reg = [("example", "chr8", 119634500), ("representative", "chr9", 42521000)]
        for sample in ["MW51E", "MC39B"]:
            for kw, c, st in reg:
                g = r[(r["sample"] == sample) & (r["chrom"] == c) & (r["start0"] == st)]
                if g.empty:
                    continue
                g = g.set_index("brain")
                if not {"AMY", "HIP", "PFC"} <= set(g.index):
                    continue
                print(f"{target} {sample} {kw} {c}:{st} n_cpg={g['n_cpg'].iloc[0]} label={g['label'].iloc[0]}")
                for a in ["obs", ctx_col, "A", "C", "D", "E", "F"]:
                    print(f"   {a:10s} AMY={g.loc['AMY',a]:6.2f} HIP={g.loc['HIP',a]:6.2f} PFC={g.loc['PFC',a]:6.2f}")
                for a in ["swap_ATAC_1", "swap_ATAC_2", sw_ctx + "_1", sw_ctx + "_2", "swap_both_1", "swap_both_2"]:
                    print(f"   {a:12s} AMY={g.loc['AMY',a]:6.2f} HIP={g.loc['HIP',a]:6.2f} PFC={g.loc['PFC',a]:6.2f}")


if __name__ == "__main__":
    main()
