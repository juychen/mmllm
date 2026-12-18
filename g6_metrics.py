"""Metrics for the 6-pooled-unit three-brain DhMR experiment (both marks)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
BRAINS = ["AMY", "HIP", "PFC"]
CONDS = ["MW", "MC"]
UNITS = [(b, c) for c in CONDS for b in BRAINS]
BASE_ARMS = ["A", "C", "D", "E", "F", "swap_ATAC_r1", "swap_ATAC_r2", "swap_other_r1",
             "swap_other_r2", "swap_ATAC_cond", "swap_other_cond"]
ALL_ARMS = BASE_ARMS + ["swap_both_r1", "swap_both_r2", "swap_both_cond"]
NAIVE = ["NAIVE_copy_other", "NAIVE_inverse_other"]
METRIC_ARMS = ALL_ARMS + NAIVE + ["MAJORITY_rule"]


def load():
    r = pd.read_csv(OUT / "regions.tsv", sep="\t")
    key_cols = ["mark", "chrom", "start0", "unit"]
    e = r.set_index(key_cols)["E"]
    out = r.copy()
    for sign, nm in ((1, "swap_both_r1"), (-1, "swap_both_r2")):
        donor = []
        for row in out.itertuples(index=False):
            idx = BRAINS.index(row.brain)
            db = BRAINS[(idx + sign) % 3]
            donor.append(e.loc[(row.mark, row.chrom, row.start0, f"{db}_{row.cond}")])
        out[nm] = donor
    donor = []
    for row in out.itertuples(index=False):
        dc = "MC" if row.cond == "MW" else "MW"
        donor.append(e.loc[(row.mark, row.chrom, row.start0, f"{row.brain}_{dc}")])
    out["swap_both_cond"] = donor
    return out


def long_table(r):
    """Rows per mark x window x unit x arm, with centered (specificity) values."""
    rows = []
    for (mk, chrom, start0), g in r.groupby(["mark", "chrom", "start0"], sort=False):
        g = g.set_index("unit")
        meta = dict(mark=mk, chrom=chrom, start0=int(start0), pilot=g["pilot"].iloc[0],
                    label=g["label"].iloc[0], strict=bool(g["strict"].iloc[0]),
                    representative=bool(g["representative"].iloc[0]))
        y = g["obs"].to_dict()
        dy = {}
        for c in CONDS:
            m3 = np.mean([y[f"{x}_{c}"] for x in BRAINS])
            for b in BRAINS:
                dy[f"{b}_{c}"] = float(y[f"{b}_{c}"] - m3)
        e_match = g["E"].to_dict()
        for arm in ALL_ARMS:
            p = g[arm].to_dict()
            for c in CONDS:
                m3 = np.mean([p[f"{x}_{c}"] for x in BRAINS])
                for b in BRAINS:
                    u = f"{b}_{c}"
                    rows.append(dict(meta, unit=u, brain=b, cond=c, arm=arm,
                                     Y=float(y[u]), dY=dy[u], E=float(e_match[u]),
                                     P=float(p[u]), dP=float(p[u] - m3)))
    # naive rules using the other mark's observed group values at the same scoring sites
    for target in ("5hmC", "5mC"):
        t = r[r.mark == target]
        for arm, sgn in (("NAIVE_copy_other", 1.0), ("NAIVE_inverse_other", -1.0)):
            for (chrom, start0), gw in t.groupby(["chrom", "start0"], sort=False):
                gw = gw.set_index("unit")
                meta = dict(mark=target, chrom=chrom, start0=int(start0), pilot=gw["pilot"].iloc[0],
                            label=gw["label"].iloc[0], strict=bool(gw["strict"].iloc[0]),
                            representative=bool(gw["representative"].iloc[0]))
                y = gw["obs"].to_dict()
                oth = gw["ctx"].to_dict()
                ody = {}
                for c in CONDS:
                    m3 = np.mean([oth[f"{x}_{c}"] for x in BRAINS])
                    for b in BRAINS:
                        ody[f"{b}_{c}"] = sgn * (oth[f"{b}_{c}"] - m3)
                for c in CONDS:
                    for b in BRAINS:
                        u = f"{b}_{c}"
                        rows.append(dict(meta, unit=u, brain=b, cond=c, arm=arm,
                                         Y=float(y[u]), dY=float(y[u] - np.mean([y[f"{x}_{c}"] for x in BRAINS])),
                                         E=np.nan, P=np.nan, dP=float(ody[u])))
    # majority-pattern rule: constant AMY-high sign pattern (+1, -1, -1), observed amplitude
    for target in ("5hmC", "5mC"):
        t = r[r.mark == target]
        sgns = {"AMY": 1.0, "HIP": -1.0, "PFC": -1.0}
        for (chrom, start0), gw in t.groupby(["chrom", "start0"], sort=False):
            gw = gw.set_index("unit")
            meta = dict(mark=target, chrom=chrom, start0=int(start0), pilot=gw["pilot"].iloc[0],
                        label=gw["label"].iloc[0], strict=bool(gw["strict"].iloc[0]),
                        representative=bool(gw["representative"].iloc[0]))
            y = gw["obs"].to_dict()
            for c in CONDS:
                dyv = {b: float(y[f"{b}_{c}"] - np.mean([y[f"{x}_{c}"] for x in BRAINS])) for b in BRAINS}
                amp = float(np.mean([abs(dyv[b]) for b in BRAINS]))
                for b in BRAINS:
                    rows.append(dict(meta, unit=f"{b}_{c}", brain=b, cond=c, arm="MAJORITY_rule",
                                     Y=float(y[f"{b}_{c}"]), dY=dyv[b], E=np.nan,
                                     P=float(y[f"{b}_{c}"] - dyv[b] + amp * sgns[b]), dP=amp * sgns[b]))
    return pd.DataFrame(rows)


def label_parts(label):
    if not isinstance(label, str) or "_" not in label:
        return None, 0
    b, s = label.split("_")
    if b not in BRAINS:
        return None, 0
    return b, (1 if s == "high" else -1)


def metric_block(df, arm, subset="candidate"):
    d = df[(df.pilot == subset) & (df.arm == arm)].copy()
    if d.empty:
        return {}
    d["lsign"] = [label_parts(l)[1] for l in d.label]
    d["lbrain"] = [label_parts(l)[0] for l in d.label]
    lab = d[d.brain == d.lbrain]
    out = dict(n_win=int(d[["mark", "chrom", "start0"]].drop_duplicates().shape[0]),
               n_units=int(len(d)))
    degenerate = bool(d.dP.abs().max() < 1e-9) if len(d) else True
    out["dmae"] = float(np.mean(np.abs(d.dP - d.dY)))
    out["dmae_label"] = float(np.mean(np.abs(lab.dP - lab.dY))) if len(lab) else np.nan
    if degenerate:
        out["r"] = np.nan
        out["r_label"] = np.nan
        out["dir_acc"] = np.nan
        out["dir_acc_all"] = np.nan
    else:
        out["r"] = float(np.corrcoef(d.dP, d.dY)[0, 1]) if d.dP.std() > 0 else np.nan
        out["r_label"] = float(np.corrcoef(lab.dP, lab.dY)[0, 1]) if (len(lab) > 2 and lab.dP.std() > 0) else np.nan
        out["dir_acc"] = float(np.mean(np.sign(lab.dP) * lab.lsign > 0)) if len(lab) else np.nan
        out["dir_acc_all"] = float(np.mean(np.sign(d.dP) * np.sign(d.dY) > 0))
    out["amp_ratio"] = float(np.mean(np.abs(d.dP)) / np.mean(np.abs(d.dY)))
    out["mean_abs_dp"] = float(np.mean(np.abs(d.dP)))
    out["mean_abs_dy"] = float(np.mean(np.abs(d.dY)))
    out["level_mae"] = float(np.nanmean(np.abs(d.P - d.Y))) if np.isfinite(d.P).any() else np.nan
    # per-window pattern metrics
    pat, top, pair = [], [], []
    for (mk, chrom, s0, c), w in d.groupby(["mark", "chrom", "start0", "cond"]):
        w = w.set_index("brain")
        if set(w.index) != set(BRAINS):
            continue
        ob = w["Y"].to_dict()
        pb = w["dP"].to_dict() if (w["P"].isna().all()) else w["P"].to_dict()
        pat.append((max(ob, key=ob.get), min(ob, key=ob.get)) == (max(pb, key=pb.get), min(pb, key=pb.get)))
        top.append(max(ob, key=ob.get) == max(pb, key=pb.get))
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = BRAINS[i], BRAINS[j]
                do = ob[a] - ob[b]
                dp = pb[a] - pb[b]
                if abs(do) < 1e-9:
                    pair.append(0.5)
                elif abs(dp) < 1e-9:
                    pair.append(0.0)
                else:
                    pair.append(float(np.sign(dp) == np.sign(do)))
    out["pattern_acc"] = float(np.mean(pat)) if pat else np.nan
    out["top_acc"] = float(np.mean(top)) if top else np.nan
    out["pair_acc"] = float(np.mean(pair)) if pair else np.nan
    return out


def closer_table(df):
    """For each swap arm: is the matched (E) prediction closer to observed than the swap?"""
    rows = []
    d = df[(df.pilot == "candidate") & (df.arm != "NAIVE_copy_other") & (df.arm != "NAIVE_inverse_other")]
    for arm in ALL_ARMS:
        if arm == "E":
            continue
        a = d[d.arm == arm]
        if a.empty or a.P.isna().all():
            continue
        lab_b = np.array([label_parts(l)[0] for l in a.label])
        lb = a.brain.to_numpy() == lab_b
        e_closer = np.abs(a["E"] - a["Y"]) < np.abs(a["P"] - a["Y"])
        rows.append(dict(arm=arm, n=len(a), closer_all=float(e_closer.mean()),
                         closer_labeled=float(e_closer[lb].mean()) if lb.any() else np.nan,
                         tie_all=float((np.abs(a["E"] - a["Y"]) - np.abs(a["P"] - a["Y"])).abs().lt(1e-9).mean())))
    return pd.DataFrame(rows)


def main():
    r = load()
    df = long_table(r)
    df.to_pickle(ROOT / "long.pkl")
    print("long rows", len(df), "arms", df.arm.nunique(), flush=True)
    rows = []
    for mk in ("5hmC", "5mC"):
        d = df[df.mark == mk]
        for arm in METRIC_ARMS:
            for sub in ("candidate", "stable", "random"):
                m = metric_block(d, arm, sub)
                if m:
                    rows.append(dict(mark=mk, arm=arm, subset=sub, **m))
    met = pd.DataFrame(rows)
    met.to_csv(ROOT / "metrics_by_arm.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    cols = ["arm", "n_win", "dmae", "dmae_label", "r", "r_label", "dir_acc", "dir_acc_all",
            "pattern_acc", "top_acc", "pair_acc", "amp_ratio", "level_mae"]
    for mk in ("5hmC", "5mC"):
        print("\n==============", mk, "candidate ==============")
        c = met[(met["mark"] == mk) & (met.subset == "candidate")]
        print(c[cols].round(3).to_string(index=False))
        print("--- stable ---")
        s = met[(met["mark"] == mk) & (met.subset == "stable")]
        print(s[cols].round(3).to_string(index=False))
        print("--- random ---")
        s = met[(met["mark"] == mk) & (met.subset == "random")]
        print(s[cols].round(3).to_string(index=False))
    # pattern baselines
    d = df[(df.pilot == "candidate") & (df.arm == "E")]
    pats = []
    for (mk, chrom, s0, c), w in d.groupby(["mark", "chrom", "start0", "cond"]):
        w = w.set_index("brain")
        ob = w["Y"].to_dict()
        pats.append((mk, c, max(ob, key=ob.get), min(ob, key=ob.get)))
    p = pd.DataFrame(pats, columns=["mark", "cond", "top", "bottom"])
    print("\n=== observed (top, bottom) pattern counts among candidate windows (x2 conditions) ===")
    print(p.groupby(["mark", "top", "bottom"]).size().to_string())
    for mk in ("5hmC", "5mC"):
        q = p[p.mark == mk]
        vc = q.groupby(["top", "bottom"]).size().sort_values(ascending=False)
        print(mk, "majority-pattern acc:", round(vc.iloc[0] / len(q), 3),
              "top-region majority:", q.top.value_counts().to_dict(),
              "labels:", df[(df.mark == mk) & (df.pilot == "candidate") & (df.arm == "E")].label.value_counts().to_dict())
    # closer table
    for mk in ("5hmC", "5mC"):
        print("\n=== matched-closer table", mk, "===")
        print(closer_table(df[df.mark == mk]).round(3).to_string(index=False))
    return met, df


if __name__ == "__main__":
    main()
