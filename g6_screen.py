"""Freeze the 6-pooled-unit (AMY/HIP/PFC x MW/MC) test-bins design.

All quantities are measured group tracks (mean of the 3 animals in each unit),
not single-animal samples.  Unit order is condition-major:
(AMY,MW),(HIP,MW),(PFC,MW),(AMY,MC),(HIP,MC),(PFC,MC).
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6_data as G

BRAINS, CONDS = G.BRAINS, G.CONDS
UNITS = [(b, c) for c in CONDS for b in BRAINS]
UI = {u: i for i, u in enumerate(UNITS)}
MARKS = (("h", "5hmC"), ("m", "5mC"))
D_CAND, O_CAND = 5.0, 5.0
D_STRICT = 10.0
STABLE_RANGE = 3.0
N_STABLE, N_RANDOM = 30, 24
REVIEWED = ("chr8", 119634500)
SEED = 20261214


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unit_values(gv, mk, sl, mask):
    return {u: float(np.mean(gv[f"{u[0]}_{u[1]}_{mk}"][sl][mask])) for u in UNITS}


def region_stats(v, b, c):
    oth = [x for x in BRAINS if x != b]
    d = v[(b, c)] - np.mean([v[(x, c)] for x in oth])
    spread = float(np.ptp([v[(x, c)] for x in oth]))
    return float(d), spread


def classify(v, D=D_CAND, O=O_CAND):
    """Same brain region extreme in the same direction in both conditions.

    Region differs from the mean of the other two by >= D in both MW and MC and
    the other two regions stay within O of each other in both conditions.
    """
    hits = []
    for b in BRAINS:
        dMW, sMW = region_stats(v, b, "MW")
        dMC, sMC = region_stats(v, b, "MC")
        if sMW > O or sMC > O:
            continue
        if abs(dMW) < D or abs(dMC) < D:
            continue
        if np.sign(dMW) != np.sign(dMC):
            continue
        hits.append((min(abs(dMW), abs(dMC)), f"{b}_{'high' if dMW > 0 else 'low'}"))
    if not hits:
        return None
    return max(hits)[1]


def single_condition_label(v, c, D=D_CAND, O=O_CAND):
    for b in BRAINS:
        d, s = region_stats(v, b, c)
        if s <= O and abs(d) >= D:
            return f"{b}_{'high' if d > 0 else 'low'}"
    return ""


def build(cache, out):
    bins = pd.read_csv(cache / "bins.tsv", sep="\t")
    pos = np.load(cache / "counts18.npz", allow_pickle=True)["pos"]
    d = np.load(cache / "counts18.npz", allow_pickle=True)
    counts, samples = d["counts"], [str(s) for s in d["samples"]]
    gv = np.load(cache / "group_values.npz")
    members = {u: [samples.index(s) for s in G.MEMBERS[u]] for u in UNITS}
    valid = counts[:, :, 0]  # 5hmC and 5mC validity are identical per site

    # per-bin common-6 mask: all 18 animals valid >= 5
    common = np.ones(len(pos), bool)
    for u in UNITS:
        common &= (valid[:, members[u]] >= 5).all(axis=1)

    rows = []
    for i, b in enumerate(bins.itertuples(index=False)):
        sl = slice(b.offset, b.offset + b.n_ref)
        mask = common[sl]
        n6 = int(mask.sum())
        if n6 < 8:
            continue
        rec = dict(chrom=b.chrom, start0=b.start0, end0=b.start0 + G.WIDTH,
                   n_ref=b.n_ref, n6=n6, offset=b.offset)
        rows.append(rec)
    base = pd.DataFrame(rows)
    print("bins with n6>=8:", len(base), flush=True)

    screens = []
    for mk, mname in MARKS:
        df = base.copy()
        for u in UNITS:
            df[f"{u[0]}_{u[1]}"] = [
                float(np.mean(gv[f"{u[0]}_{u[1]}_{mk}"][r.offset:r.offset + r.n_ref][common[r.offset:r.offset + r.n_ref]]))
                for r in base.itertuples(index=False)]
        df["mark"] = mname
        vals = [{u: r[f"{u[0]}_{u[1]}"] for u in UNITS} for _, r in df.iterrows()]
        df["label"] = [classify(v) for v in vals]
        df["label_strict"] = [classify(v, D=D_STRICT) for v in vals]
        df["label_MW"] = [single_condition_label(v, "MW") for v in vals]
        df["label_MC"] = [single_condition_label(v, "MC") for v in vals]
        df["range6"] = [float(np.ptp([v[u] for u in UNITS])) for v in vals]
        for c in CONDS:
            df[f"range_{c}"] = [float(np.ptp([v[(x, c)] for x in BRAINS])) for v in vals]
        screens.append(df)
        nlab = df["label"].value_counts().to_dict()
        print(mname, "candidates:", {k: v for k, v in nlab.items() if k},
              "strict:", int(df["label_strict"].notna().sum()),
              "stable6:", int((df["range6"] <= STABLE_RANGE).sum()), flush=True)

    # ---- per-mark pilot selection ----
    rng = np.random.default_rng(SEED)
    pilots = []
    for (mk, mname), df in zip(MARKS, screens):
        df = df.sort_values(["chrom", "start0"]).reset_index(drop=True)
        cand = df[df["label"].notna()].copy()
        cand["pilot"] = "candidate"
        strict_mask = df["label_strict"].notna()
        cand["strict"] = cand["label_strict"].notna()
        stable_pool = df[(df["range6"] <= STABLE_RANGE) & ~df["label"].notna()].copy()
        sp = stable_pool[stable_pool["n6"] >= 10]
        if len(sp) < N_STABLE:
            sp = stable_pool
        pick = sp.sample(n=min(N_STABLE, len(sp)), random_state=SEED).copy()
        pick["pilot"] = "stable"
        pick["strict"] = False
        rp = df[~df["label"].notna() & (df["range6"] > STABLE_RANGE)].copy()
        pickr = rp.sample(n=min(N_RANDOM, len(rp)), random_state=SEED + 1).copy()
        pickr["pilot"] = "random"
        pickr["strict"] = False
        sel = pd.concat([cand, pick, pickr], ignore_index=True)
        # representative candidate: largest mean absolute region effect
        def eff(row):
            v = {u: row[f"{u[0]}_{u[1]}"] for u in UNITS}
            b = str(row["label"]).split("_")[0]
            return abs(region_stats(v, b, "MW")[0]) + abs(region_stats(v, b, "MC")[0])
        if len(cand):
            best = max(cand.index, key=lambda i: eff(df.loc[i]))
            bkey = (df.loc[best, "chrom"], df.loc[best, "start0"])
            sel["representative"] = (sel["chrom"] == bkey[0]) & (sel["start0"] == bkey[1])
            sel.loc[sel["representative"], "pilot"] = "candidate"
        else:
            sel["representative"] = False
        # reviewed example (reported separately; may have n6 < 8)
        ex_mask = (bins["chrom"] == REVIEWED[0]) & (bins["start0"] == REVIEWED[1])
        if ex_mask.any():
            brow = bins[ex_mask].iloc[0]
            v = unit_values(gv, mk, slice(brow.offset, brow.offset + brow.n_ref), common[brow.offset:brow.offset + brow.n_ref])
            ex = {u: v[u] for u in UNITS}
            erow = dict(chrom=brow.chrom, start0=int(brow.start0), end0=int(brow.start0 + G.WIDTH),
                        n_ref=int(brow.n_ref), n6=int(common[brow.offset:brow.offset + brow.n_ref].sum()),
                        offset=int(brow.offset),
                        label=classify(v) or "example", label_strict=classify(v, D=D_STRICT),
                        label_MW=single_condition_label(v, "MW"), label_MC=single_condition_label(v, "MC"),
                        range6=float(np.ptp([v[u] for u in UNITS])),
                        range_MW=float(np.ptp([v[(x, "MW")] for x in BRAINS])),
                        range_MC=float(np.ptp([v[(x, "MC")] for x in BRAINS])))
            for u in UNITS:
                erow[f"{u[0]}_{u[1]}"] = v[u]
            erow.update(mark=mname, pilot="example", strict=False, representative=False)
            ex_df = pd.DataFrame([erow])
            sel["strict"] = sel["strict"].astype(bool)
            ex_df["strict"] = ex_df["strict"].astype(bool)
            sel = pd.concat([sel, ex_df[sel.columns]], ignore_index=True)
        sel["mark"] = mname
        pilots.append(sel)
        print(mname, "pilot:", sel["pilot"].value_counts().to_dict(), flush=True)

    screen = pd.concat(screens, ignore_index=True)
    pilot = pd.concat(pilots, ignore_index=True)
    pcols = ["mark", "chrom", "start0", "end0", "n_ref", "n6", "offset", "pilot", "label", "strict",
             "representative", "range6", "range_MW", "range_MC", "label_strict", "label_MW", "label_MC"] + \
            [f"{u[0]}_{u[1]}" for u in UNITS]
    scols = ["mark", "chrom", "start0", "end0", "n_ref", "n6", "offset", "range6", "range_MW", "range_MC",
             "label", "label_strict", "label_MW", "label_MC"] + [f"{u[0]}_{u[1]}" for u in UNITS]
    pilot = pilot[pcols].sort_values(["mark", "pilot", "chrom", "start0"]).reset_index(drop=True)
    screen = screen[scols].sort_values(["mark", "chrom", "start0"]).reset_index(drop=True)

    out.mkdir(parents=True, exist_ok=True)
    for f in ("counts18.npz", "group_values.npz", "bins.tsv", "meta.json", "verify.json"):
        if (cache / f).exists():
            shutil.copy2(cache / f, out / f)
    screen.to_csv(out / "screen.tsv", sep="\t", index=False, float_format="%.6g")
    pilot.to_csv(out / "pilot.tsv", sep="\t", index=False, float_format="%.6g")
    files = {"counts18.npz": sha(out / "counts18.npz"), "group_values.npz": sha(out / "group_values.npz"),
             "bins.tsv": sha(out / "bins.tsv"), "screen.tsv": sha(out / "screen.tsv"),
             "pilot.tsv": sha(out / "pilot.tsv")}
    frozen = dict(
        args=dict(seed=SEED, units=[f"{b}_{c}" for b, c in UNITS], marks=[m for _, m in MARKS],
                  d_candidate=D_CAND, o_candidate=O_CAND, d_strict=D_STRICT,
                  stable_range=STABLE_RANGE, n_stable=N_STABLE, n_random=N_RANDOM,
                  reviewed_example=list(REVIEWED), width=G.WIDTH, length=G.LENGTH,
                  min_common6_cpg=8, common="all 18 animals valid>=5",
                  candidate_rule="same brain region extreme in same direction in MW and MC; "
                                 "|region-mean(others)|>=D in both; ptp(others)<=O in both",
                  data="6 group tracks = mean of 3 animals per brain x condition",
                  target="5hmC and 5mC (both marks)"),
        code={f: sha(f) for f in ("g6_data.py", "g6_screen.py")},
        files=files,
        counts=dict(bins_n6_ge_8=int(len(base)),
                    candidates={m: int((pilot[(pilot.mark == m) & (pilot.pilot == "candidate")]).shape[0]) for m in ("5hmC", "5mC")},
                    stable={m: int((pilot[(pilot.mark == m) & (pilot.pilot == "stable")]).shape[0]) for m in ("5hmC", "5mC")},
                    random={m: int((pilot[(pilot.mark == m) & (pilot.pilot == "random")]).shape[0]) for m in ("5hmC", "5mC")}),
    )
    (out / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("/tmp/g6_cache"))
    p.add_argument("--out", type=Path, default=Path("deliverables/fig4_pool6_6unit"))
    a = p.parse_args()
    build(a.cache, a.out)
