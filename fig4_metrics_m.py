"""Descriptive within-window contrasts for the unlabelled POOL6 5mC pilot."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fig4_screen_m import BRAINS, LABELS, classify

PAIRS = ((0, 1), (0, 2), (1, 2))
SWAPS = ("swap_ATAC", "swap_5hmC", "swap_both")
ARMS = ("A", "C", "D", "E", "F") + tuple(f"{swap}_{k}" for swap in SWAPS for k in (1, 2))


def extreme(values, high):
    signed = values if high else -values
    tied = np.isclose(signed, signed.max(), atol=1e-6, rtol=0)
    return int(signed.argmax()) if tied.sum() == 1 else -1


def score(values, truth, label):
    absolute = np.abs(values - truth)
    delta = np.array([values[i]-values[j] for i, j in PAIRS])
    target = np.array([truth[i]-truth[j] for i, j in PAIRS])
    out = dict(delta_mae=np.abs(delta-target).mean(), level_mae=absolute.mean(),
               pred_range=np.ptp(values), obs_range=np.ptp(truth),
               amplitude=np.abs(delta).mean(), obs_amplitude=np.abs(target).mean())
    for i, b in enumerate(BRAINS):
        out["mae_"+b] = absolute[i]
    for (i, j), d, t in zip(PAIRS, delta, target):
        key = f"{BRAINS[i]}_{BRAINS[j]}"
        out["d_"+key], out["t_"+key] = d, t
    if label in LABELS:
        b, direction = label.split("_")
        observed = extreme(truth, direction == "high")
        pred = extreme(values, direction == "high")
        out.update(replicated=int(observed == BRAINS.index(b)), strict_replication=int(classify(truth) == label),
                   truth_tie=int(observed < 0), pred_tie=int(pred < 0),
                   accuracy=float(pred == observed) if observed >= 0 else np.nan)
    return out


def per_window(regions):
    rows = []
    for _, group in regions.groupby(["sample", "chrom", "start0"]):
        if len(group) != 3 or set(group.brain) != set(BRAINS):
            raise ValueError("Missing or repeated brain")
        g = group.set_index("brain").loc[list(BRAINS)]
        if g.n_cpg.nunique() != 1 or not np.isfinite(g[["obs", *ARMS]].to_numpy()).all():
            raise ValueError("Inconsistent support or nonfinite values")
        base = g.iloc[0][["sample", "chrom", "start0", "pilot", "label", "n_cpg", "random_subset"]].to_dict()
        truth = g.obs.to_numpy()
        scores = {arm: score(g[arm].to_numpy(), truth, base["label"]) for arm in ARMS}
        for swap in SWAPS:
            # Average the two *losses*, never the two donor predictions.
            a, b = scores[swap + "_1"], scores[swap + "_2"]
            scores[swap] = {k: (v+b[k])/2 for k, v in a.items() if not k.startswith("d_")}
        for arm, metrics in scores.items():
            rows.append(dict(**base, arm=arm, **metrics,
                             excess_vs_E=metrics["delta_mae"]-scores["E"]["delta_mae"],
                             amy_excess_vs_E=metrics["mae_AMY"]-scores["E"]["mae_AMY"]))
    return pd.DataFrame(rows)


def paired_ci(g, seed=20261214, reps=5000):
    """Resample whole 1 Mb blocks and keep all rows in a block together."""
    blocks = g.groupby(["chrom", g.start0 // 1_000_000])
    cols = ["delta_mae", "excess_vs_E", "amy_excess_vs_E"]
    if len(blocks) < 2:
        return {"blocks": len(blocks)}
    sizes = blocks.size().to_numpy()
    sums = blocks[cols].sum().to_numpy()
    idx = np.random.default_rng(seed).integers(len(sizes), size=(reps, len(sizes)))
    boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)[:, None]
    bounds = np.quantile(boot, [0.025, 0.975], axis=0)
    return dict(blocks=len(sizes), **{col+"_"+s: x for col, r in zip(cols, bounds.T)
                                      for s, x in zip(("lo", "hi"), r)})


def summarize(df):
    rows = []
    for (sample, arm), all_rows in df.groupby(["sample", "arm"]):
        groups = {k: all_rows[all_rows.pilot == k] for k in ("candidate", "stable", "example")}
        groups["random"] = all_rows[all_rows.random_subset]
        # Secondary checks only. Neither subset changes the frozen primary endpoint.
        groups["random_observed_stable"] = groups["random"][groups["random"].obs_range <= 3]
        if "boundary" in all_rows:
            groups["candidate_no_boundary"] = groups["candidate"][~groups["candidate"].boundary]
        groups["AMY_high"] = all_rows[(all_rows.pilot == "candidate") & (all_rows.label == "AMY_high")]
        for subset, g in groups.items():
            if g.empty:
                continue
            row = dict(sample=sample, subset=subset, arm=arm, n=len(g), **paired_ci(g))
            for col in ("delta_mae", "excess_vs_E", "level_mae", "mae_AMY", "mae_HIP", "mae_PFC",
                        "amy_excess_vs_E", "obs_range", "pred_range", "accuracy", "pred_tie",
                        "truth_tie", "replicated", "strict_replication"):
                if col in g:
                    row[col] = g[col].mean()
            if subset not in ("candidate", "AMY_high", "candidate_no_boundary"):
                for k in ("accuracy", "replicated", "strict_replication", "pred_tie", "truth_tie"):
                    row.pop(k, None)
            if g.obs_amplitude.sum() > 0:
                row["amplitude_ratio"] = g.amplitude.sum() / g.obs_amplitude.sum()
            for i, j in PAIRS:
                key = f"{BRAINS[i]}_{BRAINS[j]}"
                # The two rotations have separate correlations, no fictitious average prediction.
                if arm not in SWAPS and len(g) >= 3 and g["t_"+key].nunique() > 1 and g["d_"+key].nunique() > 1:
                    row["r_"+key] = g["t_"+key].corr(g["d_"+key])
            rows.append(row)
    return pd.DataFrame(rows)


def main(folder):
    regions = pd.read_csv(folder / "regions.tsv", sep="\t")
    window = per_window(regions)
    sites = pd.read_csv(folder / "sites.tsv", sep="\t")
    keys = ["sample", "chrom", "start0"]
    end_sites = sites[sites.pos0 == sites.end0 - 1][keys].drop_duplicates()
    window = window.merge(end_sites.assign(boundary=True), how="left", on=keys, validate="many_to_one")
    window["boundary"] = window.boundary.eq(True)
    metrics = summarize(window)
    for name, df in (("contrasts", window), ("metrics", metrics)):
        df.to_csv(folder / f"{name}.tsv", sep="\t", index=False, float_format="%.10g")
    focus = (metrics.subset == "candidate") & ~metrics.arm.str.endswith(("_1", "_2"))
    print(metrics.loc[focus, ["sample","arm","n","delta_mae","excess_vs_E","excess_vs_E_lo",
                               "excess_vs_E_hi","accuracy"]].round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
