"""Validate the full mix50 run and summarize same-window, exact CpG matches."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta

from dmr_full_plan import CKPT, LENGTH, REGIONS, WIDTH, RADIUS, read_sites
from xai_dmr_full import HEADS, files
from run_xai_modality_shapley import sha256_of_file


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_plan(region, plan, genome):
    sites = read_sites(region).set_index("dmr")
    require(plan.dmr.is_unique and set(plan.dmr) == set(sites.index), "Missing/repeated IDs")
    original = sites.loc[plan.dmr]
    np.testing.assert_array_equal(original.chr.values, plan.chr.values)
    np.testing.assert_array_equal(original.center.values, plan.center.values)
    np.testing.assert_array_equal(plan.center - RADIUS, plan.segment_start)
    # Independent overlap test against all calls, including other bins.
    for chrom, sub in plan.groupby("chr"):
        d = original[original.chr == chrom]
        left = np.sort(np.minimum(d.start, d.center-RADIUS))
        right = np.sort(np.maximum(d.end, d.center+RADIUS+1))
        s = sub.loc[sub.control_n_cpg > 0, "control_start"].values
        np.testing.assert_array_equal(left.searchsorted(s+WIDTH), right.searchsorted(s, side="right"))
    expected = []
    for row in plan.itertuples():
        for ctrl in (False, True):
            if ctrl and not row.control_n_cpg:
                continue
            start = row.control_start if ctrl else row.segment_start
            count = row.control_n_cpg if ctrl else row.n_cpg
            require(row.window_start <= start and start+WIDTH < row.window_start+LENGTH,
                    f"Out of range: {row.dmr}")
            sequence = genome["chr"+row.chr][start:start+WIDTH+1].seq.upper()
            require(sequence.count("CG") == count, f"Reference mismatch: {row.dmr}")
            if not ctrl:
                pos = sequence.find("CG")
                while pos >= 0:
                    expected.append(start + pos)
                    pos = sequence.find("CG", pos+2)
    return np.array(expected)


def check_files(directory, head, plan, expected):
    dmr, control, positions = [pd.read_csv(directory/name, dtype={"chr": str}) for name in files(head)]
    eligible = plan[plan.n_cpg > 0]
    matched = plan[plan.control_n_cpg > 0]
    for col in plan.columns:
        np.testing.assert_array_equal(dmr[col], eligible[col])
    np.testing.assert_array_equal(control.paired_dmr, matched.dmr)
    np.testing.assert_array_equal(control.segment_start, matched.control_start)
    np.testing.assert_array_equal(control.n_cpg, matched.control_n_cpg)
    np.testing.assert_array_equal(control.window_id, matched.window_id)
    np.testing.assert_array_equal(control.chr, matched.chr)
    np.testing.assert_array_equal(positions.pos, expected)
    for col in ("dmr", "chr", "center"):
        np.testing.assert_array_equal(positions[col], np.repeat(eligible[col].values, eligible.n_cpg))
    scores = [k for k in dmr if k.startswith(("phi_", "inter_"))]
    require(len(scores) == 10, "Expected four Shapley values and six pairwise interactions")
    for frame in (dmr, control):
        require(np.isfinite(frame[scores].values).all(), "Non-finite attribution")
    phi = [k for k in scores if k.startswith("phi_")]
    means = positions.groupby("dmr", sort=False)[phi].mean()
    np.testing.assert_allclose(means.values, dmr[phi].values, rtol=2e-5, atol=2e-5)
    return dmr, control, scores


def compare(dmr, control, scores, group, head):
    # The same prediction can serve multiple DMR IDs. Average paired observations
    # within each window before giving each window equal weight.
    pair = dmr.loc[dmr.match == "exact"].set_index("dmr")
    ctrl = control.set_index("paired_dmr").loc[pair.index]
    for subset, subset_mask in [
            ("all_exact", np.ones(len(pair), dtype=bool)),
            ("no_training_overlap_exact", ~pair.pool6_overlap.str.contains("train")
                                         & ~pair.mix50_overlap.str.contains("train"))]:
        windows = pair.loc[subset_mask, "window_id"]
        if windows.empty:
            continue
        a = pair.loc[windows.index, scores].abs().groupby(windows).mean()
        b = ctrl.loc[windows.index, scores].abs().groupby(windows).mean()
        for k in scores:
            yield dict(group=group, head=head, subset=subset, score=k,
                       n_ids=len(windows), n_windows=len(a), mean_abs_dmr=a[k].mean(),
                       mean_abs_control=b[k].mean(), mean_difference=(a[k]-b[k]).mean(),
                       fraction_dmr_higher=(a[k] > b[k]).mean())


def audit(root, plan_only=False):
    genome = Fasta("/data2st1/junyi/ref/GRCm38.p6.genome.fa", rebuild=False)
    stats, comparisons, coverage, excluded = [], [], [], []
    model_hash = sha256_of_file(CKPT)
    for region in REGIONS:
        path = root/f"{region}.plan.csv"
        plan = pd.read_csv(path, dtype={"chr": str})
        expected = check_plan(region, plan, genome)
        coverage.append(dict(region=region, ids=len(plan), windows=plan.window_id.nunique(),
                             multi_dmr_windows=(plan.groupby("window_id").size() > 1).sum(),
                             scorable=(plan.n_cpg > 0).sum(), positions=len(expected),
                             **plan.match.value_counts().to_dict()))
        excluded.append(plan.loc[plan.n_cpg == 0].assign(region=region))
        print("Validated reference and plan", coverage[-1], flush=True)
        if plan_only:
            continue
        for cond in ("MC", "MW"):
            group = f"{region}_{cond}"
            directory = root/group
            meta = json.loads((directory/"manifest.json").read_text())
            require(meta["sha256"] == model_hash and meta["plan"] == sha256_of_file(path)
                    and meta["group"] == group, f"Manifest mismatch: {group}")
            for head in HEADS:
                dmr, control, scores = check_files(directory, head, plan, expected)
                comparisons.extend(compare(dmr, control, scores, group, head))
                stats.append(dict(group=group, head=head, dmrs=len(dmr), controls=len(control),
                                  positions=len(expected), checkpoint_sha256=model_hash))
                print("Verified", group, head, len(dmr), flush=True)
    pd.DataFrame(coverage).to_csv(root/"coverage.csv", index=False)
    pd.concat(excluded).to_csv(root/"no_cpg.csv", index=False)
    if not plan_only:
        pd.DataFrame(comparisons).to_csv(root/"paired_window_summary.csv", index=False)
        pd.DataFrame(stats).to_csv(root/"verified.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    audit(args.root, args.plan_only)
