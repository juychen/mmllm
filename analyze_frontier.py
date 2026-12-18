#!/usr/bin/env python
"""Trace the island/outside frontier for several WG fine-tune arms.

For each arm, relative to pool6 (same windows, same mask seed -> SST identical):

    d_in  = R2_island(arm) - R2_island(pool6)     (negative: forgetting)
    d_out = R2_outside(arm) - R2_outside(pool6)   (positive: transfer)
    eff   = d_out / (-d_in)                       (outside points per island point)
    w*    = d_out / (d_out - d_in)                (island share at which arm == pool6)

An arm with a higher `eff` sits further inside the frontier: it buys more outside
gain per island drop. `w*` says how much you must care about islands before the
arm stops being worth it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

HEAD = {0: "5mC", 1: "5hmC"}


def load_arm(d: Path, tag: str):
    z = np.load(d / f"{tag}_test_hole50.npz")
    sse, sst, npos, cluster = z["sse"], z["sst"], z["npos"], z["cluster"]
    uc, inv = np.unique(cluster, return_inverse=True)
    out_sse = np.zeros((sse.shape[0], uc.size))
    out_sst = np.zeros((sst.shape[0], uc.size))
    for h in range(sse.shape[0]):
        np.add.at(out_sse[h], inv, sse[h])
        np.add.at(out_sst[h], inv, sst[h])
    return out_sse, out_sst


def r2(sse, sst):
    return 1.0 - sse.sum() / sst.sum()


def boot_delta(a, b, n_boot=4000, seed=11):
    rng = np.random.default_rng(seed)
    n = a[0].size
    idx = rng.integers(0, n, size=(n_boot, n))
    sa, st, sb = a[0], a[1], b[0]
    sse_a = sa[idx].sum(1)
    sse_b = sb[idx].sum(1)
    sst_b = st[idx].sum(1)
    return (1 - sse_a / sst_b) - (1 - sse_b / sst_b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--island", default="deliverables/genomewide_2026-12-03/bootstrap_island")
    ap.add_argument("--outside", default="deliverables/genomewide_2026-12-03/bootstrap_outside")
    ap.add_argument("--tags", default="pool6,G,M,Q")
    ap.add_argument("--ref", default="pool6")
    ap.add_argument("--out", default="deliverables/genomewide_2026-12-03/wgft_frontier_2026-12-08.md")
    opts = ap.parse_args()
    tags = opts.tags.split(",")
    arms = [t for t in tags if t != opts.ref]

    isl = {t: load_arm(Path(opts.island), t) for t in tags}
    out = {t: load_arm(Path(opts.outside), t) for t in tags}

    L = ["# WG 微调：岛内/岛外取舍前沿（2026-12-08）\n",
         f"参考 = {opts.ref}；所有臂同窗、同一 mask seed 2007、hole50。"
         "`d_in` 为岛内 test 的变化（负=遗忘），`d_out` 为岛外 test 的变化（正=迁移）。\n"]

    for h in (0, 1):
        L.append(f"\n## {HEAD[h]}\n")
        L.append("| arm | 岛内 R² | d_in | 岛外 R² | d_out | 效率 d_out/(-d_in) | 临界岛内权重 w* |")
        L.append("|---|---|---|---|---|---|---|")
        base_in = r2(isl[opts.ref][0][h], isl[opts.ref][1][h])
        base_out = r2(out[opts.ref][0][h], out[opts.ref][1][h])
        rows = []
        for a in arms:
            ri = r2(isl[a][0][h], isl[a][1][h])
            ro = r2(out[a][0][h], out[a][1][h])
            din, dout = ri - base_in, ro - base_out
            eff = dout / (-din) if din < 0 else float("inf")
            wstar = dout / (dout - din) if (dout - din) != 0 else float("nan")
            rows.append((a, ri, din, ro, dout, eff, wstar))
            L.append(f"| {a} | {ri:.4f} | {din:+.4f} | {ro:.4f} | {dout:+.4f} | "
                     f"{eff:.1f} | {wstar:.2f} |")
        L.append(f"| {opts.ref} | {base_in:.4f} | — | {base_out:.4f} | — | — | — |")
        best = max(rows, key=lambda r: r[5])
        L.append(f"\n效率最高：**{best[0]}**（{best[5]:.1f}）。\n")

        L.append("| 对比 | ΔR² 岛内 | ΔR² 岛外 |")
        L.append("|---|---|---|")
        pairs = [(a, b) for i, a in enumerate(arms) for b in arms[i + 1:]]
        for a, b in pairs:
            di = r2(isl[a][0][h], isl[a][1][h]) - r2(isl[b][0][h], isl[b][1][h])
            do = r2(out[a][0][h], out[a][1][h]) - r2(out[b][0][h], out[b][1][h])
            ci = boot_delta((isl[a][0][h], isl[a][1][h]), (isl[b][0][h], isl[b][1][h]))
            co = boot_delta((out[a][0][h], out[a][1][h]), (out[b][0][h], out[b][1][h]))
            li, hi = np.percentile(ci, [2.5, 97.5])
            lo2, hi2 = np.percentile(co, [2.5, 97.5])
            L.append(f"| {a} − {b} | {di:+.4f} [{li:+.4f}, {hi:+.4f}] | "
                     f"{do:+.4f} [{lo2:+.4f}, {hi2:+.4f}] |")
        L.append("")

    L.append("\n## 怎么用这张表\n")
    L.append("- 只关心「每付一个岛内点换多少岛外点」→ 看**效率**列，越大越靠前沿内侧。\n")
    L.append("- 要选一个交付 → 先写死岛内权重 w（下游任务决定），再取该 w 下 `w·d_in + (1−w)·d_out` 最大的臂；"
             "`w*` 是该臂与 pool6 打平的临界点。\n")
    L.append("- 置信区间是按窗 bootstrap，只含评测抽窗误差；每臂仍只有 1 个 seed，训练方差未测。\n")

    Path(opts.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
