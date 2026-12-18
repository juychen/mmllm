#!/usr/bin/env python
"""Paired, cluster-bootstrap comparison of two WG fine-tune arms.

Reads the per-window SSE/SST dumps written by bootstrap_wgft_compare.py and
answers one question with numbers instead of adjectives:

    is arm X better than arm Y, and by how much, on a metric we can defend?

Because every model is scored on the same windows with the same mask seed,
SST is identical across models, so

    dR2(A,B) = (SSE_B - SSE_A) / SST

is exact for the evaluated draw. Uncertainty comes only from *which windows*
you happen to hold out, so we bootstrap whole windows (not positions) and report
a 95% interval. Training-run variance is NOT captured here (n = 1 run per arm);
that needs replicate seeds and is reported separately as "unknown".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HEAD = {0: "5mC", 1: "5hmC"}


def load(npz: Path):
    z = np.load(npz)
    return z["sse"], z["sst"], z["npos"], z["cluster"]


def per_cluster(sse, sst, npos, cluster):
    """Sum SSE/SST/positions per window so the bootstrap resamples windows."""
    uc, inv = np.unique(cluster, return_inverse=True)
    out_sse = np.zeros((sse.shape[0], uc.size))
    out_sst = np.zeros((sst.shape[0], uc.size))
    out_n = np.zeros(uc.size)
    for h in range(sse.shape[0]):
        np.add.at(out_sse[h], inv, sse[h])
        np.add.at(out_sst[h], inv, sst[h])
    np.add.at(out_n, inv, npos)
    return out_sse, out_sst, out_n, uc


def r2(sse, sst):
    return 1.0 - sse.sum(axis=-1) / sst.sum(axis=-1)


def boot_delta(a, b, n_boot=10000, seed=11):
    """(sse_a, sst_a) vs (sse_b, _) -> bootstrap of dR2 = R2_a - R2_b."""
    rng = np.random.default_rng(seed)
    n = a[0].size
    idx = rng.integers(0, n, size=(n_boot, n))
    sa, st, sb = a[0], a[1], b[0]
    sse_a = sa[idx].sum(1)
    sse_b = sb[idx].sum(1)
    sst_b = st[idx].sum(1)
    return 1.0 - sse_a / sst_b - (1.0 - sse_b / sst_b)


def fmt(x):
    return f"{x:+.4f}"


def analyse(d: Path, tags, out_lines, title, label):
    data = {}
    for t in tags:
        sse, sst, npos, cluster = load(d / f"{t}_test_hole50.npz")
        data[t] = per_cluster(sse, sst, npos, cluster)
    out_lines.append(f"\n### {title}\n")
    n_win = data[tags[0]][0].shape[-1]
    out_lines.append(f"windows(cluster) = {n_win}\n")
    out_lines.append("| head | model | pooled R² | ρ-agnostic n |")
    out_lines.append("|---|---|---|---|")
    for h in (0, 1):
        for t in tags:
            sse, sst, n, _ = data[t]
            out_lines.append(
                f"| {HEAD[h]} | {t} | {r2(sse[h], sst[h]):.4f} | {int(n.sum())} |")
    out_lines.append("")
    out_lines.append("| head | comparison | ΔR² (95% cluster-bootstrap CI) |")
    out_lines.append("|---|---|---|")
    pairs = [("pool6", tags[1]), ("pool6", tags[2]), (tags[2], tags[1])]
    res = {}
    for h in (0, 1):
        for x, y in pairs:
            ax, ay = data[x], data[y]
            d = r2(ax[0][h], ax[1][h]) - r2(ay[0][h], ay[1][h])
            bd = boot_delta((ax[0][h], ax[1][h]), (ay[0][h], ay[1][h]))
            lo, hi = np.percentile(bd, [2.5, 97.5])
            res[(h, x, y)] = (d, lo, hi)
            out_lines.append(
                f"| {HEAD[h]} | {x} − {y} | {fmt(d)}  [{fmt(lo)}, {fmt(hi)}] |")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--island", default="deliverables/genomewide_2026-12-03/bootstrap_island")
    ap.add_argument("--outside", default="deliverables/genomewide_2026-12-03/bootstrap_outside")
    ap.add_argument("--tags", default="pool6,G,M")
    ap.add_argument("--out", default="deliverables/genomewide_2026-12-03/wgft_quantified_2026-12-08.md")
    opts = ap.parse_args()
    tags = opts.tags.split(",")

    lines = ["# WG 微调的量化判据（2026-12-08）\n",
             "同一批 test 窗、mask seed 2007、hole50；每臂一个 checkpoint。"
             "ΔR² 为同窗配对差，区间来自**按窗口**重抽样（Windows 为单位，避免把窗内相关位置当成独立样本）。\n"]
    ri = analyse(Path(opts.island), tags, lines, "岛内 test（cCRE 岛，7,412 窗 × 6 组）", "island")
    ro = analyse(Path(opts.outside), tags, lines, "岛外 test（3,000 全基因组 tile × 6 组 = 18,000 行）", "outside")

    lines.append("\n### 单点判据：兑换比与临界权重\n")
    lines.append("把「岛内一个 R² 点值多少岛外 R² 点」写成 λ（λ=1 即两者等值）。"
                 "M 优于 G 需要：\n")
    lines.append("```\nΔU = ΔU_out + λ·ΔU_in > 0\n```\n")
    for h in (0, 1):
        din = ri[(h, "M", "G")][0]
        dout = ro[(h, "M", "G")][0]
        lam = -dout / din if din else float("nan")
        lines.append(f"- **{HEAD[h]}**：岛内 {fmt(din)}，岛外 {fmt(dout)} → 临界 λ = **{lam:.2f}**")
    lines.append("")
    lines.append("读法：λ = 1 表示「岛内掉 1 个点」与「岛外涨 1 个点」等值（即你认为两边一样重要）。"
                 "临界 λ 远大于 1 → 只有当你极其看重岛外、几乎不在乎岛内时，纯 WG 才更划算。\n")
    lines.append("### 训练方差：还没测\n")
    lines.append("上面的区间只覆盖**评测集抽样**，不覆盖**训练随机性**。每臂目前只跑了 1 个 seed，"
                 "所以 ±.001 量级的两臂差异不能叫显著。要把它变成可判定的量，需要 "
                 "同配方 2–3 个 seed 重复训练，用 seed 间标准差作为误差棒再比较。\n")

    Path(opts.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
