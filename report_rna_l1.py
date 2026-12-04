#!/usr/bin/env python
"""Render the README for the per-cell-type RNA track collection."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

L1_ORDER = ["Glut", "GABA", "Astrocyte", "Microglia", "Oligo", "OPC",
            "Vascular", "Epen", "Immune"]
GROUPS = ["AMY_MC", "AMY_MW", "HPF_MC", "HPF_MW", "PFC_MC", "PFC_MW"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data2st1/junyi/output/rna1112")
    ap.add_argument("--dir", default="/home/junyichen/code/mmllm/deliverables/rna_l1_tracks")
    ap.add_argument("--barcode-summary", default="/data2st2/junyi/output/sn0615/l1_barcodes/summary.tsv")
    args = ap.parse_args()

    man = pd.read_csv(os.path.join(args.dir, "manifest.tsv"), sep="\t")
    summ = json.load(open(os.path.join(args.dir, "summary.json")))
    mk = json.load(open(os.path.join(args.dir, "marker_check.json")))
    bc = pd.read_csv(args.barcode_summary, sep="\t")

    L = []
    L.append("# 分细胞类型（L1）RNA bigWig 轨道\n")
    L.append(f"共 **{len(man)}** 条轨道：`{args.root}/l1_tracks/{{REGION}}_{{COND}}_{{L1}}_track.bw`"
             f"（6 组 = 3 脑区 × 2 条件，每组 9 个 L1 细胞类型），"
             f"总大小 {man['size_MB'].sum()/1024:.1f} GB，bin = 25 bp，CPM 归一化。\n")
    L.append("与 `atac1112/l1_tracks/` 的 52 条 L1 ATAC 轨命名/粒度完全对应（RNA 侧 54 条："
             "ATAC 侧缺 HIP 的 Immune 两轨，因为那两组没有 Immune 细胞）。\n")

    L.append("## 来源\n")
    L.append("- 输入 BAM：`/data2st2/junyi/output/sn0615/BULK_{AMY,HPF,PFC}/{REG}_{COND}.bam`"
             "（4 只鼠 `samtools merge` 的 cellranger 产物，保留 `CB` 与 `RG` 标签）。\n")
    L.append("- 细胞标签：`/data2st2/junyi/output/sn0615/sample_barcodes/{sample}/{REGION}_{L2}_barcodes.csv`"
             "（41 个 L2 类），按 `atac1112/3REGIONS_5mc_new.h5ads` 里 `celltype.L2 → celltype.L1_ct`"
             " 的确定映射折叠成 9 个 L1（每个 L2 100% 单属一个 L1）。\n")
    L.append("- 映射脚本 `make_l1_barcode_map.py` → `/data2st2/junyi/output/sn0615/l1_barcodes/`"
             "（54 个 `{REGION}_{COND}_{L1}.txt` + `summary.tsv`）。\n")
    L.append("- 计数：`rna_l1_coverage.c`（单遍流式扫描，按 `(RG sample, CB)` 路由到 L1，"
             "每 read block 对重叠 bin +1，与 deeptools 语义一致）+ `rna_l1_bins_to_bw.py` 写 bigWig。\n")

    L.append("## 与 deeptools 的一致性\n")
    L.append("`bamCoverage --binSize 25 --normalizeUsing CPM` 的原始语义被复现：只跳 unmapped(0x4)、"
             "secondary/supplementary/duplicate 计入、CIGAR 的 N 不覆盖、每个 block 对重叠 bin **+1**。"
             "在同一 BAM 的 300 kb 区域上，用本流程的“全部 barcode”计数与既有 bulk bw 对比 "
             "`corr = 0.99995`、`cv = 0.0164`；写成 bw 时用 `value = count × k`，"
             "`k = median(bulk / ΣL1)` 逐组标定（因 ΣL1 只含 barcoded reads）。\n")

    L.append("## 质控 1：Σ9 条 L1 ≈ 原 bulk\n")
    L.append("| 组 | k | Pearson(chr8) | Pearson(chr19) | 覆盖碱基占比 ΣL1/bulk (chr19) |\n|---|---|---|---|---|")
    for g in GROUPS:
        if g not in man["group"].values:
            continue
        v = json.load(open(os.path.join(args.root, "l1_tracks", f"{g}_validation.json")))
        sc = summ[g].get("scale", {})
        k = sc.get("scale") or sc.get("diag", {}).get("median_ratio") or float("nan")
        c19 = v["chroms"]["chr19"]
        covfrac = c19["sumL1_nonzero_frac"] / c19["bulk_nonzero_frac"]
        L.append(f"| {g} | {k:.4g} | {v['chroms']['chr8']['sumL1_vs_bulk_pearson']:.4f} | "
                 f"{c19['sumL1_vs_bulk_pearson']:.4f} | {covfrac*100:.1f}% |")

    L.append("\n## 质控 2：各 L1 在 bulk 中的信号份额\n")
    L.append("| 组 | " + " | ".join(L1_ORDER) + " |\n|---|" + "---|" * len(L1_ORDER))
    for g in GROUPS:
        if g not in man["group"].values:
            continue
        L.append(f"| {g} | " + " | ".join(f"{summ[g]['signal_share'][l1]*100:.2f}%" for l1 in L1_ORDER) + " |")

    L.append("\n## 质控 3：marker 基因特异性\n")
    L.append("20 个 marker（`/data2st1/junyi/ref/marker_genes_body_prom2kb.bed`）在 6 组上取平均："
             "每个 marker 的富集 = 该 L1 轨在基因体+启动子 2 kb 上的均值 / 该轨在 chr8+chr19 上的背景均值。"
             "下表的 rank 指“对应细胞类型的轨在这 9 条轨里排第几”。\n")
    L.append("| 组 | 排第 1 | 平均 rank | 参与 marker 数 |\n|---|---|---|---|")
    for g in GROUPS:
        if g not in mk["summary"]:
            continue
        s = mk["summary"][g]
        L.append(f"| {g} | {s['n_rank1']}/{s['n_markers']} | {s['mean_rank']:.2f} | {s['n_markers']} |")

    rows = mk["summary"][GROUPS[0]]["rows"] if GROUPS[0] in mk["summary"] else []
    if rows:
        L.append("\n每组未排第 1 的 marker：\n")
        for g in GROUPS:
            if g not in mk["summary"]:
                continue
            bad = [r for r in mk["summary"][g]["rows"] if r["rank"] != 1]
            if bad:
                L.append("- " + g + "：" + "；".join(
                    f"{r['gene']}（期望 {r['expected']}，rank {r['rank']}，最高是 {r['top']}）" for r in bad))

    L.append("\n## 细胞数（barcode 数，去重 union）\n")
    L.append("| 组 | " + " | ".join(L1_ORDER) + " |\n|---|" + "---|" * len(L1_ORDER))
    for g in GROUPS:
        sub = bc[bc["group"] == g]
        d = dict(zip(sub["L1"], sub["n_unique_barcodes"]))
        L.append(f"| {g} | " + " | ".join(str(int(d.get(l1, 0))) for l1 in L1_ORDER) + " |")

    L.append("\n## 使用\n")
    L.append("```python\nimport pyBigWig\nbw = pyBigWig.open('/data2st1/junyi/output/rna1112/l1_tracks/AMY_MC_Glut_track.bw')\n"
             "bw.values('chr8', 50000000, 50001000)  # 25 bp bins -> 40 个值, CPM\n```\n")
    L.append("接进 pool6 时注意：`data.py` 对 RNA 做**逐窗口 minmax**（`rna_scaling=minmax`），"
             "所以绝对标度不影响输入；但若要和 bulk 轨混用，请保持同一 k。\n")

    L.append("## 局限\n")
    L.append("- barcode 在不同鼠/样本间会撞车，本流程按 union 处理；组内约 0.2% 的 barcode 同时落在 >1 个 L1"
             "（AMY_MC 组内 90 个）。\n")
    L.append("- 3 个样本目录（`MC25B_AMY_yunzhun` / `MW22B_AMY_yunzhun` / `MW22B_HPF_yunzhun`）的 @RG SM 被改名，"
             "靠 token+batch 兜底匹配。\n")
    L.append("- 细胞很少的类（Epen、Immune，多数组 <50 个 barcode）只宜定性使用。\n")
    L.append("- 单条 L1 vs bulk 的 Pearson 天然偏低（例如 Glut 只占 65%），这是组成差异不是实现问题；"
             "验收应看 ΣL1 vs bulk。\n")
    L.append("- marker 里 `Slc17a6`（VGLUT2）在 HPF/PFC 的 snRNA 里本身几乎不表达，它在所有轨上都接近背景，"
             "所以经常不排第 1（rank 6–7），不代表轨道有问题；反而说明小细胞类型（Epen）在小样本下有噪声。\n")
    L.append("- Vascular 类 marker（Acta2/Flt1/Kcnj8/Lum）的绝对富集低（这些基因在 snRNA 里拷贝数低），"
             "多数组里 Vascular 轨排第 1，个别组被 Astrocyte/Epen/Immune 顶掉（这些基因在那些细胞里也有基础表达）；"
             "同理 `Cd74` 会同时落在 Immune/Vascular 上。判读时看“对应轨是否在行内最高”，不要看绝对倍数。\n")
    L.append("- 总览图 `deliverables/rna_l1_tracks/fig_rna_l1_overview.png`；逐轨清单 `manifest.tsv`"
             "（含 barcode 数、assigned reads、信号份额、ΣL1-vs-bulk Pearson）。\n")

    out = os.path.join(args.dir, "README_rna_l1.md")
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
