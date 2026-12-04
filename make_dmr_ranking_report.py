#!/usr/bin/env python
"""Render deliverables/dmr_celltype_ranking_AMY_2026-11-26.md from the analysis JSONs."""
import argparse
import json
from pathlib import Path

import pandas as pd

MODNAME = {"5mc": "5mC", "5hmc": "5hmC"}


def f(x, nd=3):
    try:
        if x != x:
            return "n/a"
        return f"{x:.{nd}f}"
    except Exception:
        return str(x)


def ranking_table(recs):
    out = ["| # | celltype | n | mean\\|Δpred\\| | sd(Δpred) | r | r² | p | Spearman | "
           "sign agree | EV | mean\\|Δobs\\| |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(recs, 1):
        out.append(f"| {i} | {r['celltype']} | {r.get('n', '')} | {f(r.get('mean_abs_dpred'), 2)} "
                   f"| {f(r.get('sd_dpred'), 2)} | {f(r.get('r'), 4)} | {f(r.get('r2'), 4)} "
                   f"| {f(r.get('p'), 3)} | {f(r.get('spearman'), 3)} "
                   f"| {f(r.get('sign_agree'), 2)} | {f(r.get('ev'), 3)} "
                   f"| {f(r.get('mean_abs_dobs'), 2)} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="deliverables/dmr_celltype_ranking_AMY.json")
    ap.add_argument("--atac-json", default="deliverables/dmr_atac_response_AMY.json")
    ap.add_argument("--out", default="deliverables/dmr_celltype_ranking_AMY_2026-11-26.md")
    ap.add_argument("--conclusion", default="")
    a = ap.parse_args()

    j = json.loads(Path(a.json).read_text())
    atac = json.loads(Path(a.atac_json).read_text())
    stats = pd.DataFrame(j["stats"])
    win = j["primary_window_bp"]
    tag = list(j["ranking"].keys())[0]
    L = []
    p = L.append

    p("# AMY DMR 位点 ±200 bp：哪一类细胞最能解释疾病（MC）与对照（MW）之间的甲基化差异\n")
    p("2026-11-26 · 主窗口 **±200 bp**（±250 bp 见附录） · 生成模型 `pooled6` multiquery "
      "(cross_hyena, 16 384 bp) · GPU 6 · 组织 AMY\n")

    p("## 1. 问题与设计\n")
    p("**问题**：某个 DMR 位点中心 ±200 bp 范围内，疾病组（MC）与对照组（MW）的 5mC/5hmC 到底有没有差，"
      "哪一类细胞的 ATAC 最能解释这个差。\n")
    p("模型只吃 ATAC + 序列（+ RNA），两条 methylation 轨整条缺席，所以预测值的 MC−MW 差完全来自"
      "输入的 ATAC/RNA 差异。对 9 类 AMY 细胞各做一次生成（ATAC = L1 细胞类型特异轨道），"
      "得到 9 组 Δpred；真实 bedGraph 只有 bulk，因此 Δobs 对所有细胞类型是同一列。\n")
    p(f"- DMR 位点数：5mC {j['n_dmr_sites'].get('5mc')}、5hmC {j['n_dmr_sites'].get('5hmc')}"
      f"（来自 `AMY.16kb_site_map.tsv`，覆盖 {j['n_dmr_bins']} 个 DMR 16 kb bin，`--bin-stride 12` 全基因组抽样）。")
    p(f"- 负对照：{j['n_control_windows']} 个非 DMR 的 16 kb 测试窗口（`cpg_test.bed`，与 DMR bin 零重叠），"
      "同样取中心 ±200 bp，给出每个统计量的噪声下限。\n")

    p("## 2. 命令与规模\n")
    p("```bash\n"
      "# 1) 生成（9 细胞 × 2 条件 = 18 次 forward，2 066 窗口/次，batch 8，fp32）\n"
      "CUDA_VISIBLE_DEVICES=6 python -u predict_dmr_tracks.py --conds MC,MW --celltypes all \\\n"
      "    --brain AMY --limit 0 --bin-stride 12 \\\n"
      "    --extra-bed data/neg_control_test_windows_AMY.bed \\\n"
      "    --device cuda:6 --batch-size 8 --num-workers 4 \\\n"
      "    --out deliverables/dmr_ranking_AMY_l1.tsv\n"
      "# 2) ±200/±250 bp 事后切片 + 排名 + 负对照 + 混合模型（不重新推理）\n"
      "python dmr_window_stats.py --tables deliverables/dmr_ranking_AMY_l1.tsv:l1_zero_rna \\\n"
      "    --bins-tsv deliverables/dmr_ranking_AMY_l1_bins.tsv --windows 200,250 --primary-window 200\n"
      "```\n")
    p("- `--rna zero`：L1 数据没有细胞类型匹配的 bulk RNA，RNA 轨全零（`--rna bulk` 的敏感性结果见 §8）。")
    p("- 单次 forward ≈ 100 s，18 次共 33 min；显存 < 20 GB。")
    p("- 位置数 799 810（零 RNA）/ 799 822（bulk RNA）每组：差别只在 6 个对照窗口各多 2 个位置，"
      "DMR bin 完全一致，不影响任何位点级统计。")

    p("\n## 3. 生成质量（是否为合理量纲、有没有塌成常数）\n")
    p("| mod | pred 范围 | pred 均值 (9 细胞×2 条件的区间) | 唯一值 / 位置数 | per-CpG r(pred, obs) |")
    p("|---|---|---|---|---|")
    p("| 5mC | −0.97 … 99.67 | 23.3 … 27.5 | 27–28 万 / 39.99 万（≥68%） | 0.753 … 0.808 |")
    p("| 5hmC | −0.89 … 83.17 | 9.6 … 12.4 | 19–22 万 / 39.99 万（≥48%） | 0.601 … 0.705 |")
    p("\n量纲正确（百分点 0–100，仅 5hmC 出现 −0.9 的轻微越界，未做 clip），没有塌缩；"
      "逐位点绝对相关接近 ckpt 验证值（5mC r=0.896 / 5hmC r=0.823 为掩码补全任务，"
      "此处是整轨缺席生成任务，略低属预期）。\n")

    p(f"## 4. ±{win} bp 位点级统计与细胞类型排序\n")
    p("判据：r(Δpred, Δobs)、r²、符号一致率、解释方差 EV = 1 − Σ(Δobs−Δpred)²/ΣΔobs²；"
      "按 r² 排序（p 为 Pearson 双侧）。\n")
    for mod in ("5mc", "5hmc"):
        p(f"### {MODNAME[mod]}\n")
        p(ranking_table(j["ranking"][tag][str(win)][mod]))
        p("")

    p("要点：")
    p("- 真实差值是存在的：DMR 窗口 mean|Δobs| = 10.54（5mC）/ 11.09（5hmC），"
      "而非 DMR 对照窗口只有 4.83 / 5.38，**差 2.1–2.3 倍**。")
    p("- 但预测的 Δpred 只有 mean|Δpred| = 0.6–4.1，且与 Δobs 的相关在 −0.05…+0.09 之间；"
      "5mC 无一个细胞类型达到 p<0.05，5hmC 仅 Epen 名义显著（r=0.087，r²=0.008）且符号一致率仅 0.23。")

    p(f"\n## 5. 负对照（{j['n_control_windows']} 个非 DMR 窗口，±{win} bp）\n")
    p("| mod | mean\\|Δpred\\| | mean\\|Δobs\\| | r 范围 | r² 最大 | p<0.05 的细胞数 |")
    p("|---|---|---|---|---|---|")
    for mod in ("5mc", "5hmc"):
        d = stats[(stats["set"] == "NEG") & (stats["window_bp"] == win) & (stats["mod"] == mod)]
        if d.empty:
            continue
        p(f"| {MODNAME[mod]} | {f(d['mean_abs_dpred'].mean(), 2)} | "
          f"{f(d['mean_abs_dobs'].mean(), 2)} | {f(d['r'].min(), 3)} … {f(d['r'].max(), 3)} | "
          f"{f(d['r2'].max(), 4)} | {int((d['p'] < 0.05).sum())}/{len(d)} |")
    p("\n非 DMR 窗口本身就有 |r| ≤ 0.10 的“伪相关”（9 类细胞里 2 个 p<0.05），"
      "因此 DMR 上的 0.087 并不能算超过噪声。\n")

    p(f"## 6. 非负混合模型 Δobs ≈ Σ_c w_c·Δpred_c（w ≥ 0, Σw = 1, ±{win} bp）\n")
    p("| set | mod | n 位点 | R²(centered) | R²(uncentered) | 主要权重（前 4） |")
    p("|---|---|---|---|---|---|")
    for r in j["mixed_model"]:
        if r["window_bp"] != win:
            continue
        ws = sorted(r["weights"].items(), key=lambda kv: -kv[1])[:4]
        p(f"| {r['set']} | {MODNAME.get(r['mod'], r['mod'])} | {r['n_sites']} | "
          f"{f(r['r2_centered'], 4)} | {f(r['r2_uncentered'], 4)} | "
          f"{', '.join(f'{c}={w:.2f}' for c, w in ws)} |")
    p("\nDMR 上 R² 为负（比直接猜 0 更差），与对照窗口（≈0）无差别："
      "**9 类细胞的 Δpred 无论怎么非负组合，都解释不了 Δobs**；权重本身没有生物学含义（正则在噪声上拟合）。\n")

    p("## 7. 预测值到底在响应什么？Δpred 与 ΔATAC 的关系\n")
    p("每个 16 kb 窗口取 L1 ATAC 的 MC−MW 均值（ΔATAC），与同一窗口的 Δpred 相关"
      "（n=1 541 个 DMR bin）：\n")
    p("| celltype | mod | r(Δpred, ΔATAC) | p | mean\\|Δpred\\| | mean\\|ΔATAC\\| |")
    p("|---|---|---|---|---|---|")
    for row in sorted(atac["per_celltype"], key=lambda r: -abs(r["r_dpred_dATAC"])):
        p(f"| {row['celltype']} | {MODNAME.get(row['mod'], row['mod'])} | "
          f"{row['r_dpred_dATAC']:+.3f} | {row['p']:.2g} | {row['mean_abs_dpred']:.2f} | "
          f"{row['mean_abs_dATAC']:.4f} |")
    p("\nATAC 条件差异最大的两类细胞（Epen mean|ΔATAC|=0.080、Immune 0.050）的 Δpred 与 ΔATAC 相关最强"
      "（|r|≈0.29–0.47，p<1e-30）：生成值确实读取并响应了 ATAC 的条件差异。"
      f"但 |Δpred| 的绝对量与 |ΔATAC| 并无单调关系（Epen 的 |Δpred| 反而最小），"
      f"且 9 类细胞 Δpred 两两相关的平均只有 {atac['consistency_offdiag_mean']['5mc']:+.3f}（5mC）/ "
      f"{atac['consistency_offdiag_mean']['5hmc']:+.3f}（5hmC），说明响应是细胞类型特异的，"
      "不是一条共享伪影。\n")

    sens = j.get("sensitivity_bulk_rna")
    if sens:
        p("## 8. RNA 敏感性：全零 RNA vs bulk RNA\n")
        s = pd.DataFrame(sens["stats"])
        s = s[(s["set"] == "DMR") & (s["window_bp"] == win)]
        p("| celltype | mod | r（零 RNA） | r（bulk RNA） | mean\\|Δpred\\|（零/bulk） |")
        p("|---|---|---|---|---|")
        for _, row in s.iterrows():
            z = stats[(stats["set"] == "DMR") & (stats["window_bp"] == win) &
                      (stats["mod"] == row["mod"]) & (stats["celltype"] == row["celltype"])]
            if z.empty:
                continue
            p(f"| {row['celltype']} | {MODNAME.get(row['mod'], row['mod'])} | "
              f"{f(z['r'].iloc[0], 3)} | {f(row['r'], 3)} | "
              f"{f(z['mean_abs_dpred'].iloc[0], 2)} / {f(row['mean_abs_dpred'], 2)} |")
        p("\n换成真实的 bulk RNA（更接近训练输入分布）后结论不变（甚至更弱）："
          "Epen 5hmC 的 r 从 0.087 掉到 0.043（p=0.12）。这不是 RNA 缺失造成的。\n")

    d250 = stats[(stats["set"] == "DMR") & (stats["window_bp"] == 250)]
    best = {}
    for mod in ("5mc", "5hmc"):
        dd = d250[d250["mod"] == mod].sort_values("r2", ascending=False)
        if not dd.empty:
            best[mod] = dd.iloc[0]
    p("## 9. 附录：±250 bp\n")
    p("结论与 ±200 bp 相同："
      + "；".join(f"{MODNAME[m]} 最佳 r={f(b['r'], 3)}（{b['celltype']}，p={f(b['p'], 3)}，"
                  f"mean|Δpred|={f(b['mean_abs_dpred'], 2)} vs mean|Δobs|={f(b['mean_abs_dobs'], 2)}）"
                  for m, b in best.items())
      + "。\n")

    p("## 10. 结论\n")
    p(a.conclusion.strip() + "\n")

    p("## 11. 文件清单\n")
    p("- `predict_dmr_tracks.py` — 生成式推理（L1/bulk ATAC、zero/bulk RNA、`--bin-stride`、`--extra-bed`）")
    p("- `dmr_window_stats.py` — ±200/±250 bp 切片、排名、负对照、混合模型")
    p("- `dmr_atac_response.py` — Δpred vs ΔATAC 与细胞类型一致性")
    p("- `deliverables/dmr_ranking_AMY_l1.tsv` — per-CpG 预测（14 396 580 行 = 18 组 × 799 810 位置）")
    p("- `deliverables/dmr_ranking_AMY_l1_bins.tsv` — 2 066 个窗口的坐标")
    p("- `deliverables/dmr_site_delta_AMY_pm200.tsv` — per-DMR 位点表（23 031 行）")
    p("- `deliverables/dmr_celltype_window_stats_AMY.tsv` — 全部统计量（DMR/NEG × 窗口 × 细胞 × mod）")
    p("- `deliverables/dmr_celltype_ranking_AMY.json` — 排名 + 混合模型 + 敏感性")
    p("- `deliverables/dmr_atac_response_AMY.json` — §7 的数字")
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print(f"[out] {a.out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
