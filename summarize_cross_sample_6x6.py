#!/usr/bin/env python
"""Build 6x6 cross-sample matrices for single, mixed-width and whole-track tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLES = ["AMY_MC", "AMY_MW", "HIP_MC", "HIP_MW", "PFC_MC", "PFC_MW"]
TASK_TRACKS = {
    "single": ["5mc", "5hmc"],
    "mixed": ["5mc", "5hmc"],
    "whole_5mc": ["5mc"],
    "whole_5hmc": ["5hmc"],
}
LABELS = {"single": "单点恢复（主 test）", "mixed": "混合洞宽恢复",
          "whole_5mc": "5mC 整轨恢复", "whole_5hmc": "5hmC 整轨恢复"}


def matrix(df: pd.DataFrame, value: str) -> pd.DataFrame:
    return (df.pivot(index="train_sample", columns="target_sample", values=value)
            .reindex(index=SAMPLES, columns=SAMPLES))


def matrix_md(z: pd.DataFrame) -> str:
    out = ["| train \\ target | " + " | ".join(SAMPLES) + " |", "|---|" + "---|" * len(SAMPLES)]
    for sample in SAMPLES:
        out.append(f"| **{sample}** | " + " | ".join(f"{z.loc[sample, c]:.4f}" for c in SAMPLES) + " |")
    return "\n".join(out)


def transfer_class(df: pd.DataFrame) -> pd.Series:
    train_region, target_region = df.train_sample.str[:3], df.target_sample.str[:3]
    train_condition, target_condition = df.train_sample.str[-2:], df.target_sample.str[-2:]
    out = pd.Series("cross_region_and_condition", index=df.index)
    out[train_condition == target_condition] = "same_condition_cross_region"
    out[train_region == target_region] = "same_region_cross_condition"
    out[df.train_sample == df.target_sample] = "within_sample"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    args = ap.parse_args()
    out = Path(args.indir)
    rows = []
    for target in SAMPLES:
        path = out / f"target_{target}.jsonl"
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    expected = len(SAMPLES) * len(SAMPLES) * sum(len(x) for x in TASK_TRACKS.values())
    if len(df) != expected:
        raise ValueError(f"expected {expected} rows, got {len(df)}")
    keys = ["train_sample", "target_sample", "task", "track"]
    if df.duplicated(keys).any():
        raise ValueError("duplicate result cells")
    expected_pairs = {(task, track) for task, tracks in TASK_TRACKS.items() for track in tracks}
    if set(zip(df.task, df.track)) != expected_pairs:
        raise ValueError("unexpected task/track pairs")
    df["transfer_class"] = transfer_class(df)
    df.to_csv(out / "metrics_long.csv", index=False, float_format="%.8f")

    # All numbers are also provided as machine-readable square matrices.
    for task, tracks in TASK_TRACKS.items():
        for track in tracks:
            a = df[(df.task == task) & (df.track == track)]
            for metric in ["r2", "rho", "mse", "n"]:
                matrix(a, metric).to_csv(out / f"matrix_{task}_{track}_{metric}.csv", float_format="%.6f")
            # The same target/mask must give the same number of scored positions for every model.
            if a.groupby("target_sample")["n"].nunique().max() != 1:
                raise ValueError(f"mask/count mismatch in {task}/{track}: {a.groupby('target_sample').n.nunique()}")

    class_order = ["within_sample", "same_region_cross_condition",
                   "same_condition_cross_region", "cross_region_and_condition"]
    class_summary = (df.groupby(["task", "track", "transfer_class"], observed=True)[["r2", "rho"]]
                     .agg(["mean", "std", "count"]).round(6))
    class_summary.to_csv(out / "transfer_class_summary.csv")

    source = []
    for train in SAMPLES:
        for task, tracks in TASK_TRACKS.items():
            for track in tracks:
                a = df[(df.train_sample == train) & (df.task == task) & (df.track == track)]
                own = a[a.target_sample == train].iloc[0]
                other = a[a.target_sample != train]
                source.append({"train_sample": train, "task": task, "track": track,
                               "within_r2": own.r2, "cross_mean_r2": other.r2.mean(),
                               "delta_cross_minus_within": other.r2.mean() - own.r2,
                               "within_rho": own.rho, "cross_mean_rho": other.rho.mean()})
    source = pd.DataFrame(source)
    source.to_csv(out / "per_source_summary.csv", index=False, float_format="%.6f")

    lines = [
        "# 六个单样本模型：跨样本 zero-shot 恢复性能（2026-12-08）", "",
        "## 实验协议", "",
        "- 行 = checkpoint 的训练样本；列 = 被预测的目标样本。六个模型均为 **mixed-width budget + 0.1 track dropout**、100 epochs，架构和训练参数一致。",
        "- 统一 held-out `test` 7,412 窗，`eval_mask_seed=2007`；六个 run 的 test BED SHA256 完全一致。",
        "- 每次前向使用目标样本自己的序列、5mC/5hmC、ATAC、RNA 和目标真值；非对角线不做微调，属于跨样本 zero-shot。",
        "- **主 test = 单点恢复**：legacy 单碱基 CpG mask，在 masked forward CpG 的 C 位点计分。",
        "- **混合洞宽**：0/10/25/50/100 bp，15% hidden-CpG budget，在洞内所有 forward CpG 的 C 位点计分。",
        "- **整轨恢复**：目标 query track 完全 absent，在该轨道**所有 forward CpG C 位点**计分；其余轨道使用与主 test 相同的单点 mask。此口径比旧 selftrack 只评 masked 位点更完整，数值不可直接混用。", "",
        "## 汇总：样本内 vs 跨样本", "",
        "| task | track | within R² | cross R² | Δ | same-region cross R² | cross-region same-condition R² | cross-both R² |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for task, tracks in TASK_TRACKS.items():
        for track in tracks:
            a = df[(df.task == task) & (df.track == track)]
            means = {k: a.loc[a.transfer_class == k, "r2"].mean() for k in class_order}
            cross = a[a.train_sample != a.target_sample].r2.mean()
            lines.append(f"| {task} | {track} | {means['within_sample']:.4f} | {cross:.4f} | "
                         f"{cross-means['within_sample']:+.4f} | {means['same_region_cross_condition']:.4f} | "
                         f"{means['same_condition_cross_region']:.4f} | {means['cross_region_and_condition']:.4f} |")

    def class_mean(task: str, track: str, cross_only: bool) -> float:
        a = df[(df.task == task) & (df.track == track)]
        a = a[(a.train_sample != a.target_sample) if cross_only else (a.train_sample == a.target_sample)]
        return a.r2.mean()

    lines += ["", "## 总体判断", "",
              f"- **单点主 test 显示出很强的跨样本迁移**：5mC 跨样本平均 R²={class_mean('single','5mc',True):.4f}（样本内 {class_mean('single','5mc',False):.4f}），5hmC={class_mean('single','5hmc',True):.4f}（样本内 {class_mean('single','5hmc',False):.4f}）；平均差距仅 {class_mean('single','5mc',True)-class_mean('single','5mc',False):+.4f}/{class_mean('single','5hmc',True)-class_mean('single','5hmc',False):+.4f}。跨区域与跨实验类型没有造成明显崩塌。",
              f"- **混合洞宽同样可迁移**：5mC/5hmC 跨样本平均 R²={class_mean('mixed','5mc',True):.4f}/{class_mean('mixed','5hmc',True):.4f}，与样本内差距分别为 {class_mean('mixed','5mc',True)-class_mean('mixed','5mc',False):+.4f}/{class_mean('mixed','5hmc',True)-class_mean('mixed','5hmc',False):+.4f}。",
              f"- **整轨 5mC 仍稳健，整轨 5hmC 更依赖训练样本**：跨样本平均 R²={class_mean('whole_5mc','5mc',True):.4f}/{class_mean('whole_5hmc','5hmc',True):.4f}；5hmC 相对样本内下降 {class_mean('whole_5hmc','5hmc',True)-class_mean('whole_5hmc','5hmc',False):+.4f}，是后续 pooled 训练最值得改善的一项。",
              "- PFC_MW 在单点和混合洞宽任务中整体是较弱 checkpoint，说明不同单样本训练所得表示并不完全等价。结果支持学习到了可迁移特征，但不能据此声称所有样本或外部平台都能同等泛化。", ""]

    # Main task first: both R2 and correlation. Other tasks: R2 in the main text,
    # with every correlation matrix available as CSV.
    for task, tracks in TASK_TRACKS.items():
        lines += ["", f"## {LABELS[task]}", ""]
        for track in tracks:
            lines += [f"### {track} R²", "", matrix_md(matrix(df[(df.task == task) & (df.track == track)], "r2")), ""]
            if task == "single":
                lines += [f"### {track} Pearson ρ", "", matrix_md(matrix(df[(df.task == task) & (df.track == track)], "rho")), ""]

    lines += ["## 主 test：每个训练样本的跨样本均值", "",
              "| train | track | within R² | mean cross R² | Δ | mean cross ρ |", "|---|---|---:|---:|---:|---:|"]
    for _, r in source[source.task == "single"].iterrows():
        lines.append(f"| {r.train_sample} | {r.track} | {r.within_r2:.4f} | {r.cross_mean_r2:.4f} | "
                     f"{r.delta_cross_minus_within:+.4f} | {r.cross_mean_rho:.4f} |")

    lines += ["", "## 描述性结论", ""]
    for task, tracks in TASK_TRACKS.items():
        for track in tracks:
            all_a = df[(df.task == task) & (df.track == track)]
            a = all_a[all_a.train_sample != all_a.target_sample]
            ownmean = all_a[all_a.train_sample == all_a.target_sample].r2.mean()
            best = source[(source.task == task) & (source.track == track)].sort_values("cross_mean_r2", ascending=False).iloc[0]
            pair = a.sort_values("r2", ascending=False).iloc[0]
            lines.append(f"- **{task}/{track}**：30 个跨样本方向中 R²>0 的有 {(a.r2 > 0).sum()} 个；平均 cross R²={a.r2.mean():.4f}，within R²={ownmean:.4f}。平均迁移最好的是 {best.train_sample}（{best.cross_mean_r2:.4f}）；最佳方向为 {pair.train_sample} → {pair.target_sample}（R²={pair.r2:.4f}）。")
    lines += ["", "> 这些结果衡量的是同项目 6 个样本之间的轨道迁移，不等同于跨平台或完全外部队列验证。所有模型共享相同的训练/测试基因组划分，test 窗对所有训练均留出。", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    # Six annotated R2 heatmaps: main single, mixed, then whole-track.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(15, 18), constrained_layout=True)
    for row, task in enumerate(["single", "mixed", "whole"]):
        for col, track in enumerate(["5mc", "5hmc"]):
            ax = axes[row, col]
            actual_task = task if task in {"single", "mixed"} else f"whole_{track}"
            z = matrix(df[(df.task == actual_task) & (df.track == track)], "r2")
            im = ax.imshow(z.values, cmap="RdYlBu", vmin=min(-0.1, np.floor(z.min().min()*10)/10),
                           vmax=max(0.8, np.ceil(z.max().max()*10)/10), aspect="auto")
            for i in range(len(SAMPLES)):
                for j in range(len(SAMPLES)):
                    ax.text(j, i, f"{z.iloc[i,j]:.3f}", ha="center", va="center", fontsize=8.5,
                            color="white" if z.iloc[i,j] < 0 else "black")
                    if i == j:
                        ax.add_patch(plt.Rectangle((j-.49, i-.49), .98, .98, fill=False, edgecolor="black", lw=1.8))
            ax.set_xticks(range(len(SAMPLES)), SAMPLES, rotation=40, ha="right")
            ax.set_yticks(range(len(SAMPLES)), SAMPLES)
            ax.set_xlabel("Target sample (off-diagonal = zero-shot)")
            ax.set_ylabel("Checkpoint / training sample")
            ax.set_title(f"{actual_task} / {track}: test R²")
            fig.colorbar(im, ax=ax, shrink=.75, label="R²")
    fig.savefig(out / "cross_sample_r2_heatmaps.png", dpi=180, bbox_inches="tight")
    print(f"[done] {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
