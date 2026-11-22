#!/usr/bin/env python
"""Build the candidate report only after every requested current-val score exists."""
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'deliverables/model_val_comparison_2026-11-17'
LABELS = {
    'bp0': 'bp0 / seed 7', 'seed101': 'bp0 / seed 101', 'seed202': 'bp0 / seed 202',
    'W': 'W：bp0 + 整轨 dropout', 'A': 'A：mixed-width / 固定遮盖预算',
    'B': 'B：固定 50 bp / 固定遮盖预算', 'mixedanchor': 'mixed-width / 每锚点随机洞宽',
    'bp50': '固定 50 bp / context dropout 0.1',
    'bp50d00': '固定 50 bp / context dropout 0.0',
    'bp50d02': '固定 50 bp / context dropout 0.2',
    'blockft': 'block-mask 微调', 'mbft': 'mixed-budget 微调',
    'mwft': 'mixed-width 微调', 'holeft': 'hole-loss 微调',
    'ablseq': '消融：移除 ATAC / RNA', 'ablbase': '消融：移除 ATAC / RNA / DNA',
    'fourhead': '历史四头模型', 'old2head': '历史双头模型 / context dropout 0.2',
}


def main():
    manifest = json.loads((DEST / 'manifest.json').read_text())
    for check in ['streaming_equivalence_check.json', 'wholetrack_absence_check.json']:
        assert json.loads((DEST / check).read_text())['passed'], check
    current = [k for k, v in manifest.items() if v['cohort'] == 'current_val']
    lookup, rows = {}, []
    # Preserve completed grids; bp50 is rerun because its original files disappeared.
    for tag in ['A', 'B', 'W', 'bp0']:
        source = DEST / 'original_logs' / f'suite_{tag}_1105.out'
        records = [json.loads(line.strip()) for line in source.read_text().splitlines()
                   if line.strip().startswith('{')]
        assert len(records) == 6, (tag, len(records))
        for record in records:
            task, n = record['task'], record['n']
            assert record['model'] == tag
            for track in ['5mc', '5hmc']:
                r2, r = record[f'{track}_r2'], record[f'{track}_rho']
                row = {'model': tag, 'task': task, 'track': track, 'support': 'all_cpg',
                       'n': int(n), 'r2': float(r2), 'pearsonr': float(r), 'complete': True,
                       'n_windows': 15845, 'source': str(source),
                       'pearson_aggregation': 'legacy native bfloat16 prediction centering'}
                rows.append(row)
                lookup[tag, task, track, 'all_cpg'] = row
    for filename in ['holegrid_candidates_val.jsonl', 'holegrid_bp50_val.jsonl', 'wholetrack_val.jsonl',
                     'legacy_wholetrack_val.jsonl', 'paired_cpg_val.jsonl', 'hole0_observed_refresh.jsonl']:
        source = DEST / filename
        for line in source.read_text().splitlines():
            row = json.loads(line)
            assert row['complete'], f'Incomplete evaluation: {filename}'
            assert row['support'] in ['all_cpg', 'observed_cpg']
            row['source'] = str(source)
            row['pearson_aggregation'] = 'float64 streaming moments'
            key = row['model'], row['task'], row['track'], row['support']
            if key in lookup and not (filename == 'hole0_observed_refresh.jsonl' and row['task'] == 'hole0'):
                raise ValueError(f'Duplicate score: {key}')
            rows.append(row)
            lookup[key] = row
    rows = list(lookup.values())
    for tag in current:
        for task in ['hole0', 'hole10', 'hole25', 'hole50', 'hole100', 'selftrack']:
            for track in ['5mc', '5hmc']:
                assert (tag, task, track, 'all_cpg') in lookup, (tag, task, track)
        for task, targets in [('whole_5mc', ['5mc']), ('whole_5hmc', ['5hmc']), ('whole_both', ['5mc', '5hmc'])]:
            for target in targets:
                for support in ['all_cpg', 'observed_cpg']:
                    row = lookup[tag, task, target, support]
                    assert row['n_windows'] == 15845
                    assert row['val_bed_sha256'] == '7ad45cfd809165732b8d41f3633e0aa4ee496f9c33c473979b2a6e6b7f3cf389'
    # Check that every candidate was scored on exactly the same sites per task.
    for task in ['hole0', 'hole10', 'hole25', 'hole50', 'hole100', 'selftrack', 'whole_5mc', 'whole_5hmc', 'whole_both']:
        for target in ['5mc', '5hmc']:
            selected = [r['n'] for r in rows if r['model'] in current and r['task'] == task
                        and r['track'] == target and r['support'] == 'all_cpg']
            assert len(set(selected)) <= 1, (task, target, set(selected))
    for target in ['5mc', '5hmc']:
        assert len({lookup[tag,'hole0',target,'observed_cpg']['n'] for tag in current}) == 1
    for row in rows:
        tag = row['model']
        row['cohort'] = manifest[tag]['cohort']
        row['label'] = LABELS[tag]
        row['checkpoint'] = manifest[tag]['checkpoint']
        row['input_ablation'] = manifest[tag]['input_ablation']
    columns = ['model', 'label', 'cohort', 'task', 'track', 'support', 'n', 'r2',
               'pearsonr', 'rmse', 'mae', 'n_windows', 'complete', 'epoch',
               'input_ablation', 'pearson_aggregation', 'checkpoint', 'source']
    with (DEST / 'all_scores.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    (DEST / 'all_scores.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    audit = {}
    for tag, entry in manifest.items():
        meta = json.loads(Path(entry['metadata']).read_text())
        args = meta['args']
        bed = ROOT / Path(args['output_csv']).parent / (args['timestamp'] + '_val_regions.bed')
        data = bed.read_bytes()
        audit[tag] = {
            'checkpoint': entry['checkpoint'],
            'checkpoint_sha256': hashlib.sha256(Path(entry['checkpoint']).read_bytes()).hexdigest(),
            'metadata': entry['metadata'], 'cohort': entry['cohort'],
            'val_windows': len(data.splitlines()), 'val_bed_sha256': hashlib.sha256(data).hexdigest(),
            'train_seed': args['seed'], 'best_epoch': meta['results'][0]['best_epoch'],
            'query_tracks': args['query_tracks'], 'train_neighborhood_bp': args.get('mask_neighborhood_bp'),
            'mask_widths': args.get('mask_widths'), 'mask_width_budget': args.get('mask_width_budget', False),
            'query_dropout': [args.get('drop_p_5mc', 0), args.get('drop_p_5hmc', 0)],
            'whole_track_loss': args.get('whole_track_loss'),
        }
    code = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
            ['eval_unified_suite.py', 'eval_wholetrack_val.py', 'eval_holegrid_val.py',
             'eval_legacy_wholetrack_val.py', 'eval_paired_cpg_val.py',
             'summarize_candidate_val.py', 'run_multiquery_pretraining.py', 'data.py', 'models.py']}
    (DEST / 'provenance.json').write_text(json.dumps({'models': audit, 'code_sha256': code}, indent=2) + '\n')
    (DEST / 'split_protocol_audit.json').write_text(json.dumps(audit, indent=2) + '\n')

    def value(tag, task, track='5hmc', support='all_cpg'):
        return lookup[tag, task, track, support]['r2']

    def f(tag, task, track='5hmc', support='all_cpg'):
        return f'{value(tag, task, track, support):.4f}'

    eligible = [t for t in current if not manifest[t]['input_ablation']]
    order = sorted(eligible, key=lambda tag: value(tag, 'hole0'), reverse=True)
    lines = [
        '# 候选模型统一验证：洞宽与整轨恢复（2026-11-17）', '',
        f'汇总时间：{datetime.now().isoformat(timespec="seconds")}。16 个当前候选完成统一验证；其中 2 个为输入消融，另列。另补测 2 个历史架构的整轨任务。', '',
        '## 可直接用于选模的结论', '',
        f'- 随机缺失（0 bp）5hmC 数值最高：{LABELS[order[0]]}，R²={f(order[0], "hole0")}。这是单次验证的数值排名，不代表统计显著优胜。',
        f'- 原 mixed-width（每锚点随机洞宽）的 0 bp 5hmC R²={f("mixedanchor", "hole0")}，与最高单 seed 相差 {value(order[0],"hole0")-value("mixedanchor","hole0"):.4f}；其 0/10/25/50/100 bp 的 5mC、5hmC 数值均高于 A/mixed-budget。此前只比较 A、B、bp0、W 的结论需要据此更新。',
        f'- W 的随机缺失 5hmC R²={f("W", "hole0")}，原 bp0 / seed 7 为 {f("bp0", "hole0")}；两者差值为 {value("W", "hole0")-value("bp0", "hole0"):+.4f}。',
        f'- 宽洞（50 / 100 bp）：原 mixed-width 为 {f("mixedanchor","hole50")} / {f("mixedanchor","hole100")}；A 为 {f("A","hole50")} / {f("A","hole100")}；W 为 {f("W","hole50")} / {f("W","hole100")}；原 bp0 为 {f("bp0","hole50")} / {f("bp0","hole100")}。',
        f'- 5hmC 整轨缺失、全部 CpG 评分：W R²={f("W", "whole_5hmc")}；A={f("A", "whole_5hmc")}；原 bp0={f("bp0", "whole_5hmc")}。',
        f'- 额外成对隐藏诊断：四个主要候选的 5hmC R²，原 mixed-width={f("mixedanchor", "paired_cpg0")}，A={f("A", "paired_cpg0")}，W={f("W", "paired_cpg0")}，原 bp0={f("bp0", "paired_cpg0")}。因此保留 G 的 0 bp 排名不能直接代表完整 CpG 缺失任务的排名。',
        '- 主任务若锁定随机位点补全，应优先比较 bp0 家族、W 和 mixed-width 的 0 bp 分数，再结合需要承诺的能力取舍；不按宽洞最优直接淘汰 bp0，也不拿最高 seed 代表训练方案。',
        '- “mixed-width + 整轨 dropout”仍在训练，本轮未把未完成训练的中间 checkpoint 与完成模型混排。无需为本次评测重新训练。', '',
        '**当前建议：原 mixed-width 作为局部补全主模型候选，W 作为整轨恢复版本。** 前者在原 0 bp 主任务上接近最高分，同时在全部已测洞宽上保持较好表现；在额外补测的四个主要候选中，C/G 成对隐藏也是它最好。后者提供当前候选中最好的整轨恢复能力。文章分别说明这两种训练配置对应的任务与 checkpoint。', '',
        f'- 补全候选：[mixed-width / epoch 95]({manifest["mixedanchor"]["checkpoint"]})。',
        f'- 整轨版本：[W / epoch 96]({manifest["W"]["checkpoint"]})。', '',
        '## 统一协议', '',
        '- 数据：AMY_MC，固定 15,845 个 validation 窗口（1,870 个不重叠分组），窗口长度 16,384；本轮只评分 validation。其他脑区、pool6 和外部数据模型使用不同数据，不能塞进这张 AMY_MC 候选排名。',
        '- 窗口 BED SHA256：`7ad45cfd809165732b8d41f3633e0aa4ee496f9c33c473979b2a6e6b7f3cf389`；16 个候选均一致。',
        '- 洞宽：0、10、25、50、100 bp；batch size=32，mask_fraction=0.15，评测 seed=2007，与训练 seed 无关。数字表示从所选正向 C 向两侧扩展的参数，不是最终连续缺失区段的长度。重叠洞会合并。',
        '- 对每个洞宽，同一窗口中的相同位点、相同信号输入被遮；DNA 保留；评分为洞内全部正向 CpG C（hide_cpg），不是仅选中锚点。不同洞宽的评分位点数量会增加，因此不能把跨洞宽差值理解为完全相同位点上的成对退化。',
        '- 代码实际隐藏范围为 `[p-w, p+w+1)`：w=0 只隐藏 C，相邻 G 仍可见。现有函数注释所称“CpG pair”与此不一致。本轮保留原协议，并额外对四个主要候选做 C/G 成对隐藏诊断。正文若讨论完整 CpG 缺失，应使用明确的成对隐藏结果；若沿用原 0 bp 分数，应说明 G 仍可见。',
        '- 整轨：分别用 query_present 隐藏完整 5mC、完整 5hmC、两条同时隐藏；其他信号和 DNA 完整保留，不额外施加局部 position mask；真值保留。按轨道名称定位，四头模型的 5hmC 不是最后一头。',
        '- 此处整轨缺失指每个 16 kb 验证窗口内该轨道全部不可见，评估范围仍是 validation 窗口；本轮没有扫描整条染色体或输出全基因组轨道。',
        '- 整轨在窗口全部正向 CpG 上评分，并额外报告原始 bedGraph 有有限数值记录的 CpG 评分；记录值为 0 仍保留，不能用 target>0 筛选有效真值。观察到的 bedGraph 记录不等于已通过测序深度质量控制。',
        '- 原预处理把没有 bedGraph 记录的位置补为 0；全部正向 CpG 中约 0.33% 属于这种情况。主表保留约定的 all_cpg 口径，另外为全部 16 个候选补齐 0 bp 的 observed_cpg 评分，供严格真值口径选模。',
        '- 指标：跨窗口 pooled R² 和 Pearson r；重叠窗口中的同一基因组位置会重复计入。这些是 window-site 观测数，不是独立生物学重复数。本轮不据此给显著性或多 seed 稳定性结论。', '',
        '本报告按 R² 比较。复用的 4 个旧结果的宽洞和 selftrack 列中，原 evaluate 对 bfloat16 预测原生求均值，Pearson 会有千分位量级的数值误差；新统计为 float64，CSV 已标明来源与精度。0 bp 主任务已全部重算为 float64。复核使用原始预测转 float64 后计算 Pearson，R² 与原 evaluate 的差异小于 1e-5；不依据混合精度的 Pearson 小差距排名。', '',
        '## 5hmC：所有当前主模型候选的洞宽矩阵', '',
        '| 模型 | epoch | 0 bp | 10 bp | 25 bp | 50 bp | 100 bp |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for tag in order:
        lines.append('| ' + ' | '.join([LABELS[tag], str(audit[tag]['best_epoch'])] +
                                      [f(tag, f'hole{w}') for w in [0,10,25,50,100]]) + ' |')
    lines += ['', '## 主任务真值复核：0 bp，仅有原始 bedGraph 记录的 CpG', '',
              '16 个模型仍用相同窗口、输入 mask 和选中 C，只剔除没有原始记录的评分位置；有记录且测值为 0 的位置保留。该表全部使用 float64 聚合。', '',
              '| 模型 | 5mC R² | 5hmC R² | 评分位置数 |', '|---|---:|---:|---:|']
    for tag in sorted(eligible, key=lambda t: value(t,'hole0',support='observed_cpg'), reverse=True):
        assert (tag,'hole0','5hmc','observed_cpg') in lookup
        lines.append('| ' + ' | '.join([LABELS[tag], f(tag,'hole0','5mc','observed_cpg'),
                                      f(tag,'hole0',support='observed_cpg'),
                                      str(lookup[tag,'hole0','5hmc','observed_cpg']['n'])]) + ' |')
    lines += ['', '## 5mC：同一洞宽矩阵', '',
              '| 模型 | 0 bp | 10 bp | 25 bp | 50 bp | 100 bp |',
              '|---|---:|---:|---:|---:|---:|']
    for tag in order:
        lines.append('| ' + ' | '.join([LABELS[tag]] + [f(tag, f'hole{w}', '5mc') for w in [0,10,25,50,100]]) + ' |')
    lines += ['', '## 整轨恢复：全部正向 CpG 评分', '',
              '| 模型 | 仅缺 5mC：5mC | 仅缺 5hmC：5hmC | 同缺：5mC | 同缺：5hmC |',
              '|---|---:|---:|---:|---:|']
    for tag in order:
        lines.append('| ' + ' | '.join([LABELS[tag], f(tag,'whole_5mc','5mc'), f(tag,'whole_5hmc'),
                                      f(tag,'whole_both','5mc'), f(tag,'whole_both')]) + ' |')
    lines += ['', '## 整轨恢复：仅原始 bedGraph 有记录的 CpG', '',
              '| 模型 | 仅缺 5mC：5mC | 仅缺 5hmC：5hmC | 同缺：5mC | 同缺：5hmC |',
              '|---|---:|---:|---:|---:|']
    for tag in order:
        lines.append('| ' + ' | '.join([LABELS[tag], f(tag,'whole_5mc','5mc','observed_cpg'),
                                      f(tag,'whole_5hmc',support='observed_cpg'),
                                      f(tag,'whole_both','5mc','observed_cpg'),
                                      f(tag,'whole_both',support='observed_cpg')]) + ' |')
    lines += ['', '## 原 selftrack 探针与完整整轨任务的区别', '',
              'selftrack 探针也隐藏整条 5hmC，但仍施加共享 0 bp position mask，使被抽中位置的其他信号也缺失，并只评分约 15% 的 CpG。它与“不额外施加局部 mask、整条目标轨道缺失、评分全部 CpG”的任务不同；这两列不能互换。', '',
              '| 模型 | selftrack：5hmC | 真正整轨：5hmC |', '|---|---:|---:|']
    for tag in order:
        lines.append(f'| {LABELS[tag]} | {f(tag,"selftrack")} | {f(tag,"whole_5hmc")} |')
    lines += ['', '## 额外诊断：C/G 成对隐藏，不扩展邻域', '',
              '这不是替换上述 0 bp 协议。对四个主要候选，保留 seed=2007、batch=32 和相同的选中正向 C，只额外隐藏其右侧 G；评分仍为选中的正向 C，用来检验分数对同一 CpG 的 G 位点信息的依赖。', '',
              '该诊断同时改变可用信号和 position-mask 形状，不能把分数下降量全部解释为某一种生物学机制。原 mixed-width 与 A/mixed-budget 是不同 checkpoint；此处结论仅针对补测的四个主要候选。', '',
              '| 模型 | 原 0 bp：5mC | 成对隐藏：5mC | 原 0 bp：5hmC | 成对隐藏：5hmC |',
              '|---|---:|---:|---:|---:|']
    for tag in ['bp0', 'W', 'A', 'mixedanchor']:
        assert lookup[tag,'paired_cpg0','5hmc','all_cpg']['n'] == lookup[tag,'hole0','5hmc','all_cpg']['n']
        lines.append('| ' + ' | '.join([LABELS[tag], f(tag,'hole0','5mc'),
                                      f(tag,'paired_cpg0','5mc'), f(tag,'hole0'),
                                      f(tag,'paired_cpg0')]) + ' |')
    seeds = [value(t, 'hole0') for t in ['bp0', 'seed101', 'seed202']]
    lines += ['', '## seed 与输入消融', '',
              f'bp0 三个训练 seed 在完全相同评测上的 5hmC R²：{", ".join(f"{v:.4f}" for v in seeds)}；均值 {statistics.mean(seeds):.4f}，样本标准差 {statistics.stdev(seeds):.4f}。三个 seed 只能初步描述训练波动，不能用单 run 最后若干 epoch 代替独立 seed。', '',
              '这只是 0 bp 主任务的波动：50 bp 条件下，三个 bp0 seed 的 5hmC R² 分别为 ' +
              ' / '.join(f(t,'hole50') for t in ['bp0','seed101','seed202']) +
              '，说明分布外退化程度对 seed 很敏感，但三个 seed 在该条件下均未获得可靠补全表现。原 mixed-width、A 和 W 本轮各评测一个训练 seed，尚未检验它们的独立训练重复性。', '',
              '以下消融模型训练时 ATAC/RNA 始终缺失（ablbase 还缺 DNA），但本轮共同输入协议将其全部显示。这是共同输入的压力测试，不是正确的“去掉该模态后损失多少”消融结论；不参与主模型排名。', '',
              '| 消融模型 | 0 bp 5hmC | 50 bp 5hmC | 100 bp 5hmC | 整轨 5hmC |',
              '|---|---:|---:|---:|---:|']
    for tag in ['ablseq', 'ablbase']:
        lines.append(f'| {LABELS[tag]} | {f(tag,"hole0")} | {f(tag,"hole50")} | {f(tag,"hole100")} | {f(tag,"whole_5hmc")} |')
    lines += ['', '## 历史架构：独立参考，不与上述分数直接排名', '',
              '历史双头与四头模型的 validation 为 9,520 个窗口，属于当前 validation 的子集；历史训练包含当前 validation 的其余部分，因此不能直接在当前完整 validation 上给它们排位。本节只在其旧 validation 上按轨道名称重新测试整轨任务。旧四头 selftrack 实际隐藏 RNA，该列已弃用。旧洞宽日志使用不同 batch 产生的 mask，仅保留原始记录，不合并排名。', '',
              '| 历史模型 | 仅缺 5mC：5mC | 仅缺 5hmC：5hmC | 同缺：5mC | 同缺：5hmC |',
              '|---|---:|---:|---:|---:|']
    for tag in ['old2head', 'fourhead']:
        lines.append('| ' + ' | '.join([LABELS[tag], f(tag,'whole_5mc','5mc'), f(tag,'whole_5hmc'),
                                      f(tag,'whole_both','5mc'), f(tag,'whole_both')]) + ' |')
    lines += ['', '## 复核与交付', '',
              '- 所有当前候选均完成 5 个洞宽、selftrack 探针和 3 个完整整轨缺失条件；逐任务检查评分位点数量一致。4 个候选的宽洞及 selftrack 结果复用并归档原日志，其余 12 个用内存占用较小的逐批统计重算；另外 4 个也补齐重算了 0 bp（bp50 原结果文件已不可用，已重新评测）。',
              '- 逐批 R²/Pearson 聚合已与直接张量计算核对；checkpoint 严格加载，不允许部分权重匹配。训练代码和训练任务未改变，本轮未评分 test。',
              '- `all_scores.csv` / `all_scores.json`：完整指标与来源；`manifest.json`：候选路径；`provenance.json`：checkpoint、数据划分和代码哈希；原始完整评测为同目录 6 个 JSONL。',
              '- 绝对 R² 为负表示该任务上平方误差大于使用该评分集合真值均值的基准，不是“负相关”；Pearson 另见 CSV。', '']
    report = ROOT / 'deliverables/candidate_models_unified_val_2026-11-17.md'
    report.write_text('\n'.join(lines))
    print(f'[done] {report}; {len(rows)} metric rows')
    for tag in order:
        print(tag, 'hole0', f(tag,'hole0'), 'hole50', f(tag,'hole50'),
              'hole100', f(tag,'hole100'), 'whole5hmc', f(tag,'whole_5hmc'))


if __name__ == '__main__':
    main()
