#!/usr/bin/env python
"""Freeze evaluation windows and a step-matched cCRE control for the pool6 pilot."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import shlex

import pysam


def read_windows(path, *, expanded=False):
    with Path(path).open() as handle:
        for line in handle:
            chrom, start, end, *extra = line.split()
            yield (chrom, int(start) - int(expanded), int(end)), extra


def merge_windows(windows):
    spans = defaultdict(list)
    for chrom, start, end in sorted(set(windows)):
        intervals = spans[chrom]
        if intervals and start <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], end)
        else:
            intervals.append([start, end])
    return {chrom: tuple(zip(*intervals)) for chrom, intervals in spans.items()}


def overlaps(window, spans):
    chrom, start, end = window
    starts, ends = spans.get(chrom, ((), ()))
    index = bisect_left(starts, end) - 1
    return index >= 0 and ends[index] > start


def eligible(windows, chroms, excluded, genome, length):
    scored = []
    for chrom, start, end in sorted(set(windows)):
        # Match the first target_length bases read by the model from long regions.
        window = (chrom, start, start + length)
        if chrom not in chroms or start < 0 or end - start < length or overlaps(window, excluded):
            continue
        seq = genome.fetch(*window).upper()
        if len(seq) != length or sum(seq.count(b) for b in 'ACGT') < 0.95 * length:
            continue
        cpg_count = seq.count('CG')
        if cpg_count >= 25:
            scored.append((window, cpg_count))
    return sorted(set(scored))


def sample_nonoverlap(candidates, limit, rng):
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    # Each accepted 16 kb interval occupies at most two 16 kb grid cells.
    cells = defaultdict(list)
    picked = []
    for item in shuffled:
        (chrom, start, end), _ = item
        keys = [(chrom, i) for i in range(start // (end - start), (end - 1) // (end - start) + 1)]
        if any(s < end and e > start for key in keys for s, e in cells[key]):
            continue
        for key in keys:
            cells[key].append((start, end))
        picked.append(item)
        if len(picked) == limit:
            break
    return sorted(picked)


def fixed_control(args, meta, old_train, training_rows, out_dir):
    source = Path(meta['args']['dmr_csv']).resolve()
    raw = source.read_text().splitlines()
    groups = len(meta['args']['m5c_bedgraph'])
    if len(old_train) % groups or training_rows % groups:
        raise ValueError('Training rows must divide evenly across the six pools')
    counts = Counter(int(extra[0]) % len(raw) for _, extra in old_train)
    if set(counts.values()) != {groups}:
        raise ValueError('Pool6 train indices do not map to six copies of the original BED rows')
    for (chrom, start, end), extra in old_train:
        raw_chrom, raw_start, raw_end, *_ = raw[int(extra[0]) % len(raw)].split()
        if raw_chrom != chrom or not (int(raw_start) < end and int(raw_end) > start):
            raise ValueError('Pool6 training BED indices do not match the original input BED')
    extra_count = training_rows // groups - len(counts)
    extra_indices = Random(7).sample(sorted(counts), extra_count)
    control_bed = out_dir / 'ccre_step_matched.bed'
    with control_bed.open('w') as handle:
        handle.write('\n'.join(raw + [raw[i] for i in extra_indices]) + '\n')
    train_command = Path(f'/proc/{args.pilot_pid}/cmdline').read_bytes().decode().split('\0')
    if 'run_multiquery_pretraining.py' not in train_command or '--test-bed' not in train_command:
        raise ValueError('Expected the running genome-wide training command')
    train_command = train_command[train_command.index('run_multiquery_pretraining.py') + 1:-1]
    index = train_command.index('--test-bed')
    del train_command[index:index + 2]
    control_out = out_dir / 'ccre_control'
    replacements = {
        '--dmr-csv': control_bed,
        '--timestamp': 'pool6_ccre_matched',
        '--output-csv': control_out / 'results.csv',
        '--output-json': control_out / 'results.json',
        '--best-checkpoint-path': control_out / 'best_{sample_size}.pt',
        '--last-checkpoint-path': control_out / 'last_{sample_size}.pt',
    }
    for key, value in replacements.items():
        if key in train_command:
            train_command[train_command.index(key) + 1] = str(value)
        else:
            train_command.extend([key, str(value)])
    runner = out_dir / 'run_ccre_control.sh'
    python = str(Path(__import__('sys').executable))
    quoted = shlex.join([python, '-u', str(Path('run_multiquery_pretraining.py').resolve()), *train_command])
    runner.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'gpu="${1:?Supply the GPU index as the first argument}"\n'
        f'cd {shlex.quote(str(Path.cwd()))}\n'
        f'mkdir {shlex.quote(str(control_out))}\n'
        f'CUDA_VISIBLE_DEVICES="$gpu" {quoted} 2>&1 | tee {shlex.quote(str(control_out / "train.log"))}\n'
    )
    return {'original_distinct_rows': len(counts), 'added_draws_per_pool': extra_count,
            'input_bed': str(control_bed), 'script': str(runner), 'total_training_rows': training_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool6-meta', type=Path, required=True)
    parser.add_argument('--pool6-checkpoint', type=Path, required=True)
    parser.add_argument('--pilot-split-prefix', required=True)
    parser.add_argument('--pilot-pid', type=int, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    meta_bytes = args.pool6_meta.read_bytes()
    meta = json.loads(meta_bytes)
    original = meta['args']
    if meta['results'][0]['num_dmrs'] != 480822 or meta['results'][0]['best_epoch'] != 30:
        raise ValueError('Expected the original 30-epoch pool6 metadata')
    arm_split_dir = Path(original['output_csv']).parent
    original_splits = {split: arm_split_dir / f"{original['timestamp']}_{split}_regions.bed"
                       for split in ['train', 'val', 'test']}
    ccre = {split: list(read_windows(path, expanded=True)) for split, path in original_splits.items()}
    gw_train = list(read_windows(f'{args.pilot_split_prefix}_train_regions.bed', expanded=True))
    all_trained = merge_windows([x for x, _ in ccre['train'] + gw_train])
    original_val = merge_windows([x for x, _ in ccre['val']])
    original_all = merge_windows([x for windows in ccre.values() for x, _ in windows])
    clean_test = merge_windows([x for x, _ in ccre['train'] + ccre['val'] + gw_train])
    genome_bed = args.data_dir / 'genomewide_pool_plus_test.bed'
    gw = [x for x, _ in read_windows(genome_bed)]
    genomic_length = original['target_length']
    with pysam.FastaFile(original['genome_fasta']) as genome:
        candidates = {
            'val_genome': eligible(gw, {'chr7'}, original_all, genome, genomic_length),
            'val_ccre': eligible([x for x, _ in ccre['val']], {'chr7'}, all_trained, genome, genomic_length),
            'test_genome': eligible(gw, {'chr8', 'chr9'}, original_all, genome, genomic_length),
            'test_ccre': eligible([x for x, _ in ccre['test']], {'chr8', 'chr9'}, clean_test, genome, genomic_length),
        }
    densities = sorted(count for _, count in candidates['val_genome'])
    low, high = densities[len(densities) // 3], densities[2 * len(densities) // 3]

    def density(count):
        if count <= low:
            return 'low'
        return 'middle' if count <= high else 'high'

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'pool6_pretraining_metadata.json').write_bytes(meta_bytes)
    rng = Random(2007)
    panel_counts = {}
    with (out / 'panels.tsv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['panel', 'chrom', 'start', 'end', 'reference_cpgs', 'cpg_density'])
        for panel, rows in candidates.items():
            if panel.endswith('genome'):
                selected = sorted(item for key in ['low', 'middle', 'high']
                                  for item in sample_nonoverlap([it for it in rows if density(it[1]) == key], 200, rng))
            else:
                selected = sample_nonoverlap(rows, 300, rng)
            excluded = clean_test if panel.startswith('test') else all_trained
            if not selected or any(overlaps(window, excluded) for window, _ in selected):
                raise ValueError(f'Panel {panel} overlaps the upstream or fine-tuning training split')
            with (out / f'{panel}.bed').open('w') as bed:
                for (chrom, start, end), count in selected:
                    writer.writerow([panel, chrom, start, end, count, density(count)])
                    bed.write(f'{chrom}\t{start}\t{end}\n')
            panel_counts[panel] = {'eligible': len(rows), 'selected': len(selected),
                                   'chromosomes': dict(Counter(w[0] for w, _ in selected)),
                                   'density': dict(Counter(density(n) for _, n in selected))}
    control = fixed_control(args, meta, ccre['train'], len(gw_train), out)
    test = {w for w, _ in read_windows(args.data_dir / 'genomewide_test.bed')}
    protocol = {
        'checkpoint': str(args.pool6_checkpoint.resolve()),
        'checkpoint_sha256': sha256(args.pool6_checkpoint.read_bytes()).hexdigest(),
        'pool6_metadata_sha256': sha256(meta_bytes).hexdigest(),
        'panels_sha256': sha256((out / 'panels.tsv').read_bytes()).hexdigest(),
        'coordinate_convention': '0-based half-open; original exported split BEDs converted from 1-based inclusive',
        'density_cutoffs_per_16kb': [low, high],
        'eval_mask_seed': 2007, 'mask_fraction': 0.15,
        'panel_counts': panel_counts,
        'pilot_test_overlapping_old_val': sum(overlaps(w, original_val) for w in test),
        'ccre_control': control,
        'optim_steps_per_epoch': (2 * len(gw_train) + 31) // 32 // 8,
        'pilot_last_checkpoint': str(Path(args.pilot_split_prefix + '_G_gwft_last_976554.pt').resolve()),
    }
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(json.dumps(protocol, indent=2))


if __name__ == '__main__':
    main()
