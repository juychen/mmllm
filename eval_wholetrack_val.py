#!/usr/bin/env python
"""Evaluate complete target-track absence on a shared validation set.

Targets remain unchanged; presence flags hide tracks by name. No additional
position mask is applied. Scores cover every forward CpG, with a second score
restricted to sites explicitly covered by the original bedGraph. Unlike the
legacy selftrack probe, this is not a 15% sampled-site reconstruction score.
Multiple checkpoints share each data-loading pass. This never trains a model.
"""
from __future__ import annotations

import argparse
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

import run_multiquery_pretraining as R
from data import resolve_tabix_chrom


class WithCoverage(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        base = self.dataset.base
        row = base.df_dmr.iloc[base.indices[index]]
        start, end = int(row.start_expanded), int(row.end_expanded)
        chrom = 'chr' + str(row['chr']).removeprefix('chr')
        length = sample[-1].shape[0]
        masks = []
        for name, path in [('5mc', base.m5c_bedgraph), ('5hmc', base.hm5c_bedgraph)]:
            path = row.get('m5c_bedgraph_path' if name == '5mc' else 'hm5c_bedgraph_path', path)
            handle, fmt = base._track_handle(path)
            resolved = resolve_tabix_chrom(handle, chrom)
            mask = np.zeros(length, dtype=np.bool_)
            if fmt != 'bedgraph':
                raise ValueError('Coverage evaluation currently requires bedGraph targets')
            # Match data.fast_tabix_to_track and get_sequence: [start-1, end).
            for line in handle.fetch(resolved, start - 1, end):
                parts = line.split('\t')
                if not math.isfinite(float(parts[3])):
                    continue
                lo = max(0, int(parts[1]) - (start - 1))
                hi = min(length, int(parts[2]) - (start - 1))
                if hi > lo:
                    mask[lo:hi] = True
            masks.append(torch.from_numpy(mask))
        return (*sample, *masks)


def moments(pred, target, keep):
    pred, target = pred[keep].double(), target[keep].double()
    return torch.stack([
        torch.ones((), device=pred.device, dtype=torch.float64) * pred.numel(),
        target.sum(), target.square().sum(), pred.sum(), pred.square().sum(),
        (pred * target).sum(), (pred - target).square().sum(),
        (pred - target).abs().sum(),
    ])


def scores(sums):
    n, sy, sy2, sp, sp2, syp, sse, sae = sums.detach().cpu().tolist()
    if n < 2:
        return {'n': int(n), 'r2': None, 'pearsonr': None, 'rmse': None, 'mae': None}
    var_y, var_p = sy2 - sy * sy / n, sp2 - sp * sp / n
    return {'n': int(n), 'r2': 1 - sse / var_y if var_y > 0 else None,
            'pearsonr': (syp - sy * sp / n) / math.sqrt(var_y * var_p)
            if var_y > 0 and var_p > 0 else None,
            'rmse': math.sqrt(sse / n), 'mae': sae / n}


class DeviceWorker:
    def __init__(self, device, entries, seq_len, tasks):
        self.device, self.tasks = torch.device(device), tasks
        self.models, self.sums = [], {}
        for tag, entry, args in entries:
            queries, context = R.resolve_track_layout(args)
            if queries != ['5mc', '5hmc'] or context != ['atac', 'rna']:
                raise ValueError(f'{tag}: incompatible layout; evaluate legacy architectures separately')
            model = R.MultiQueryMaskedPretrainingModel(
                seq_len=seq_len, hidden_dim=args.hidden_dim,
                use_positional_encoding=args.use_positional_encoding,
                num_blocks=args.num_blocks, fusion_type=args.fusion_type,
                num_queries=2, num_context_tracks=2, context_mode=args.context_mode,
            ).to(self.device)
            epoch, _ = R.load_model_from_checkpoint(model, entry['checkpoint'], self.device)
            self.models.append((tag, model.eval(), args, epoch))
            for task in tasks:
                for name in (['5mc', '5hmc'] if task == 'both' else [task]):
                    for support in ['all_cpg', 'observed_cpg']:
                        self.sums[tag, task, name, support] = torch.zeros(8, dtype=torch.float64, device=self.device)

    @torch.inference_mode()
    def step(self, batch):
        torch.cuda.set_device(self.device)
        queries = [x.to(self.device, non_blocking=True) for x in batch[:2]]
        context = [x.to(self.device, non_blocking=True) for x in batch[2:4]]
        sequence = batch[4].to(self.device, non_blocking=True)
        cpg = R.find_forward_cpg_positions(batch[5]).to(self.device)
        coverage = [x.to(self.device, non_blocking=True) for x in batch[6:8]]
        n = queries[0].shape[0]
        yes = torch.ones(n, 1, 1, device=self.device)
        no = torch.zeros_like(yes)
        for tag, model, args, epoch in self.models:
            for task in self.tasks:
                absent = ['5mc', '5hmc'] if task == 'both' else [task]
                flags = [no if name in absent else yes for name in ['5mc', '5hmc']]
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=bool(args.amp)):
                    predictions = model(queries, sequence, context, position_mask=None,
                                        query_present=flags,
                                        track_present=[yes, yes], sequence_present=yes)
                for i, name in enumerate(['5mc', '5hmc']):
                    if name not in absent:
                        continue
                    p, y = predictions[i].squeeze(-1).float(), queries[i].squeeze(-1)
                    finite = torch.isfinite(p) & torch.isfinite(y)
                    if not bool(finite[cpg].all()):
                        raise ValueError(f'{tag}/{task}/{name}: nonfinite CpG predictions or targets')
                    self.sums[tag, task, name, 'all_cpg'] += moments(p, y, cpg)
                    self.sums[tag, task, name, 'observed_cpg'] += moments(p, y, cpg & coverage[i])
        torch.cuda.synchronize(self.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--models', default='')
    parser.add_argument('--devices', default='cuda:0,cuda:1,cuda:3,cuda:6,cuda:7')
    parser.add_argument('--tasks', default='5mc,5hmc,both')
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--max-batches', type=int, default=0, help='Smoke test only; marks output incomplete')
    opts = parser.parse_args()
    torch.set_num_threads(2)
    out = Path(opts.out)
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    manifest = json.loads(Path(opts.manifest).read_text())
    names = opts.models.split(',') if opts.models else [k for k, v in manifest.items() if v['cohort'] == 'current_val']
    entries = []
    ref = None
    common_keys = ['dmr_csv', 'test_bed', 'genome_fasta', 'm5c_bedgraph', 'hm5c_bedgraph',
                   'atac_bw', 'rna_coverage_bw', 'target_length', 'train_ratio',
                   'atac_scaling', 'rna_scaling', 'clip_at_zero']
    for tag in names:
        entry = manifest[tag]
        args = Namespace(**json.loads(Path(entry['metadata']).read_text())['args'])
        if entry['cohort'] != 'current_val':
            raise ValueError('Legacy validation differs; cannot pool it into current-model rankings')
        fingerprint = {k: getattr(args, k, None) for k in common_keys}
        # --use-all-input-groups is equivalent for these single-group runs.
        for key in ['m5c_bedgraph', 'hm5c_bedgraph', 'atac_bw', 'rna_coverage_bw']:
            if len(R.ensure_path_list(getattr(args, key))) != 1:
                raise ValueError(f'{tag}: pooled input groups require a separate evaluation')
        if ref is None:
            ref = fingerprint
        if fingerprint != ref:
            raise ValueError(f'{tag}: different data/preprocessing: {fingerprint} vs {ref}')
        entries.append((tag, entry, args))
    ref_args = Namespace(**vars(entries[0][2]))
    ref_args.num_workers = opts.num_workers
    ref_args.batch_size = 32
    prep_dir = out.parent / ('data_' + out.stem)
    prep_dir.mkdir(parents=True, exist_ok=True)
    ref_args.output_csv = str(prep_dir / 'eval.csv')
    ref_args.timestamp = 'validation'
    meta = json.loads(Path(entries[0][1]['metadata']).read_text())
    prepared = R.prepare_data(int(meta['results'][0]['num_dmrs']), ref_args,
                              ['5mc', '5hmc', 'atac', 'rna'])
    loader = torch.utils.data.DataLoader(
        WithCoverage(prepared.val_loader.dataset), batch_size=32, shuffle=False,
        num_workers=opts.num_workers, pin_memory=True,
        prefetch_factor=2 if opts.num_workers else None,
    )
    devices = opts.devices.split(',')
    tasks = opts.tasks.split(',')
    if any(task not in ['5mc', '5hmc', 'both'] for task in tasks):
        raise ValueError('Unknown task')
    groups = [entries[i::len(devices)] for i in range(len(devices))]
    workers = [DeviceWorker(device, group, prepared.seq_len, tasks)
               for device, group in zip(devices, groups) if group]
    start = time.time()
    seen = 0
    print(json.dumps({'event': 'start', 'models': names, 'tasks': tasks,
                      'val_windows': prepared.val_regions, 'batches': len(loader),
                      'max_batches': opts.max_batches}), flush=True)
    with ThreadPoolExecutor(max_workers=len(workers)) as executor:
        for i, batch in enumerate(loader):
            futures = [executor.submit(worker.step, batch) for worker in workers]
            for future in futures:
                future.result()
            seen += batch[0].shape[0]
            if (i + 1) % 10 == 0:
                print(json.dumps({'event': 'progress', 'batches': i + 1, 'windows': seen,
                                  'seconds': round(time.time() - start)}), flush=True)
            if opts.max_batches and i + 1 >= opts.max_batches:
                break
    bed = (prep_dir / 'validation_val_regions.bed').read_bytes()
    protocol = {'target_position_mask': None, 'other_tracks': 'fully present',
                'support_definition': 'forward CpG C; observed_cpg also requires a finite bedGraph record',
                'window_weighting': 'window-site observations, overlapping windows repeated',
                'split': 'val', 'n_windows': seen, 'expected_windows': prepared.val_regions,
                'complete': seen == prepared.val_regions, 'val_bed_sha256': hashlib.sha256(bed).hexdigest(),
                'seconds': round(time.time() - start),
                'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w') as handle:
        for worker in workers:
            for tag, model, args, epoch in worker.models:
                for (model_tag, task, name, support), sums in worker.sums.items():
                    if model_tag != tag:
                        continue
                    row = {'model': tag, 'epoch': epoch, 'task': 'whole_' + task,
                           'track': name, 'support': support, **scores(sums),
                           'checkpoint': manifest[tag]['checkpoint'], **protocol}
                    handle.write(json.dumps(row) + '\n')
                    print(json.dumps(row), flush=True)
    print(f'[done] {out}', flush=True)


if __name__ == '__main__':
    main()
