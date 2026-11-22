#!/usr/bin/env python
"""Memory-bounded validation grid with fixed seed, batch size, and windows.

Uses exactly run_multiquery_pretraining.sample_cpg_pair_masks, seed 2007 plus
batch index, batch size 32, and hide_cpg scoring. Provides streaming statistics
instead of retaining dense genome-length predictions for every window.
"""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import torch

import run_multiquery_pretraining as R
from eval_wholetrack_val import DeviceWorker, WithCoverage, moments, scores


class HoleWorker(DeviceWorker):
    def __init__(self, device, entries, seq_len, tasks):
        super().__init__(device, entries, seq_len, ['5mc', '5hmc'])
        self.tasks = tasks
        self.sums = {(tag, task, name, support): torch.zeros(8, dtype=torch.float64, device=self.device)
                     for tag, *_ in self.models for task in tasks
                     for name in ['5mc', '5hmc']
                     for support in ['all_cpg', 'observed_cpg']}

    @torch.inference_mode()
    def step(self, batch, masks):
        torch.cuda.set_device(self.device)
        queries = [x.to(self.device, non_blocking=True) for x in batch[:2]]
        context = [x.to(self.device, non_blocking=True) for x in batch[2:4]]
        sequence = batch[4].to(self.device, non_blocking=True)
        cpg = R.find_forward_cpg_positions(batch[5]).to(self.device)
        coverage = [x.to(self.device, non_blocking=True) for x in batch[6:8]]
        yes = torch.ones(queries[0].shape[0], 1, 1, device=self.device)
        no = torch.zeros_like(yes)
        masks = {k: v.to(self.device, non_blocking=True) for k, v in masks.items()}
        hole_tasks = [task for task in self.tasks if task != 'selftrack']
        repeats = len(hole_tasks)
        stacked_queries = [q.repeat(repeats, 1, 1) for q in queries] if repeats else []
        stacked_context = [c.repeat(repeats, 1, 1) for c in context] if repeats else []
        stacked_sequence = sequence.repeat(repeats, 1, 1) if repeats else None
        stacked_mask = torch.cat([masks[task] for task in hole_tasks]) if repeats else None
        batch_size = queries[0].shape[0]
        for tag, model, args, _epoch in self.models:
            prediction_grid = {}
            if repeats:
                # Each window keeps its original mask. This only batches the
                # five independent forward calls; there is no batch norm.
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=bool(args.amp)):
                    combined = model(stacked_queries, stacked_sequence, stacked_context,
                                     position_mask=stacked_mask)
                prediction_grid = {task: [p[k*batch_size:(k+1)*batch_size] for p in combined]
                                   for k, task in enumerate(hole_tasks)}
            for task in self.tasks:
                hide = masks[task]
                keep = cpg & hide.squeeze(-1).bool()
                if task == 'selftrack':
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=bool(args.amp)):
                        predictions = model(queries, sequence, context, position_mask=hide,
                                            query_present=[yes, no], track_present=[yes, yes],
                                            sequence_present=yes)
                else:
                    predictions = prediction_grid[task]
                for i, name in enumerate(['5mc', '5hmc']):
                    p, y = predictions[i].squeeze(-1).float(), queries[i].squeeze(-1)
                    if not bool(torch.isfinite(p[keep]).all()):
                        raise ValueError(f'{tag}/{task}: nonfinite predictions')
                    self.sums[tag, task, name, 'all_cpg'] += moments(p, y, keep)
                    self.sums[tag, task, name, 'observed_cpg'] += moments(p, y, keep & coverage[i])
        torch.cuda.synchronize(self.device)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--models', required=True)
    parser.add_argument('--devices', default='cuda:0,cuda:1')
    parser.add_argument('--tasks', default='hole0,hole10,hole25,hole50,hole100,selftrack')
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--max-batches', type=int, default=0)
    opts = parser.parse_args()
    torch.set_num_threads(2)
    out = Path(opts.out)
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    manifest = json.loads(Path(opts.manifest).read_text())
    entries = []
    for tag in opts.models.split(','):
        entry = manifest[tag]
        if entry['cohort'] != 'current_val':
            raise ValueError('Legacy split cannot be mixed into this comparison')
        args = Namespace(**json.loads(Path(entry['metadata']).read_text())['args'])
        if args.mask_fraction != 0.15:
            raise ValueError('This grid fixes mask fraction at 0.15')
        entries.append((tag, entry, args))
    ref_args = Namespace(**vars(entries[0][2]))
    ref_args.batch_size, ref_args.num_workers = 32, opts.num_workers
    prep_dir = out.parent / ('data_' + out.stem)
    prep_dir.mkdir(parents=True, exist_ok=True)
    ref_args.output_csv, ref_args.timestamp = str(prep_dir / 'eval.csv'), 'validation'
    meta = json.loads(Path(entries[0][1]['metadata']).read_text())
    prepared = R.prepare_data(int(meta['results'][0]['num_dmrs']), ref_args,
                              ['5mc', '5hmc', 'atac', 'rna'])
    loader = torch.utils.data.DataLoader(
        WithCoverage(prepared.val_loader.dataset), batch_size=32, shuffle=False,
        num_workers=opts.num_workers, pin_memory=True,
        prefetch_factor=2 if opts.num_workers else None)
    devices, tasks = opts.devices.split(','), opts.tasks.split(',')
    for task in tasks:
        if task != 'selftrack' and (not task.startswith('hole') or not task[4:].isdigit()):
            raise ValueError(f'Unknown task {task}')
    workers = [HoleWorker(device, entries[i::len(devices)], prepared.seq_len, tasks)
               for i, device in enumerate(devices) if entries[i::len(devices)]]
    start, seen = time.time(), 0
    print(json.dumps({'event': 'start', 'models': opts.models, 'tasks': tasks,
                      'windows': prepared.val_regions, 'batches': len(loader)}), flush=True)
    with ThreadPoolExecutor(max_workers=len(workers)) as executor:
        for i, batch in enumerate(loader):
            masks = {task: R.sample_cpg_pair_masks(batch[5], 0.15,
                     0 if task == 'selftrack' else int(task[4:]), seed=2007 + i)[0]
                     for task in tasks}
            futures = [executor.submit(worker.step, batch, masks) for worker in workers]
            for future in futures:
                future.result()
            seen += batch[0].shape[0]
            if (i + 1) % 10 == 0:
                print(json.dumps({'event': 'progress', 'batches': i + 1,
                                  'windows': seen, 'seconds': round(time.time() - start)}), flush=True)
            if opts.max_batches and i + 1 >= opts.max_batches:
                break
    protocol = {'split': 'val', 'n_windows': seen, 'expected_windows': prepared.val_regions,
                'complete': seen == prepared.val_regions, 'batch_size': 32, 'eval_mask_seed': 2007,
                'mask_fraction': 0.15, 'loss_mask_mode': 'hide_cpg',
                'val_bed_sha256': hashlib.sha256((prep_dir / 'validation_val_regions.bed').read_bytes()).hexdigest(),
                'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'seconds': round(time.time() - start)}
    with out.open('w') as handle:
        for worker in workers:
            for tag, _model, _args, epoch in worker.models:
                for (model_tag, task, name, support), sums in worker.sums.items():
                    if model_tag == tag:
                        row = {'model': tag, 'epoch': epoch, 'task': task, 'track': name,
                               'support': support, **scores(sums), **protocol}
                        handle.write(json.dumps(row) + '\n')
                        print(json.dumps(row), flush=True)
    print(f'[done] {out}', flush=True)


if __name__ == '__main__':
    main()
