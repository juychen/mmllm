#!/usr/bin/env python
"""Track-name-based whole-track validation for the two legacy architectures.

Uses their common legacy validation set, kept separate from the current split.
In four-head models, 5hmC is query index 1, not the last (RNA) query.
"""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import torch

import run_multiquery_pretraining as R
from eval_wholetrack_val import WithCoverage, moments, scores


class Worker:
    def __init__(self, tag, entry, device, seq_len):
        self.tag, self.device = tag, torch.device(device)
        self.args = Namespace(**json.loads(Path(entry['metadata']).read_text())['args'])
        self.q, self.c = R.resolve_track_layout(self.args)
        self.model = R.MultiQueryMaskedPretrainingModel(
            seq_len=seq_len, hidden_dim=self.args.hidden_dim,
            use_positional_encoding=self.args.use_positional_encoding,
            num_blocks=self.args.num_blocks, fusion_type=self.args.fusion_type,
            num_queries=len(self.q), num_context_tracks=len(self.c), context_mode=self.args.context_mode,
        ).to(self.device)
        self.epoch, _ = R.load_model_from_checkpoint(self.model, entry['checkpoint'], self.device)
        self.model.eval()
        self.sums = {(task, name, support): torch.zeros(8, dtype=torch.float64, device=self.device)
                     for task, names in [('5mc', ['5mc']), ('5hmc', ['5hmc']), ('both', ['5mc', '5hmc'])]
                     for name in names for support in ['all_cpg', 'observed_cpg']}

    @torch.inference_mode()
    def step(self, batch):
        torch.cuda.set_device(self.device)
        tracks = {name: tensor.to(self.device, non_blocking=True)
                  for name, tensor in zip(['5mc', '5hmc', 'atac', 'rna'], batch[:4])}
        sequence = batch[4].to(self.device, non_blocking=True)
        cpg = R.find_forward_cpg_positions(batch[5]).to(self.device)
        coverage = {name: tensor.to(self.device, non_blocking=True)
                    for name, tensor in zip(['5mc', '5hmc'], batch[6:8])}
        yes = torch.ones(sequence.shape[0], 1, 1, device=self.device)
        no = torch.zeros_like(yes)
        for task, absent in [('5mc', ['5mc']), ('5hmc', ['5hmc']), ('both', ['5mc', '5hmc'])]:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=bool(self.args.amp)):
                predictions = self.model([tracks[t] for t in self.q], sequence,
                                         [tracks[t] for t in self.c], position_mask=None,
                                         query_present=[no if t in absent else yes for t in self.q],
                                         track_present=[no if t in absent else yes for t in self.c],
                                         sequence_present=yes)
            for name in absent:
                pred, target = predictions[self.q.index(name)].squeeze(-1).float(), tracks[name].squeeze(-1)
                if not bool(torch.isfinite(pred[cpg]).all()):
                    raise ValueError(f'{self.tag}/{task}: nonfinite predictions')
                self.sums[task, name, 'all_cpg'] += moments(pred, target, cpg)
                self.sums[task, name, 'observed_cpg'] += moments(pred, target, cpg & coverage[name])
        torch.cuda.synchronize(self.device)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    opts = parser.parse_args()
    torch.set_num_threads(2)
    out = Path(opts.out)
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    manifest = json.loads(Path(opts.manifest).read_text())
    args = Namespace(**json.loads(Path(manifest['old2head']['metadata']).read_text())['args'])
    args.batch_size, args.num_workers = 32, 8
    prep_dir = out.parent / ('data_' + out.stem)
    prep_dir.mkdir(parents=True, exist_ok=True)
    args.output_csv, args.timestamp = str(prep_dir / 'eval.csv'), 'validation'
    prepared = R.prepare_data(80137, args, ['5mc', '5hmc', 'atac', 'rna'])
    loader = torch.utils.data.DataLoader(WithCoverage(prepared.val_loader.dataset),
                                        batch_size=32, num_workers=8, shuffle=False,
                                        pin_memory=True, prefetch_factor=2)
    workers = [Worker('old2head', manifest['old2head'], 'cuda:6', prepared.seq_len),
               Worker('fourhead', manifest['fourhead'], 'cuda:1', prepared.seq_len)]
    start, seen = time.time(), 0
    print(json.dumps({'event': 'start', 'cohort': 'legacy_val',
                      'windows': prepared.val_regions, 'batches': len(loader)}), flush=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        for i, batch in enumerate(loader):
            futures = [executor.submit(worker.step, batch) for worker in workers]
            for future in futures:
                future.result()
            seen += batch[0].shape[0]
            if (i + 1) % 10 == 0:
                print(json.dumps({'event': 'progress', 'batches': i + 1, 'windows': seen,
                                  'seconds': round(time.time() - start)}), flush=True)
    protocol = {'cohort': 'legacy_val', 'split': 'val', 'n_windows': seen,
                'expected_windows': prepared.val_regions, 'complete': seen == prepared.val_regions,
                'position_mask': None, 'other_tracks': 'fully present',
                'val_bed_sha256': hashlib.sha256((prep_dir / 'validation_val_regions.bed').read_bytes()).hexdigest(),
                'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'seconds': round(time.time() - start)}
    with out.open('w') as handle:
        for worker in workers:
            for (task, name, support), sums in worker.sums.items():
                row = {'model': worker.tag, 'epoch': worker.epoch, 'task': 'whole_' + task,
                       'track': name, 'support': support, **scores(sums), **protocol}
                handle.write(json.dumps(row) + '\n')
                print(json.dumps(row), flush=True)
    print(f'[done] {out}', flush=True)


if __name__ == '__main__':
    main()
