"""Unmasked-context condition swaps on group-level CG DMRs.

For every DMR the modification it was called for is masked as a whole track and
predicted from DNA plus the remaining context tracks: the *other* modification,
ATAC and RNA.  Each context modality is taken either from the sample being
predicted ('own'), from the opposite condition ('other') or masked ('mask'),
giving a 2x2x2 factorial (matched / single & double swaps / swap_all), an
ATAC-only reconstruction of the earlier experiment, and a DNA-only control.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyBigWig
import pysam
import torch
from torch.utils.data import DataLoader, Dataset

from models import MultiQueryMaskedPretrainingModel
from data import scale_atac_tensor, fast_tabix_to_track
from dmr_atac_swap import (
    L, MARKS, CONDITIONS, MODELS, BASES, make_windows, coverage, load_model,
)

# 'own' = condition of the sample being predicted, 'other' = the opposite condition.
CONFIGS = {
    'matched':         dict(atac='own',   rna='own',   other='own'),
    'swap_atac':       dict(atac='other', rna='own',   other='own'),
    'swap_rna':        dict(atac='own',   rna='other', other='own'),
    'swap_other':      dict(atac='own',   rna='own',   other='other'),
    'swap_atac_rna':   dict(atac='other', rna='other', other='own'),
    'swap_atac_other': dict(atac='other', rna='own',   other='other'),
    'swap_rna_other':  dict(atac='own',   rna='other', other='other'),
    'swap_all':        dict(atac='other', rna='other', other='other'),
    'atac_only':       dict(atac='own',   rna='mask',  other='mask'),
    'atac_rna':        dict(atac='own',   rna='own',   other='mask'),
    'rna_only':        dict(atac='mask',  rna='own',   other='mask'),
    'other_only':      dict(atac='mask',  rna='mask',  other='own'),
    'dna':             dict(atac='mask',  rna='mask',  other='mask'),
}
DEFAULT_CONFIGS = ['matched', 'swap_atac', 'swap_rna', 'swap_other',
                   'swap_all', 'atac_only', 'dna']


class Windows(Dataset):
    """16 kb windows around DMRs: DNA, ATAC, RNA, dense methylation tracks, truth."""

    def __init__(self, root, brain, windows, rna_root):
        self.root, self.brain, self.windows = Path(root), brain, windows
        self.rna_root = Path(rna_root)

    def __len__(self):
        return len(self.windows)

    def _open(self):
        self.fa = pysam.FastaFile(str(self.root / 'GRCm38.p6.genome.fa'))
        self.atac = [pyBigWig.open(str(self.root / 'atac' / f'{self.brain}_{g}_track.bw'))
                     for g in CONDITIONS]
        self.rna = [pyBigWig.open(str(self.rna_root / f'BULK_{self.brain}' / f'{self.brain}_{g}.bw'))
                    for g in CONDITIONS]
        self.meth = [pysam.TabixFile(str(self.root / 'processed_meth' / f'{g}_{self.brain}.CG.{m}.bedGraph.gz'))
                     for m in ('m', 'h') for g in CONDITIONS]

    @staticmethod
    def _bw_values(bw, chrom, lo):
        name = 'chr' + chrom if 'chr' + chrom in bw.chroms() else chrom
        return np.nan_to_num(bw.values(name, lo + 1, lo + L + 1, numpy=True), nan=0.0).astype(np.float32)

    def __getitem__(self, index):
        if not hasattr(self, 'fa'):
            self._open()
        chrom, lo, records = self.windows[index]
        seq = np.frombuffer(self.fa.fetch('chr' + chrom, lo, lo + L).upper().encode(), dtype=np.uint8)
        assert len(seq) == L
        cpg = (seq[:-1] == 67) & (seq[1:] == 71)
        atac = np.stack([self._bw_values(bw, chrom, lo) for bw in self.atac])
        rna = np.stack([self._bw_values(bw, chrom, lo) for bw in self.rna])
        # (mark, condition, position): dense track aligned to DNA (index 0 = 0-based lo)
        methyl = np.stack([np.stack([fast_tabix_to_track(self.meth[k * 2 + c], chrom, lo + 1, lo + L)
                                     for c in (0, 1)]) for k in (0, 1)]).astype(np.float32)
        sites = []
        for i, a1, b in records:
            a = a1 - 1  # source calls are 1-based closed; reference tracks use BED
            relative = np.flatnonzero(cpg[a - lo:b - lo])
            obs = np.stack([coverage(t, chrom, a, b)[relative] for t in self.meth]).reshape(2, 2, -1)
            for k in (0, 1):
                # sanity: the dense input track must equal the truth track at the CpGs
                dense = methyl[k][:, a - lo + relative]
                ok = np.isfinite(obs[k]) & np.isfinite(dense)
                assert np.allclose(dense[ok], obs[k][ok], atol=1e-3), (chrom, a, b, k)
            per_mark = []
            for k in (0, 1):
                paired = np.isfinite(obs[k]).all(axis=0)
                y = obs[k][:, paired].mean(axis=1) if paired.any() else np.full(2, np.nan)
                cols = relative[paired] + a - lo
                per_mark.append((paired, y, int(paired.sum()), cols))
            sites.append((i, len(relative), per_mark))
        return BASES[seq], atac, rna, methyl, sites


def collate(batch):
    return (torch.from_numpy(np.stack([x[0] for x in batch])),
            torch.from_numpy(np.stack([x[1] for x in batch])),
            torch.from_numpy(np.stack([x[2] for x in batch])),
            torch.from_numpy(np.stack([x[3] for x in batch])),
            [x[4] for x in batch])


@torch.inference_mode()
def forward_config(net, spec, bases, atac, rna, methyl):
    n = len(bases)
    dna = torch.eye(4, device='cuda')[bases.cuda().long()]
    z = torch.zeros((n, L, 1), device='cuda')
    no = torch.zeros((n, 1, 1), device='cuda')
    yes = torch.ones((n, 1, 1), device='cuda')
    tp = [yes if spec['atac'] != 'mask' else no, yes if spec['rna'] != 'mask' else no]

    def scaled(t, src, c):
        if src == 'mask':
            return torch.zeros((n, L, 1), device='cuda')
        x = t[:, c] if src == 'own' else t[:, 1 - c]
        return scale_atac_tensor(x.cuda(), 'minmax')[:, :, None]

    outs = {}
    if spec['other'] == 'mask':
        # both query tracks masked: one row per (condition, window); both heads valid
        conds = (0,) if (spec['atac'] == 'mask' and spec['rna'] == 'mask') else (0, 1)
        for c in conds:
            y = net([z, z], dna, [scaled(atac, spec['atac'], c), scaled(rna, spec['rna'], c)],
                    query_present=[no, no], track_present=tp)
            for k in (0, 1):
                outs[(c, k)] = y[k].squeeze(-1)
        return outs
    for c in (0, 1):
        for k in (0, 1):
            o = 1 - k
            mo = methyl[:, o, c] if spec['other'] == 'own' else methyl[:, o, 1 - c]
            mo = mo.cuda()[:, :, None]
            if k == 0:      # target 5mC masked, 5hmC present
                q = [torch.zeros_like(mo), mo]
                qp = [no, yes]
            else:           # target 5hmC masked, 5mC present
                q = [mo, torch.zeros_like(mo)]
                qp = [yes, no]
            y = net(q, dna, [scaled(atac, spec['atac'], c), scaled(rna, spec['rna'], c)],
                    query_present=qp, track_present=tp)
            outs[(c, k)] = y[k].squeeze(-1)
    return outs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('brain', choices=['AMY', 'HIP', 'PFC'])
    p.add_argument('--model', choices=MODELS, default='pool6')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--rna-root', type=Path, default=Path('/data2st1/junyi/output/sn0615'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--configs', default=','.join(DEFAULT_CONFIGS))
    p.add_argument('--batch', type=int, default=24)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--tag', default='')
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    configs = [c.strip() for c in args.configs.split(',') if c.strip()]
    assert configs and all(c in CONFIGS for c in configs)

    df = pd.read_csv(args.out / 'input_calls.tsv', sep='\t', dtype={'chr': str})
    df = df[df.region.eq(args.brain)].sort_values(['chr', 'start', 'end', 'mod']).reset_index(drop=True)
    assert not df.dmr.duplicated().any() and df['mod'].isin(MARKS).all()
    with pysam.FastaFile(str(args.root / 'GRCm38.p6.genome.fa')) as fa:
        windows = make_windows(df, dict(zip(fa.references, fa.lengths)))[:args.limit]
    if args.shards > 1:
        windows = windows[args.shard::args.shards]
    print(args.brain, len(df), len(windows), MODELS[args.model], configs, flush=True)

    loader = iter(DataLoader(Windows(args.root, args.brain, windows, args.rna_root), batch_size=args.batch,
                             collate_fn=collate, num_workers=args.workers))
    net = load_model(MODELS[args.model])
    rows = []
    start = time.monotonic()
    for step, (dna_b, atac_b, rna_b, methyl_b, sites_b) in enumerate(loader):
        outs = {cfg: forward_config(net, CONFIGS[cfg], dna_b, atac_b, rna_b, methyl_b) for cfg in configs}
        for j, group in enumerate(sites_b):
            for i, nref, per_mark in group:
                k = 0 if df['mod'].iat[i] == '5mC' else 1
                paired, y, n, cols = per_mark[k]
                other = per_mark[1 - k]
                cols_t = torch.as_tensor(cols, device='cuda')
                row = {'idx': i, 'nref': nref, 'n': n,
                       'obs_MW': float(y[0]), 'obs_MC': float(y[1]),
                       'obs_other_MW': float(other[1][0]), 'obs_other_MC': float(other[1][1]),
                       'n_other': int(other[2])}
                for cfg in configs:
                    o = outs[cfg]
                    if cfg == 'dna':
                        row['dna'] = float(o[(0, k)][j][cols_t].double().mean()) if len(cols) else np.nan
                    else:
                        for c, cn in enumerate(CONDITIONS):
                            row[f'{cfg}_{cn}'] = (float(o[(c, k)][j][cols_t].double().mean())
                                                  if len(cols) else np.nan)
                rows.append(row)
        if step % 10 == 0:
            print(step, len(rows), round(time.monotonic() - start, 1), flush=True)

    res = pd.DataFrame(rows)
    # internal consistency: swap_all for one condition == matched context of the opposite one
    if {'matched', 'swap_all'} <= set(configs):
        for cn, on in (('MW', 'MC'), ('MC', 'MW')):
            a, b = res[f'swap_all_{cn}'].to_numpy(), res[f'matched_{on}'].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            assert np.allclose(a[ok], b[ok], atol=1e-3), cn
    res = res.join(df, on='idx')
    res.insert(1, 'mark', res['mod'])
    assert res.n.le(res.nref).all()
    path = args.out / (args.model + '_ctx_' + args.brain
                       + (f'_{args.shard}' if args.shards > 1 else '')
                       + args.tag
                       + ('_test' if args.limit else '') + '.tsv')
    res.drop(columns='idx').to_csv(path, sep='\t', index=False, float_format='%.10g')
    print('done', path, len(res), round(time.monotonic() - start, 1))


if __name__ == '__main__':
    main()
