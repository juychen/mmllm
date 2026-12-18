"""Naive observed-context direction baselines and ATAC-stratified concordance.

Reads the per-DMR table of the unmasked-context swap run, measures the raw
ATAC / RNA signal in the same DMRs (group tracks), and asks:

  1. does the sign of the *observed* ATAC or RNA change predict the DMR
     direction (sign of 5mC/5hmC change), the way the model is asked to?
  2. is the model's direction skill concentrated in DMRs where ATAC changes
     strongly (the DMR x DAR intersection argument)?
  3. how much does swapping each context modality actually move the model's
     predictions?

Outputs (in --dir):
  naive_baselines.tsv       sign(observed delta ATAC/RNA/other) vs model arms
  atac_strata.tsv           concordance by |delta ATAC| quartile
  prediction_sensitivity.tsv  mean |prediction change| when a context is swapped
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig

CONDITIONS = ('MW', 'MC')
REGIONS = ['AMY', 'HIP', 'PFC']
EPS = 1e-6 + 1e-12


def bw_open(path, chroms_hint):
    bw = pyBigWig.open(str(path))
    return bw


def track_mean(bw, chrom, start, end):
    chroms = bw.chroms()
    name = 'chr' + chrom if 'chr' + chrom in chroms else chrom
    if name not in chroms:
        return np.nan
    s0 = max(0, int(start) - 1)          # dmr start/end are 1-based closed
    e0 = min(int(chroms[name]), int(end))
    if e0 <= s0:
        return np.nan
    v = bw.stats(name, s0, e0, type='mean')[0]
    return float(v) if v is not None else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', type=Path, required=True)
    p.add_argument('--root', type=Path, default=Path('/tmp/dmr_ctx_cache'))
    p.add_argument('--rna-root', type=Path, default=Path('/data2st1/junyi/output/sn0615'))
    p.add_argument('--atac-tol', type=float, default=1e-3)
    p.add_argument('--rna-tol', type=float, default=1e-3)
    args = p.parse_args()

    d = args.dir
    x = pd.read_csv(d / 'per_dmr.tsv', sep='\t', dtype={'chr': str})
    x = x[x['n'] > 0].copy()             # same rows the summary scores (covered = n>0)
    x['obs_delta'] = x['obs_MC'] - x['obs_MW']
    x['other_delta'] = x['obs_other_MC'] - x['obs_other_MW']
    x['valid'] = x['obs_delta'].abs().gt(EPS)

    frames = []
    for brain in REGIONS:
        f = x[x['region'] == brain].copy()
        atac = {g: pyBigWig.open(str(args.root / 'atac' / f'{brain}_{g}_track.bw')) for g in CONDITIONS}
        rna = {g: pyBigWig.open(str(args.rna_root / f'BULK_{brain}' / f'{brain}_{g}.bw')) for g in CONDITIONS}
        trip = list(f[['chr', 'start', 'end']].itertuples(index=False))
        for g in CONDITIONS:
            f[f'ATAC_{g}'] = [track_mean(atac[g], c, s, e) for c, s, e in trip]
            f[f'RNA_{g}'] = [track_mean(rna[g], c, s, e) for c, s, e in trip]
        frames.append(f)
    y = pd.concat(frames, ignore_index=True)
    # per_dmr stores the per-condition arms, not the deltas: rebuild them
    y['pred_delta_matched'] = y['matched_MC'] - y['matched_MW']
    for cfg in ['atac_only', 'atac_rna', 'rna_only', 'other_only',
                'swap_atac', 'swap_rna', 'swap_other', 'swap_all']:
        if f'{cfg}_MC' in y.columns and f'{cfg}_MW' in y.columns:
            y[f'pred_delta_{cfg}'] = y[f'{cfg}_MC'] - y[f'{cfg}_MW']
    y['atac_delta'] = y['ATAC_MC'] - y['ATAC_MW']
    y['rna_delta'] = y['RNA_MC'] - y['RNA_MW']
    y['abs_atac'] = y['atac_delta'].abs()
    y['abs_rna'] = y['rna_delta'].abs()
    y['abs_obs'] = y['obs_delta'].abs()

    # ------------------------------------------------------------------ baselines
    rows = []

    def sign_conc(sub, value, tol):
        m = sub['valid'] & np.isfinite(value) & value.abs().gt(tol)
        s = m & (np.sign(value) == np.sign(sub['obs_delta']))
        up = m & (sub['obs_delta'] > 0)
        dn = m & (sub['obs_delta'] < 0)
        bal = 0.5 * (s[up].mean() + s[dn].mean()) if up.any() and dn.any() else np.nan
        maj = max(up.sum(), dn.sum()) / m.sum() if m.sum() else np.nan
        r = np.corrcoef(value[m], sub['obs_delta'][m])[0, 1] if m.sum() > 2 else np.nan
        return dict(N=int(m.sum()), nonflat_frac=float(m.sum() / max(1, sub['valid'].sum())),
                    concordance=float(s[m].mean()) if m.sum() else np.nan,
                    balanced=float(bal), majority=float(maj),
                    r=float(r) if np.isfinite(r) else np.nan,
                    mean_abs_pred=float(value[m].abs().mean()) if m.sum() else np.nan,
                    mean_abs_obs=float(sub['obs_delta'][m].abs().mean()) if m.sum() else np.nan)

    model_cfgs = [c for c in ['matched', 'atac_only', 'atac_rna', 'rna_only', 'other_only',
                              'swap_atac', 'swap_rna', 'swap_other', 'swap_all']
                  if f'pred_delta_{c}' in y.columns]
    for subset in ['AMY', 'HIP', 'PFC', 'All']:
        for mark in ['5mC', '5hmC', 'Both']:
            sub = y if subset == 'All' else y[y['region'] == subset]
            if mark != 'Both':
                sub = sub[sub['mark'] == mark]
            sub = sub[sub['valid']]
            if not len(sub):
                continue
            for name, val, tol in [
                ('obs_ATAC', sub['atac_delta'], args.atac_tol),
                ('obs_RNA', sub['rna_delta'], args.rna_tol),
                ('obs_other', sub['other_delta'], EPS),
                ('neg_obs_other', -sub['other_delta'], EPS),
            ]:
                r = sign_conc(sub, val, tol)
                rows.append(dict(region=subset, mark=mark, predictor=name, **r))
            for cfg in model_cfgs:
                val = sub[f'pred_delta_{cfg}'] if f'pred_delta_{cfg}' in sub.columns else None
                if val is None:
                    continue
                r = sign_conc(sub, val, EPS)
                rows.append(dict(region=subset, mark=mark, predictor=cfg, **r))
    naive = pd.DataFrame(rows)
    naive.to_csv(d / 'naive_baselines.tsv', sep='\t', index=False, float_format='%.6g')

    # ------------------------------------------------------------ ATAC strata
    srows = []
    for subset in ['AMY', 'HIP', 'PFC', 'All']:
        for mark in ['5mC', '5hmC']:
            sub = y if subset == 'All' else y[y['region'] == subset]
            sub = sub[(sub['mark'] == mark) & sub['valid'] & np.isfinite(sub['abs_atac'])]
            if not len(sub):
                continue
            qs = sub['abs_atac'].quantile([0.25, 0.5, 0.75]).to_numpy()
            edges = [-np.inf, *qs, np.inf]
            labels = ['Q1 (weakest)', 'Q2', 'Q3', 'Q4 (strongest)']
            sub = sub.copy()
            sub['atac_bin'] = pd.cut(sub['abs_atac'], bins=edges, labels=labels, include_lowest=True)
            for b in labels:
                s = sub[sub['atac_bin'] == b]
                if not len(s):
                    continue

                def conc(col):
                    v = s[col].to_numpy()
                    m = np.isfinite(v) & (np.abs(v) > EPS)
                    if not m.any():
                        return np.nan
                    return float((np.sign(v[m]) == np.sign(s['obs_delta'].to_numpy()[m])).mean())

                at = s['atac_delta'].to_numpy()
                srows.append(dict(
                    region=subset, mark=mark, atac_bin=b, N=int(len(s)),
                    atac_q_lo=float(s['abs_atac'].min()), atac_q_hi=float(s['abs_atac'].max()),
                    mean_abs_atac=float(s['abs_atac'].mean()),
                    mean_abs_obs=float(s['abs_obs'].mean()),
                    naive_atac_conc=conc('atac_delta'), naive_rna_conc=conc('rna_delta'),
                    naive_other_conc=conc('other_delta'),
                    matched_conc=conc('pred_delta_matched'),
                    atac_only_conc=conc('pred_delta_atac_only'),
                    atac_rna_conc=conc('pred_delta_atac_rna') if 'pred_delta_atac_rna' in s.columns else np.nan,
                    rna_only_conc=conc('pred_delta_rna_only') if 'pred_delta_rna_only' in s.columns else np.nan,
                    other_only_conc=conc('pred_delta_other_only') if 'pred_delta_other_only' in s.columns else np.nan,
                    r_atac_obs=float(np.corrcoef(at, s['obs_delta'].to_numpy())[0, 1]) if len(s) > 2 else np.nan,
                ))
    pd.DataFrame(srows).to_csv(d / 'atac_strata.tsv', sep='\t', index=False, float_format='%.6g')

    # -------------------------------------------------- prediction sensitivity
    prows = []
    sens_cfgs = [c for c in ['swap_atac', 'swap_rna', 'swap_other', 'swap_all',
                             'atac_rna', 'rna_only', 'other_only', 'atac_only']
                 if f'{c}_MW' in y.columns]
    for subset in ['AMY', 'HIP', 'PFC', 'All']:
        for mark in ['5mC', '5hmC', 'Both']:
            sub = y if subset == 'All' else y[y['region'] == subset]
            if mark != 'Both':
                sub = sub[sub['mark'] == mark]
            sub = sub[sub['valid']]
            if not len(sub):
                continue
            base_mw, base_mc = sub['matched_MW'].to_numpy(), sub['matched_MC'].to_numpy()
            base_d = sub['pred_delta_matched'].to_numpy()
            for cfg in sens_cfgs:
                col = f'{cfg}_MW' if cfg != 'atac_only' else 'atac_only_MW'
                if f'{cfg}_MW' not in sub.columns or f'{cfg}_MC' not in sub.columns:
                    continue
                d_mw = np.abs(sub[f'{cfg}_MW'].to_numpy() - base_mw)
                d_mc = np.abs(sub[f'{cfg}_MC'].to_numpy() - base_mc)
                d_d = np.abs(sub[f'pred_delta_{cfg}'].to_numpy() - base_d)
                ok = np.isfinite(d_mw) & np.isfinite(d_mc) & np.isfinite(d_d)
                if not ok.any():
                    continue
                prows.append(dict(
                    region=subset, mark=mark, config=cfg,
                    mean_abs_change_MW=float(d_mw[ok].mean()),
                    mean_abs_change_MC=float(d_mc[ok].mean()),
                    mean_abs_change_delta=float(d_d[ok].mean()),
                    mean_abs_obs_delta=float(sub['obs_delta'][ok].abs().mean()),
                    mean_abs_matched_delta=float(np.abs(base_d)[ok].mean()),
                    change_frac_of_obs=float(d_d[ok].mean() / sub['obs_delta'][ok].abs().mean()),
                ))
    pd.DataFrame(prows).to_csv(d / 'prediction_sensitivity.tsv', sep='\t', index=False, float_format='%.6g')

    print('naive', len(naive), 'strata', len(srows), 'sensitivity', len(prows))
    show = naive[(naive.region == 'All')]
    print(show.pivot_table(index='predictor', columns='mark', values='concordance', sort=False).round(3).to_string())
    print('N per predictor (All, 5mC/5hmC):')
    print(show.pivot_table(index='predictor', columns='mark', values='N', sort=False).to_string())


if __name__ == '__main__':
    main()
