#!/usr/bin/env python3
"""Summarise the unmasked-context condition-swap experiment (dmr_context_swap.py).

For every DMR in input_calls.tsv there is an observed control and disease level of the
DMR's own modification (obs_MW, obs_MC) and model predictions under several context
configurations:

  matched       ATAC, RNA and the other modification from the sample's own condition
  swap_atac     ATAC from the opposite condition; RNA and other modification own
  swap_rna      RNA from the opposite condition; ATAC and other modification own
  swap_other    other modification from the opposite condition; ATAC and RNA own
  swap_all      ATAC, RNA and other modification all from the opposite condition
  atac_only     RNA and both methylations masked (reconstruction of the earlier
                dmr_atac_swap experiment)
  dna           DNA only

For a configuration and a condition c the arm prediction cfg_c is the model output for
the target modification of condition c given that configuration's context. The observed
condition contrast is obs_delta = obs_MC - obs_MW, the predicted contrast is
pred_delta = cfg_MC - cfg_MW. All values and errors are in percentage points.

Outputs (written next to the inputs, i.e. --dir):
  per_dmr.tsv          per-DMR derived columns
  summary.tsv          region x mark x config long table (all metrics)
  summary_compact.tsv  key metrics per region x mark x config
  other_modality.tsv   does the unmasked other modification itself encode the direction?
  boot.tsv             2 Mb genomic-block bootstrap CIs (seed 6015, 2000 replicates)
  qa/checks.txt        identity checks against the previous masked experiment

The script is deterministic and can be re-run on the five shard files.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EPS = 1e-6 + 1e-12
EXTRA = ['atac_rna', 'rna_only', 'other_only']
BASE_CONFIGS = ['matched', 'swap_atac', 'swap_rna', 'swap_other', 'swap_all', 'atac_only', 'dna']
CONFIGS = BASE_CONFIGS + EXTRA
PRED = [c for c in CONFIGS if c != 'dna']          # arms with a model prediction per condition
CONTRAST = [c for c in PRED if c != 'matched']     # every arm compared against the matched arm
SWAPS = ['swap_atac', 'swap_rna', 'swap_other', 'swap_all']
BASELINES = ['atac_only', 'dna']
ARMS = ['MW', 'MC']
REGIONS = ['AMY', 'HIP', 'PFC', 'All']
MARKS = ['5mC', '5hmC', 'Both']
BLOCK_BP = 2_000_000
REPS = 2000
SEED = 6015
SHARD_FILES = ['AMY_0', 'AMY_1', 'HIP', 'PFC_0', 'PFC_1']
N_CALLS = 75106


# ----------------------------------------------------------------------------- loading
def load(d: Path, partial: bool = False) -> pd.DataFrame:
    frames = []
    for f in SHARD_FILES:
        p = d / f'pool6_ctx_{f}.tsv'
        if not p.exists():
            if partial:
                continue
            raise FileNotFoundError(p)
        frames.append(pd.read_csv(p, sep='\t', dtype={'chr': str}))
    x = pd.concat(frames, ignore_index=True)
    calls = pd.read_csv(d / 'input_calls.tsv', sep='\t', dtype={'chr': str})
    if not partial:
        assert len(x) == len(calls) == N_CALLS, (len(x), len(calls))
    assert not x.duplicated(['region', 'dmr']).any(), 'duplicate (region, dmr)'
    y = x.merge(calls[['region', 'dmr', 'chr', 'start', 'end', 'mod']], on=['region', 'dmr'],
                how='left', suffixes=('', '_call'), validate='one_to_one')
    assert y['chr_call'].notna().all(), 'rows missing from input_calls'
    assert (y['chr'] == y['chr_call']).all() and (y['mark'] == y['mod_call']).all()
    assert (y['start'] == y['start_call']).all() and (y['end'] == y['end_call']).all()
    assert x['n'].le(x['nref']).all()
    # optional extra arms (atac_rna / rna_only / other_only) written by separate shards
    ep = sorted(d.glob('pool6_ctx_*_extra*.tsv'))
    if ep:
        ex = pd.concat([pd.read_csv(p, sep='\t', dtype={'chr': str}) for p in ep], ignore_index=True)
        if not partial:
            assert len(ex) == len(x) == N_CALLS, ('extra rows', len(ex))
        assert not ex.duplicated(['region', 'dmr']).any(), 'duplicate (region, dmr) in extra shards'
        xi = x.set_index(['region', 'dmr'])
        exi = ex.set_index(['region', 'dmr'])
        if partial:
            assert set(exi.index) <= set(xi.index), 'extra shard keys not in main shards'
        else:
            assert set(exi.index) == set(xi.index), 'extra shard keys differ from main shards'
        exi = exi.reindex(xi.index)
        for cfg in EXTRA:
            for c in ARMS:
                assert f'{cfg}_{c}' in ex.columns, f'extra shards missing {cfg}_{c}'
                x[f'{cfg}_{c}'] = exi[f'{cfg}_{c}'].to_numpy()
    return x


# ---------------------------------------------------------------------------- deriving
def derive(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    x['obs_delta'] = x['obs_MC'] - x['obs_MW']
    x['other_delta'] = x['obs_other_MC'] - x['obs_other_MW']
    x['covered'] = x['n'] > 0
    x['valid'] = x['covered'] & x['obs_delta'].abs().gt(EPS)
    x['other_valid'] = x['covered'] & x['other_delta'].abs().gt(EPS)
    x['other_same'] = x['other_valid'] & x['valid'] & (np.sign(x['other_delta']) == np.sign(x['obs_delta']))

    for cfg in CONFIGS:
        if cfg == 'dna':
            x[f'pred_delta_{cfg}'] = np.nan
            x[f'mae_delta_{cfg}'] = np.nan
            x[f'mae_level_{cfg}'] = 0.5 * ((x['obs_MW'] - x['dna']).abs() + (x['obs_MC'] - x['dna']).abs())
            x[f'same_{cfg}'] = False
            x[f'nonflat_{cfg}'] = False
        else:
            pd_ = x[f'{cfg}_MC'] - x[f'{cfg}_MW']
            x[f'pred_delta_{cfg}'] = pd_
            x[f'mae_delta_{cfg}'] = (x['obs_delta'] - pd_).abs()
            x[f'mae_level_{cfg}'] = 0.5 * ((x['obs_MW'] - x[f'{cfg}_MW']).abs()
                                            + (x['obs_MC'] - x[f'{cfg}_MC']).abs())
            x[f'same_{cfg}'] = (x['valid'] & pd_.abs().gt(EPS)
                                & (np.sign(x['obs_delta']) == np.sign(pd_)))
            x[f'nonflat_{cfg}'] = x['covered'] & pd_.abs().gt(EPS)

    for cfg in CONFIGS:
        if cfg == 'matched':
            for c in ARMS:
                x[f'gain_{cfg}_{c}'] = 0.0
                x[f'matched_closer_{cfg}_{c}'] = False
                x[f'swapped_closer_{cfg}_{c}'] = False
            continue
        for c in ARMS:
            pc = x['dna'] if cfg == 'dna' else x[f'{cfg}_{c}']
            pm = x[f'matched_{c}']
            g = (x[f'obs_{c}'] - pc).abs() - (x[f'obs_{c}'] - pm).abs()
            x[f'gain_{cfg}_{c}'] = g
            x[f'matched_closer_{cfg}_{c}'] = x['covered'] & g.gt(EPS)
            x[f'swapped_closer_{cfg}_{c}'] = x['covered'] & g.lt(-EPS)
    return x


# --------------------------------------------------------------------------- summarise
def summarize(x: pd.DataFrame, subset: str, mark: str, cfg: str) -> dict:
    f = x if mark == 'Both' else x[x['mark'] == mark]
    cov = f[f['covered'] & np.isfinite(f[f'mae_level_{cfg}'])]
    y = cov[cov['valid'] & np.isfinite(cov[f'pred_delta_{cfg}'])]
    s = y[f'same_{cfg}']
    up = y['obs_delta'] > 0
    dn = ~up
    pred = y[f'pred_delta_{cfg}']
    nonflat = pred.abs() > EPS
    r = y['obs_delta'].corr(pred) if len(y) > 2 else np.nan
    out = dict(
        region=subset, mark=mark, config=cfg,
        calls=len(f), covered=len(cov), observed_ties=len(cov) - len(y),
        N=len(y), correct=int(s.sum()),
        concordance=float(s.mean()) if len(y) else np.nan,
        conditional_concordance=float(s[nonflat].mean()) if nonflat.any() else np.nan,
        pred_ties=int((~nonflat).sum()),
        up=int(up.sum()), up_ok=int((s & up).sum()),
        down=int(dn.sum()), down_ok=int((s & dn).sum()),
        balanced=float((s[up].mean() + s[dn].mean()) / 2) if up.any() and dn.any() else np.nan,
        majority=float(max(up.mean(), dn.mean())) if len(y) else np.nan,
        pred_up=float((pred > EPS).mean()) if len(y) else np.nan,
        r=float(r), mean_abs_obs=float(y['obs_delta'].abs().mean()) if len(y) else np.nan,
        mean_abs_pred=float(pred.abs().mean()) if len(y) else np.nan,
        mae_delta=float((cov['obs_delta'] - cov[f'pred_delta_{cfg}']).abs().mean()) if len(cov) and cfg != 'dna' else np.nan,
        level_mae=float(cov[f'mae_level_{cfg}'].mean()) if len(cov) else np.nan,
        blocks=int((f['chr'].astype(str) + ':' + ((f['start'].astype('int64') + f['end'].astype('int64')) // BLOCK_BP).astype(str)).nunique()),
    )
    if cfg != 'matched':
        for c in ARMS:
            out[f'matched_closer_{c}'] = int(cov[f'matched_closer_{cfg}_{c}'].sum())
            out[f'swapped_closer_{c}'] = int(cov[f'swapped_closer_{cfg}_{c}'].sum())
            out[f'tie_{c}'] = len(cov) - out[f'matched_closer_{c}'] - out[f'swapped_closer_{c}']
            out[f'closer_frac_{c}'] = (out[f'matched_closer_{c}'] / len(cov)) if len(cov) else np.nan
        out['matched_closer_both'] = int((cov[f'matched_closer_{cfg}_MW'] & cov[f'matched_closer_{cfg}_MC']).sum())
        out['swapped_closer_both'] = int((cov[f'swapped_closer_{cfg}_MW'] & cov[f'swapped_closer_{cfg}_MC']).sum())
        # "matched prediction has the right direction AND is closer to its own condition than the swapped arm"
        out['same_and_matched_closer_both'] = int((cov['same_matched'] & cov[f'matched_closer_{cfg}_MW']
                                                   & cov[f'matched_closer_{cfg}_MC']).sum())
    return out


def other_modality_table(x: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset in REGIONS:
        f = x if subset == 'All' else x[x['region'] == subset]
        for mark in MARKS:
            g = f if mark == 'Both' else f[f['mark'] == mark]
            g = g[g['covered']]
            if not len(g):
                continue
            ov = g[g['other_valid']]
            agree = ov[ov['other_same']]
            disagree = ov[~ov['other_same']]
            flat = g[~g['other_valid']]
            mv = g[g['valid']]
            rows.append(dict(
                region=subset, mark=mark, covered=len(g),
                other_valid=len(ov), other_concordance=float(ov['other_same'].mean()) if len(ov) else np.nan,
                r_other_obs=float(ov['other_delta'].corr(ov['obs_delta'])) if len(ov) > 2 else np.nan,
                other_mean_abs_delta=float(ov['other_delta'].abs().mean()) if len(ov) else np.nan,
                r_matched_obs=float(mv['obs_delta'].corr(mv['pred_delta_matched'])) if len(mv) > 2 else np.nan,
                r_matched_other=float(ov['other_delta'].corr(ov['pred_delta_matched'])) if len(ov) > 2 else np.nan,
                r_swap_other_other=float(ov['other_delta'].corr(ov['pred_delta_swap_other'])) if len(ov) > 2 else np.nan,
                r_swap_other_obs=float(mv['obs_delta'].corr(mv['pred_delta_swap_other'])) if len(mv) > 2 else np.nan,
                matched_conc_all=float(mv['same_matched'].mean()) if len(mv) else np.nan,
                matched_conc_other_agree=float(agree['same_matched'].mean()) if len(agree) else np.nan,
                matched_conc_other_disagree=float(disagree['same_matched'].mean()) if len(disagree) else np.nan,
                matched_conc_other_flat=float(flat[flat['valid']]['same_matched'].mean()) if flat['valid'].any() else np.nan,
                swap_other_conc_other_agree=float(agree['same_swap_other'].mean()) if len(agree) else np.nan,
                swap_other_conc_other_disagree=float(disagree['same_swap_other'].mean()) if len(disagree) else np.nan,
                swap_other_conc_other_flat=float(flat[flat['valid']]['same_swap_other'].mean()) if flat['valid'].any() else np.nan,
                n_other_gt5=int((g['n_other'] > 5).sum()),
            ))
    return pd.DataFrame(rows)


def direction_by_other_table(x: pd.DataFrame) -> pd.DataFrame:
    """Direction concordance stratified by how the other modification moves.

    'other_agree' = other mark changes in the same direction as the target mark,
    'other_opposite' = opposite direction, 'other_flat' = no measurable change,
    'all' = every valid DMR.  Shows whether each arm's direction skill depends on
    the other modification.
    """
    rows = []
    cfgs = [c for c in ['matched', 'swap_atac', 'swap_rna', 'swap_other', 'swap_all',
                        'atac_only', 'atac_rna', 'rna_only', 'other_only']
            if f'pred_delta_{c}' in x.columns]
    for subset in REGIONS:
        f = x if subset == 'All' else x[x['region'] == subset]
        for mark in MARKS:
            g = f if mark == 'Both' else f[f['mark'] == mark]
            g = g[g['covered']]
            if not len(g):
                continue
            ov = g[g['other_valid']]
            states = {
                'all': g[g['valid']],
                'other_agree': ov[ov['other_same']],
                'other_opposite': ov[~ov['other_same']],
                'other_flat': g[~g['other_valid'] & g['valid']],
            }
            for state, s in states.items():
                if not len(s):
                    continue
                for cfg in cfgs:
                    pd_ = s[f'pred_delta_{cfg}']
                    m = s['valid'] & np.isfinite(pd_) & pd_.abs().gt(EPS)
                    if not m.any():
                        continue
                    ss = s[m]
                    ok = np.sign(ss['obs_delta']) == np.sign(ss[f'pred_delta_{cfg}'])
                    up = ss['obs_delta'] > 0
                    dn = ~up
                    rows.append(dict(
                        region=subset, mark=mark, state=state, config=cfg,
                        N=int(m.sum()), concordance=float(ok.mean()),
                        balanced=float((ok[up].mean() + ok[dn].mean()) / 2)
                        if up.any() and dn.any() else np.nan,
                        majority=float(max(up.mean(), dn.mean())),
                    ))
    return pd.DataFrame(rows)


def context_following_table(x: pd.DataFrame) -> pd.DataFrame:
    """Does the prediction move with the supplied context?

    For each arm the prediction for condition c is compared with the observed level of
    the same and the opposite condition.  If the model follows its context, a swapped
    arm should sit closer to the opposite condition's observed level, while the matched
    arm should sit closer to its own condition.
    """
    rows = []
    for subset in REGIONS:
        f = x if subset == 'All' else x[x['region'] == subset]
        for mark in MARKS:
            g = f if mark == 'Both' else f[f['mark'] == mark]
            g = g[g['covered']]
            if not len(g):
                continue
            row = dict(region=subset, mark=mark, covered=len(g))
            for cfg in ['swap_atac', 'swap_rna', 'swap_other', 'swap_all']:
                for c, o in (('MW', 'MC'), ('MC', 'MW')):
                    pc = g[f'{cfg}_{c}']
                    row[f'{cfg}_{c}_closer_to_opposite'] = float(
                        ((g[f'obs_{o}'] - pc).abs() < (g[f'obs_{c}'] - pc).abs()).mean())
            for c, o in (('MW', 'MC'), ('MC', 'MW')):
                pc = g[f'matched_{c}']
                row[f'matched_{c}_closer_to_own'] = float(
                    ((g[f'obs_{c}'] - pc).abs() < (g[f'obs_{o}'] - pc).abs()).mean())
            mv = g[g['valid']]
            row['flip_swap_all'] = float(
                (mv['same_matched'] & (~mv['same_swap_all'])
                 & (np.sign(mv['pred_delta_swap_all']) == -np.sign(mv['obs_delta']))).mean())
            row['flip_swap_atac'] = float(
                (mv['same_matched'] & (~mv['same_swap_atac'])
                 & (np.sign(mv['pred_delta_swap_atac']) == -np.sign(mv['obs_delta']))).mean())
            row['r_swap_all_neg_obs'] = float(
                mv['pred_delta_swap_all'].corr(-mv['obs_delta'])) if len(mv) > 2 else np.nan
            row['r_swap_atac_neg_obs'] = float(
                mv['pred_delta_swap_atac'].corr(-mv['obs_delta'])) if len(mv) > 2 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_stats(x: pd.DataFrame):
    """Per-row (name, numerator, denominator) triples for all reported contrasts."""
    cov = x['covered'].to_numpy()
    valid = x['valid'].to_numpy()
    stats = []

    def add(name, num, den):
        stats.append((name, np.asarray(num, dtype=float), np.asarray(den, dtype=float)))

    for cfg in PRED:
        add(f'conc_{cfg}', x[f'same_{cfg}'].to_numpy(), valid)
    for cfg in CONTRAST:
        add(f'd_conc_matched_minus_{cfg}',
            x['same_matched'].astype(int).to_numpy() - x[f'same_{cfg}'].astype(int).to_numpy(), valid)
    for cfg in CONFIGS:
        md = x[f'mae_delta_{cfg}'].to_numpy()
        m = cov & np.isfinite(md)
        add(f'mae_delta_{cfg}', np.where(m, md, 0.0), m)
        ml = x[f'mae_level_{cfg}'].to_numpy()
        m2 = cov & np.isfinite(ml)
        add(f'level_mae_{cfg}', np.where(m2, ml, 0.0), m2)
    for cfg in CONTRAST:
        a = x['mae_delta_matched'].to_numpy()
        b = x[f'mae_delta_{cfg}'].to_numpy()
        m = cov & np.isfinite(a) & np.isfinite(b)
        add(f'd_mae_delta_matched_minus_{cfg}', np.where(m, a - b, 0.0), m)
        a = x['mae_level_matched'].to_numpy()
        b = x[f'mae_level_{cfg}'].to_numpy()
        m = cov & np.isfinite(a) & np.isfinite(b)
        add(f'd_level_mae_matched_minus_{cfg}', np.where(m, a - b, 0.0), m)
    a = x['mae_level_matched'].to_numpy()
    b = x['mae_level_dna'].to_numpy()
    m = cov & np.isfinite(a) & np.isfinite(b)
    add('d_level_mae_matched_minus_dna', np.where(m, a - b, 0.0), m)
    for cfg in CONTRAST + ['dna']:
        for c in ARMS:
            add(f'matched_closer_{cfg}_{c}', x[f'matched_closer_{cfg}_{c}'].to_numpy(), cov)
            add(f'swapped_closer_{cfg}_{c}', x[f'swapped_closer_{cfg}_{c}'].to_numpy(), cov)
        add(f'matched_closer_both_{cfg}',
            (x[f'matched_closer_{cfg}_MW'] & x[f'matched_closer_{cfg}_MC']).to_numpy(), cov)
        add(f'swapped_closer_both_{cfg}',
            (x[f'swapped_closer_{cfg}_MW'] & x[f'swapped_closer_{cfg}_MC']).to_numpy(), cov)
        add(f'same_and_matched_closer_both_{cfg}',
            (x['same_matched'] & x[f'matched_closer_{cfg}_MW'] & x[f'matched_closer_{cfg}_MC']).to_numpy(), cov)
    ov = x['other_valid'].to_numpy()
    add('other_concordance', x['other_same'].to_numpy(), ov)
    add('conc_matched_other_agree', x['same_matched'].to_numpy(), ov & x['other_same'].to_numpy())
    add('conc_matched_other_disagree', x['same_matched'].to_numpy(), ov & (~x['other_same'].to_numpy()))
    return stats


def block_bootstrap(x: pd.DataFrame, subset: str, mark: str, reps: int = REPS, seed: int = SEED) -> list:
    f = x if mark == 'Both' else x[x['mark'] == mark]
    f = f[f['covered']].reset_index(drop=True)
    blk = (f['chr'].astype(str) + ':' + ((f['start'].astype('int64') + f['end'].astype('int64')) // BLOCK_BP).astype(str)).to_numpy()
    codes, uniq = pd.factorize(blk)
    nb = len(uniq)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nb, size=(reps, nb))
    rows = []
    for name, num, den in bootstrap_stats(f):
        bn = np.bincount(codes, weights=num, minlength=nb)
        bd = np.bincount(codes, weights=den, minlength=nb)
        tot = bd.sum()
        est = float(num.sum() / tot) if tot else np.nan
        if tot == 0:
            rows.append(dict(region=subset, mark=mark, stat=name, estimate=np.nan, lo=np.nan,
                             hi=np.nan, n_blocks=nb, n_den=0.0))
            continue
        sn = bn[idx].sum(axis=1)
        sd = bd[idx].sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            rep = np.where(sd > 0, sn / sd, np.nan)
        ok = np.isfinite(rep)
        if ok.sum() > 10:
            lo, hi = np.quantile(rep[ok], [0.025, 0.975])
        else:
            lo = hi = np.nan
        rows.append(dict(region=subset, mark=mark, stat=name, estimate=est, lo=float(lo),
                         hi=float(hi), n_blocks=nb, n_den=float(tot)))

    # balanced accuracy = mean of up recall and down recall (chance 0.5)
    cfgs = PRED
    up = (f['obs_delta'] > 0).to_numpy()
    dn = ~up
    ok = f['valid'].to_numpy()
    reps_bal, est_bal = {}, {}
    for cfg in cfgs:
        s = f[f'same_{cfg}'].to_numpy()
        bu = np.bincount(codes, weights=np.where(ok & up, s, 0.0), minlength=nb)
        bdu = np.bincount(codes, weights=(ok & up).astype(float), minlength=nb)
        bd = np.bincount(codes, weights=np.where(ok & dn, s, 0.0), minlength=nb)
        bdd = np.bincount(codes, weights=(ok & dn).astype(float), minlength=nb)
        su, sdu = bu[idx].sum(1), bdu[idx].sum(1)
        sd, sdd = bd[idx].sum(1), bdd[idx].sum(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            rep = 0.5 * (np.where(sdu > 0, su / sdu, np.nan) + np.where(sdd > 0, sd / sdd, np.nan))
        reps_bal[cfg] = rep
        est = 0.5 * ((bu.sum() / bdu.sum() if bdu.sum() else np.nan)
                     + (bd.sum() / bdd.sum() if bdd.sum() else np.nan))
        est_bal[cfg] = est
        okr = np.isfinite(rep)
        lo, hi = (np.quantile(rep[okr], [0.025, 0.975]) if okr.sum() > 10 else (np.nan, np.nan))
        rows.append(dict(region=subset, mark=mark, stat=f'balanced_{cfg}', estimate=float(est),
                         lo=float(lo), hi=float(hi), n_blocks=nb, n_den=float(bdu.sum() + bdd.sum())))
    for cfg in cfgs[1:]:
        rep = reps_bal['matched'] - reps_bal[cfg]
        okr = np.isfinite(rep)
        lo, hi = (np.quantile(rep[okr], [0.025, 0.975]) if okr.sum() > 10 else (np.nan, np.nan))
        rows.append(dict(region=subset, mark=mark, stat=f'd_balanced_matched_minus_{cfg}',
                         estimate=float(est_bal.get('matched', np.nan) - est_bal.get(cfg, np.nan)),
                         lo=float(lo), hi=float(hi), n_blocks=nb, n_den=float((ok & up).sum() + (ok & dn).sum())))
    return rows


# ---------------------------------------------------------------------------------- qa
def checks(x: pd.DataFrame, d: Path) -> str:
    lines = []
    old_dir = d.parent / 'dmr_atac_swap_2026-12-15'
    old = pd.read_csv(old_dir / 'per_dmr.tsv', sep='\t', dtype={'chr': str})
    old = old.drop_duplicates(['region', 'dmr'])
    m = x.merge(old[['region', 'dmr', 'obs_MW', 'obs_MC', 'pred_MW', 'pred_MC', 'pred_DNA',
                     'obs_delta', 'pred_delta', 'mae_matched', 'mae_swapped', 'mae_delta',
                     'win_MW', 'win_MC']],
                on=['region', 'dmr'], how='left', suffixes=('', '_old'), validate='one_to_one')
    nm = int(m['pred_MW'].notna().sum())
    assert nm >= len(x) - 10, f'missing old rows: {len(x) - nm}'
    lines.append(f'old per_dmr rows: {len(old)}; matched to new: {nm} / {len(x)} (old NaN rows: {len(x) - nm})')
    cols = [('obs_MW', 'obs_MW_old'), ('obs_MC', 'obs_MC_old'),
            ('atac_only_MW', 'pred_MW'), ('atac_only_MC', 'pred_MC'), ('dna', 'pred_DNA')]
    for a, b in cols:
        diff = (m[a].to_numpy() - m[b].to_numpy())
        lines.append(f'{a} vs old {b}: max |diff| = {np.nanmax(np.abs(diff)):.3e}, '
                     f'rows >1e-6: {int((np.abs(diff) > 1e-6).sum())}')
    a = (m['atac_only_MC'] - m['atac_only_MW']).to_numpy()
    b = m['pred_delta'].to_numpy()
    lines.append(f'atac_only pred_delta vs old pred_delta: max |diff| = {np.nanmax(np.abs(a - b)):.3e}')
    d_old = m['mae_delta'].to_numpy()
    d_new = m['mae_delta_atac_only'].to_numpy()
    lines.append(f'mae_delta_atac_only vs old mae_delta: max |diff| = {np.nanmax(np.abs(d_new - d_old)):.3e}')
    # old win_MW = (|obs_MW-pred_MC| - |obs_MW-pred_MW|) > EPS ; analogous from new atac_only arms
    win_mw = (np.abs(m['obs_MW'] - m['atac_only_MC']) - np.abs(m['obs_MW'] - m['atac_only_MW'])) > EPS
    win_mc = (np.abs(m['obs_MC'] - m['atac_only_MW']) - np.abs(m['obs_MC'] - m['atac_only_MC'])) > EPS
    okm = m['pred_MW'].notna()
    lines.append(f'old win_MW reproduced from atac_only arms: {int((win_mw == m["win_MW"].astype(bool))[okm].sum())} / {int(okm.sum())}')
    lines.append(f'old win_MC reproduced from atac_only arms: {int((win_mc == m["win_MC"].astype(bool))[okm].sum())} / {int(okm.sum())}')
    # old mae_matched = mean(|obs_MW-pred_MW|, |obs_MC-pred_MC|) = level MAE of atac_only
    for region in ['AMY', 'HIP', 'PFC']:
        r = m[m['region'] == region]
        dd = (r['mae_level_atac_only'] - r['mae_matched']).abs().dropna()
        lines.append(f'{region}: atac_only level_mae - old mae_matched = {dd.max():.3e}')
    # internal consistency: swap_all arm for condition c == matched context of opposite condition
    for c, o in (('MW', 'MC'), ('MC', 'MW')):
        a = m[f'swap_all_{c}'].to_numpy()
        b = m[f'matched_{o}'].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        lines.append(f'swap_all_{c} vs matched_{o}: max |diff| = {np.abs(a[ok] - b[ok]).max():.3e}')
    return '\n'.join(lines) + '\n'


# --------------------------------------------------------------------------------- main
def main():
    global CONFIGS, PRED, CONTRAST
    p = argparse.ArgumentParser()
    p.add_argument('--dir', type=Path, required=True)
    p.add_argument('--partial', action='store_true')
    p.add_argument('--skip-boot', action='store_true')
    args = p.parse_args()
    d = args.dir
    x = load(d, partial=args.partial)
    if not any(c in x.columns for c in (f'{EXTRA[0]}_{a}' for a in ARMS)):
        # no extra shards present (e.g. partial preview): fall back to the base arms only
        CONFIGS = BASE_CONFIGS
        PRED = [c for c in CONFIGS if c != 'dna']
        CONTRAST = [c for c in PRED if c != 'matched']
    x = derive(x)
    (d / 'qa').mkdir(exist_ok=True)

    per_cols = (['region', 'chr', 'start', 'end', 'dmr', 'mod', 'mark', 'motif', 'ifdifferent',
                 'effect_size', 'comparision', 'nref', 'n', 'n_other', 'obs_MW', 'obs_MC',
                 'obs_other_MW', 'obs_other_MC']
                + [f'{cfg}_{c}' if cfg != 'dna' else 'dna' for cfg in CONFIGS if cfg != 'matched'
                   for c in (ARMS if cfg != 'dna' else [''])]
                + ['matched_MW', 'matched_MC', 'obs_delta', 'other_delta', 'direction_valid',
                   'other_valid', 'other_same']
                + [f'same_{cfg}' for cfg in CONFIGS]
                + [f'mae_delta_{cfg}' for cfg in CONFIGS]
                + [f'mae_level_{cfg}' for cfg in CONFIGS]
                + [f'gain_{cfg}_{c}' for cfg in CONFIGS if cfg != 'matched' for c in ARMS])
    per_cols = [c for c in per_cols if c in x.columns]
    x[per_cols].to_csv(d / 'per_dmr.tsv', sep='\t', index=False, float_format='%.6g')

    rows, compact = [], []
    for subset in REGIONS:
        f = x if subset == 'All' else x[x['region'] == subset]
        for mark in MARKS:
            for cfg in CONFIGS:
                rows.append(summarize(f, subset, mark, cfg))
    summary = pd.DataFrame(rows)
    summary.to_csv(d / 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    key = ['region', 'mark', 'config', 'calls', 'covered', 'N', 'correct', 'concordance',
           'conditional_concordance', 'pred_ties', 'r', 'mean_abs_obs', 'mean_abs_pred',
           'mae_delta', 'level_mae', 'matched_closer_MW', 'swapped_closer_MW', 'tie_MW',
           'matched_closer_MC', 'swapped_closer_MC', 'tie_MC', 'matched_closer_both',
           'swapped_closer_both', 'same_and_matched_closer_both', 'closer_frac_MW',
           'closer_frac_MC', 'blocks']
    summary[[c for c in key if c in summary.columns]].to_csv(
        d / 'summary_compact.tsv', sep='\t', index=False, float_format='%.6g')

    other = other_modality_table(x)
    other.to_csv(d / 'other_modality.tsv', sep='\t', index=False, float_format='%.6g')
    following = context_following_table(x)
    following.to_csv(d / 'context_following.tsv', sep='\t', index=False, float_format='%.6g')
    by_other = direction_by_other_table(x)
    by_other.to_csv(d / 'direction_by_other.tsv', sep='\t', index=False, float_format='%.6g')

    if not args.skip_boot:
        brows = []
        for subset in REGIONS:
            f = x if subset == 'All' else x[x['region'] == subset]
            for mark in MARKS:
                brows += block_bootstrap(f, subset, mark)
        pd.DataFrame(brows).to_csv(d / 'boot.tsv', sep='\t', index=False, float_format='%.6g')

    text = checks(x, d) if not args.partial else 'partial run: old-run identity checks skipped\n'
    (d / 'qa' / 'checks.txt').write_text(text)

    print('rows', len(x), 'marks', x['mark'].value_counts().to_dict())
    print('per_dmr', len(per_cols), 'cols; summary', len(summary), 'rows; other', len(other),
          'following', len(following), 'by_other', len(by_other))
    print('written to', d)


if __name__ == '__main__':
    main()
