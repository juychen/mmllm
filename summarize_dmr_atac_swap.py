"""Summarize within-brain group ATAC swaps. Values and MAE are percentage points."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

EPS=1e-6 + 1e-12  # guard against cancellation at the threshold
KEY=['region','chr','start','end']
ARMS=['MW','MC']
TEST=['9','X','Y']  # chr8 appears in validation

def load(root,pilot):
    files=['AMY_test'] if pilot else ['AMY_0','AMY_1','HIP','PFC']
    def read(name):
        return pd.read_csv(root/(name+'.tsv'),sep='\t',dtype={'chr':str})
    d=pd.concat([read('pool6_'+f) for f in files],ignore_index=True)
    assert not d.duplicated(KEY+['mod','mark']).any()
    assert set(d.mark)=={'5mC','5hmC'}
    assert d.groupby(['region','dmr']).size().eq(2).all()
    if not pilot:
        source=read('input_calls')
        assert len(source)*2==len(d)
        assert d.merge(source,on=[c for c in source if c!='effect_size'],how='inner',validate='many_to_one').shape[0]==len(d)
    assert (d.n<=d.nref).all()
    levels=d[['obs_MW','obs_MC','pred_MW','pred_MC','pred_DNA']]
    assert np.isfinite(levels[d.n>0]).all().all() and levels[d.n==0].isna().all().all()
    assert (d.comparision=='MC-'+d.region+'_vs_MW-'+d.region).all()
    d['held_out']=d.chr.isin(TEST)
    d['obs_delta']=d.obs_MC-d.obs_MW
    d['pred_delta']=d.pred_MC-d.pred_MW
    d['direction_valid']=d.obs_delta.abs()>EPS
    d['same']=d.direction_valid & (d.pred_delta.abs()>EPS) & (np.sign(d.obs_delta)==np.sign(d.pred_delta))
    d['call_same']= (d.pred_delta.abs()>EPS) & (np.sign(d.effect_size)==np.sign(d.pred_delta))
    for target,other in [('MC','MW'),('MW','MC')]:
        d['gain_'+target]=(d['obs_'+target]-d['pred_'+other]).abs()-(d['obs_'+target]-d['pred_'+target]).abs()
        d['win_'+target]=d['gain_'+target]>EPS
    d['both_win']=d.win_MW & d.win_MC
    d['both_lose']=(d.gain_MW< -EPS) & (d.gain_MC< -EPS)
    d['status']=np.select([d.n.eq(0),~d.direction_valid,d.pred_delta.abs()<=EPS,d.same],
                          ['no_shared_CpG','truth_tie','prediction_tie','concordant'],default='opposite')
    d['mae_matched']=sum((d['obs_'+a]-d['pred_'+a]).abs() for a in ARMS)/2
    d['mae_swapped']=sum((d['obs_'+a]-d['pred_'+b]).abs() for a,b in zip(ARMS,ARMS[::-1]))/2
    d['mae_DNA']=sum((d['obs_'+a]-d.pred_DNA).abs() for a in ARMS)/2
    d['gain_level']=d.mae_swapped-d.mae_matched
    d['gain_vs_DNA']=d.mae_DNA-d.mae_matched
    d['mae_delta']=(d.obs_delta-d.pred_delta).abs()
    d['gain_delta']=d.obs_delta.abs()-d.mae_delta
    assert d.loc[d.both_win,'same'].all()
    return d

def stats(frame,ci):
    x=frame[frame.n>0]
    y=x[x.direction_valid]
    up=y.obs_delta>0
    dn=~up
    s=y.same
    out=dict(calls=len(frame),covered=len(x),observed_ties=len(x)-len(y),N=len(y),correct=s.sum(),
             concordance=s.mean(),conditional_concordance=s[y.pred_delta.abs()>EPS].mean(),pred_ties=(y.pred_delta.abs()<=EPS).sum(),
             up=up.sum(),up_ok=(s & up).sum(),down=dn.sum(),down_ok=(s & dn).sum(),
             balanced=(s[up].mean()+s[dn].mean())/2,majority=max(up.mean(),dn.mean()),
             pred_up=(y.pred_delta>EPS).mean(),r=y.obs_delta.corr(y.pred_delta),
             both_win=x.both_win.sum(),both_lose=x.both_lose.sum(),same_both=(s & y.both_win).sum(),
             mean_abs_obs=x.obs_delta.abs().mean(),mean_abs_pred=x.pred_delta.abs().mean(),
             paired_win=(x.gain_level>EPS).sum(),paired_loss=(x.gain_level< -EPS).sum(),
             paired_tie=(x.gain_level.abs()<=EPS).sum())
    for a in ARMS:
        out['win_'+a]=x['win_'+a].sum()
        out['same_win_'+a]=(s & y['win_'+a]).sum()
        out['closer_than_DNA_'+a]=((x['obs_'+a]-x['pred_'+a]).abs()+EPS<(x['obs_'+a]-x.pred_DNA).abs()).sum()
        out['tie_'+a]=(x['gain_'+a].abs()<=EPS).sum()
    for k in ['mae_matched','mae_swapped','mae_DNA','gain_vs_DNA','gain_level','mae_delta','gain_delta']:
        out[k]=x[k].mean()
    if (x['mod']==x.mark).all():
        out.update(call_N=(x.effect_size.abs()>EPS).sum(),call_correct=x.call_same.sum(),
                   obs_call_same=(np.sign(y.effect_size)==np.sign(y.obs_delta)).sum())
    if ci and len(y):
        # Resample genomic blocks jointly across brains, retaining paired values.
        m=pd.DataFrame(dict(n=1,ok=x.same,valid=x.direction_valid,
             up=x.obs_delta>EPS,upok=(x.obs_delta>EPS)&x.same,
             delta=x.gain_delta,level=x.gain_level,dna=x.gain_vs_DNA,strict=x.both_win.astype(int)-x.both_lose.astype(int))).groupby([x.chr,(x.start+x.end)//2000000]).sum()
        out['blocks']=len(m)
        rng=np.random.default_rng(6015)
        b=m.to_numpy(dtype=float)
        n,ok,v,u,uo,delta,level,dna,strict=np.vstack([b[rng.integers(len(b),size=(50,len(b)))].sum(1)
                                            for _ in range(40)]).T
        with np.errstate(invalid='ignore',divide='ignore'):
            for name,values in [('concordance',ok/v),('balanced',(uo/u+(ok-uo)/(v-u))/2),
                                ('gain_vs_DNA',dna/n),('strict_net',strict/n),('gain_level',level/n),('gain_delta',delta/n)]:
                out[name+'_lo'],out[name+'_hi']=np.nanquantile(values,[.025,.975])
    return out

def groups(df):
    yield from df.groupby('region')
    yield 'All',df

def report(root,pilot=False):
    d=load(root,pilot)
    out=root/'qa' if pilot else root
    out.mkdir(exist_ok=True,parents=True)
    def save(df,name):
        df.to_csv(out/(name+'.tsv'),sep='\t',index=False,float_format='%.10g')
    own=d[d['mod']==d.mark]
    # Each brain interval can be a DMR for both modifications. Count it once in the union.
    dup=d[d.duplicated(KEY+['mark'],keep=False)]
    for k in ['window_start','n','obs_MW','obs_MC','pred_MW','pred_MC','pred_DNA']:
        assert dup.groupby(KEY+['mark'])[k].nunique().le(1).all()
    union=d.drop_duplicates(KEY+['mark'])
    save(own,'per_dmr')
    save(d,'both_predictions')
    save(own[own.same & own.both_win],'both_closer_and_correct')
    rows=[]
    for subset,df in [('own',own),('held_out',own[own.held_out]),('chr9_only',own[own.chr.eq('9')]),('at_least_3',own[own.n>=3]),
                      ('effect_ge5',own[own.obs_delta.abs()>=5]),('union',union)]:
        for region,sub in groups(df):
            for mark,z in sub.groupby('mark'):
                rows.append(dict(subset=subset,region=region,mark=mark,
                    **stats(z,subset in ('own','held_out') and not pilot)))
    summary=pd.DataFrame(rows)
    save(summary,'summary')
    display=['subset','region','mark','calls','covered','N','correct','concordance','balanced','win_MC','win_MW','same_win_MC','both_win','both_lose','mae_matched','mae_swapped','mae_DNA','mae_delta','mean_abs_obs','r']
    print(summary[display].round(5).to_string(index=False))
    pivot=union.set_index(KEY+['mark'])[['n','obs_delta','pred_delta','direction_valid','same','both_win']].unstack()
    pivot.columns=['_'.join(k) for k in pivot.columns]
    joint=pivot.reset_index()
    joint['valid_both']=joint.direction_valid_5mC & joint.direction_valid_5hmC
    joint['correct_both']=joint.same_5mC & joint.same_5hmC
    joint['both_closer_both']=joint.both_win_5mC & joint.both_win_5hmC
    joint['called_both']=joint.set_index(KEY).index.isin(dup.set_index(KEY).index)
    save(joint,'union_directions')
    counts=[]
    for sel,df in [('union',joint),('called_both',joint[joint.called_both])]:
        for region,z in groups(df):
            counts.append(dict(subset=sel,region=region,intervals=len(z),valid_both=z.valid_both.sum(),
                               correct_both=z.correct_both.sum(),both_closer_both=z.both_closer_both.sum()))
    save(pd.DataFrame(counts),'joint_summary')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    report(args.out,args.pilot)
