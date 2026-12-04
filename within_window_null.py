import sys, numpy as np, pandas as pd
from scipy import stats
BED = "/data1st1/junyi/output/mmllm/dmr_16kb_bins/{b}.16kb_bins.bed"
out=[]
for grp in ["AMY_MC","AMY_MW","HIP_MC","HIP_MW","PFC_MC","PFC_MW"]:
    brain=grp.split("_")[0]
    bins=pd.read_csv(BED.format(b=brain),sep="\t",header=None,usecols=[0,1,2,3],names=["chr","s","e","bin"])
    bins["win"]=bins.chr+":"+bins.s.astype(str)
    d_bins={}
    for r in bins.itertuples(): d_bins.setdefault(r.chr,[]).append((r.s,r.e,r.win))
    for c in d_bins: d_bins[c].sort()
    def to_win(chrom, center):
        for s,e,w in d_bins.get(chrom,[]):
            if s<=center<e: return w
        return None
    for head in ["5hmc","5mc"]:
        d=pd.read_csv(f"output/dmr_shapley_grp/{grp}/dmr_shapley_{head}.csv")
        c=pd.read_csv(f"output/dmr_shapley_grp/{grp}/dmr_shapley_control_{head}.csv")
        d["win"]=[to_win(r.chr,int(r.center)) for r in d.itertuples()]
        c["win"]=[to_win(r.chr,int(r.center)) for r in c.itertuples()]
        players=[x[4:] for x in d.columns if x.startswith("phi_")]
        dw=d.groupby("win")[[f"phi_{p}" for p in players]].apply(lambda g: g.abs().mean())
        cw=c.set_index("win")[[f"phi_{p}" for p in players]].abs()
        cw=cw[~cw.index.duplicated()]
        j=dw.join(cw,lsuffix="_dmr",rsuffix="_ctrl",how="inner")
        for p in players:
            a=j[f"phi_{p}_dmr"].values; b=j[f"phi_{p}_ctrl"].values
            if len(a)<10: continue
            diff=a-b
            try: wp=stats.wilcoxon(a,b).pvalue
            except Exception: wp=np.nan
            sp=stats.binomtest((diff>0).sum(), len(diff), 0.5).pvalue
            out.append(dict(grp=grp,head=head,player=p,n_pairs=len(a),
                            mean_dmr=a.mean(),mean_ctrl=b.mean(),
                            ratio=a.mean()/max(b.mean(),1e-9),
                            frac_dmr_gt=(diff>0).mean(),p_wilcoxon=wp,p_sign=sp))
res=pd.DataFrame(out)
res.to_csv("deliverables/within_window_null_2026-12-01.csv",index=False)
pv=res.pivot_table(index=["head","player"],columns="grp",values="ratio")
print(pv.round(2).to_string())
print()
s=res[res.grp.str.startswith("AMY_MC")]
print(s[["head","player","n_pairs","mean_dmr","mean_ctrl","ratio","frac_dmr_gt","p_wilcoxon","p_sign"]].round(4).to_string(index=False))
print()
print("significant (wilcoxon<0.05) count:", (res.p_wilcoxon<0.05).sum(), "/", len(res))
