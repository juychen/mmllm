import numpy as np, pandas as pd
from scipy import stats
BED="/data1st1/junyi/output/mmllm/dmr_16kb_bins/{b}.16kb_bins.bed"
rows=[]
for grp in ["AMY_MC","AMY_MW","HIP_MC","HIP_MW","PFC_MC","PFC_MW"]:
    brain=grp.split("_")[0]
    bins=pd.read_csv(BED.format(b=brain),sep="\t",header=None,usecols=[0,1],names=["chr","s"])
    byc={}
    for r in bins.itertuples(): byc.setdefault(r.chr,[]).append(r.s)
    for c in byc: byc[c]=sorted(byc[c])
    def win(chrom,center):
        arr=byc.get(chrom,[]); i=np.searchsorted(arr,center)-1
        return f"{chrom}:{arr[i]}" if i>=0 and center-arr[i]<16384 else None
    for head in ["5hmc","5mc"]:
        d=pd.read_csv(f"output/dmr_shapley_grp/{grp}/dmr_shapley_{head}.csv")
        c=pd.read_csv(f"output/dmr_shapley_grp/{grp}/dmr_shapley_control_{head}.csv")
        d["win"]=[win(r.chr,int(r.center)) for r in d.itertuples()]
        c["win"]=[win(r.chr,int(r.center)) for r in c.itertuples()]
        keys=[x for x in d.columns if x.startswith("inter_")]
        dw=d.groupby("win")[keys].apply(lambda g:g.abs().mean())
        cw=c.set_index("win")[keys].abs(); cw=cw[~cw.index.duplicated()]
        j=dw.join(cw,lsuffix="_d",rsuffix="_c",how="inner")
        for k in keys:
            a=j[k+"_d"].values; b=j[k+"_c"].values
            if len(a)<10: continue
            try: p=stats.wilcoxon(a,b).pvalue
            except Exception: p=np.nan
            rows.append(dict(grp=grp,head=head,pair=k[6:],n=len(a),mean_dmr=a.mean(),mean_ctrl=b.mean(),
                             ratio=a.mean()/max(b.mean(),1e-9),frac_gt=(a>b).mean(),p=p))
r=pd.DataFrame(rows); r.to_csv("deliverables/within_window_inter_2026-12-01.csv",index=False)
print(r[r.grp=="AMY_MC"][["head","pair","n","mean_dmr","mean_ctrl","ratio","frac_gt","p"]].round(4).to_string(index=False))
print("\npairs sig in >=5 of 6 groups:")
g=r.groupby(["head","pair"]).agg(nsig=("p",lambda s:(s<0.05).sum()),med_ratio=("ratio","median"),med_frac=("frac_gt","median"))
print(g[g.nsig>=5].round(3).to_string())
