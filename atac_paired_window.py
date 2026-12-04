import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BED="/data1st1/junyi/output/mmllm/dmr_16kb_bins/{b}.16kb_bins.bed"
GROUPS=["AMY_MC","AMY_MW","HIP_MC","HIP_MW","PFC_MC","PFC_MW"]
rows=[]; store={}
for grp in GROUPS:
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
        dw=d.groupby("win").phi_atac.apply(lambda s: s.abs().mean())
        cw=c.set_index("win").phi_atac.abs()
        cw=cw[~cw.index.duplicated()]
        j=pd.concat([dw.rename("dmr"),cw.rename("ctrl")],axis=1,join="inner").dropna()
        a=j.dmr.values; b=j.ctrl.values; diff=a-b
        wp = stats.wilcoxon(a,b).pvalue if len(a)>=10 else np.nan
        rows.append(dict(group=grp, head=head, n_pairs=len(a),
            mean_dmr=a.mean(), mean_ctrl=b.mean(), ratio=a.mean()/b.mean(),
            median_dmr=np.median(a), median_ctrl=np.median(b),
            median_diff=np.median(diff), frac_gt=(diff>0).mean(),
            cliff=2*stats.mannwhitneyu(a,b).statistic/(len(a)*len(b))-1,
            p_wilcoxon=wp,
            p_sign=stats.binomtest(int((diff>0).sum()), len(diff), 0.5).pvalue))
        store[(grp,head)]=diff
res=pd.DataFrame(rows)
res.to_csv("deliverables/atac_paired_window_2026-12-02.csv",index=False)
pd.set_option("display.width",200)
print(res[["group","head","n_pairs","mean_dmr","mean_ctrl","ratio","median_dmr","median_ctrl","median_diff","frac_gt","cliff"]].round(3).to_string(index=False))
print("\nmax p_wilcoxon:", res.p_wilcoxon.max())

fig,ax=plt.subplots(1,6,figsize=(18,3.4),sharey=True,sharex=True)
order=["AMY_MC","AMY_MW","HIP_MC","HIP_MW","PFC_MC","PFC_MW"]
for i,g in enumerate(order):
    for head,col in [("5hmc","#2b5d6b"),("5mc","#b5642f")]:
        d=store[(g,head)]
        ax[i].hist(d,bins=np.linspace(-3,4,70),density=True,histtype="step",lw=1.7,color=col,label=head)
    ax[i].axvline(0,color="k",lw=.8,ls="--")
    ax[i].set_title(g,fontsize=10); ax[i].tick_params(labelsize=8)
    ax[i].set_xlabel("DMR - same-window control\n(|phi_ATAC|, pp)",fontsize=8)
ax[0].set_ylabel("density",fontsize=9); ax[0].legend(frameon=False,fontsize=8)
fig.suptitle("Paired same-window ATAC influence: positive = DMR stronger than its own control segment",fontsize=10)
fig.tight_layout(); fig.savefig("deliverables/atac_paired_window_2026-12-02.png",dpi=180)
print("saved")