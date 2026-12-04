import numpy as np, pandas as pd
from scipy import stats
pd.set_option("display.width", 250)
rows = []
for B in ["AMY","HIP","PFC"]:
    for H in ["5hmc","5mc"]:
        mc = pd.read_csv(f"output/dmr_shapley_grp/{B}_MC/dmr_shapley_{H}.csv").drop_duplicates(["chr","center"])
        mw = pd.read_csv(f"output/dmr_shapley_grp/{B}_MW/dmr_shapley_{H}.csv").drop_duplicates(["chr","center"])
        m = mc.merge(mw, on=["chr","center"], suffixes=("_mc","_mw"))
        m = m[(m.n_cpg_mc>=3)&(m.n_cpg_mw>=3)]
        feats=[c for c in mc.columns if (c.startswith("phi_") or c.startswith("inter_")) and not c.startswith("sd_")]
        for f in feats:
            a=m[f+"_mc"].values; b=m[f+"_mw"].values; d=a-b
            p=stats.wilcoxon(a,b).pvalue if len(d)>10 else np.nan
            rows.append(dict(brain=B,head=H,feat=f,n=len(d),
                mc_abs=np.abs(a).mean(),mw_abs=np.abs(b).mean(),
                ratio=np.abs(a).mean()/max(np.abs(b).mean(),1e-9),
                sign_mc=a.mean(),sign_mw=b.mean(),dmean=d.mean(),
                frac_mc_gt=(d>0).mean(),p=p))
R=pd.DataFrame(rows)
for _,g in R.groupby(["brain","head"]):
    pv=g.p.values; o=np.argsort(pv)
    q=np.empty_like(pv); q[o]=np.minimum.accumulate((pv[o]*len(pv)/(np.arange(len(pv))+1))[::-1])[::-1]
    R.loc[g.index,"q"]=np.clip(q,0,1)
R.to_csv("deliverables/dmr_mc_vs_mw_attribution.csv",index=False)
for B in ["AMY","HIP","PFC"]:
    for H in ["5hmc","5mc"]:
        s=R[(R.brain==B)&(R.head==H)]
        print(f"\n=== {B}/{H} n={s.n.iloc[0]}")
        print(s[["feat","mc_abs","mw_abs","ratio","sign_mc","sign_mw","dmean","frac_mc_gt","p"]].round(3).to_string(index=False))