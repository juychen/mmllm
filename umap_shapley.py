import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import umap
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

GRP = sys.argv[1] if len(sys.argv) > 1 else "AMY_MC"
HEAD = sys.argv[2] if len(sys.argv) > 2 else "5hmc"
D = "output/dmr_shapley_grp/%s" % GRP
dmr = pd.read_csv("%s/dmr_shapley_%s.csv" % (D, HEAD))
ctl = pd.read_csv("%s/dmr_shapley_control_%s.csv" % (D, HEAD))
dmr = dmr[dmr.n_cpg >= 2].copy()
dmr["label"] = 1
ctl = ctl.copy(); ctl["label"] = 0
if len(ctl) > 6000:
    ctl = ctl.sample(6000, random_state=0)
F = sorted([c for c in dmr.columns if (c.startswith("phi_") or c.startswith("inter_")) and not c.startswith("sd_")])
X = pd.concat([dmr, ctl], ignore_index=True)
X["n_cpg_c"] = X.n_cpg.clip(2, 20)
Z = StandardScaler().fit_transform(X[F].fillna(0).values)
print("features:", F, "n=", len(X), "dmr=", int(X.label.sum()))
E = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0, n_jobs=8).fit_transform(Z)
X["u0"], X["u1"] = E[:, 0], E[:, 1]
sil = silhouette_score(Z, X.label)
pr = cross_val_predict(LogisticRegression(max_iter=1000), Z, X.label, cv=5, method="predict_proba")[:, 1]
auc_cv = roc_auc_score(X.label, pr)
print("silhouette(dmr vs ctrl)=%.3f  AUC(cv)=%.3f" % (sil, auc_cv))
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for lab, col, name in [(0, "#b9b3a8", "matched control"), (1, "#2b5d6b", "DMR")]:
    m = X.label == lab
    ax[0].scatter(X.u0[m], X.u1[m], s=4, c=col, alpha=.45, lw=0, label=name)
ax[0].legend(markerscale=4, frameon=False)
ax[0].set_title("DMR vs matched control  (sil=%.3f, AUC=%.3f)" % (sil, auc_cv))
sc = ax[1].hexbin(X[X.label == 1].u0, X[X.label == 1].u1, gridsize=55, cmap="magma", mincnt=1)
ax[1].set_title("DMR density"); fig.colorbar(sc, ax=ax[1], shrink=.8)
d = X[X.label == 1]
sp = ax[2].scatter(d.u0, d.u1, c=d.n_cpg_c, s=4, cmap="viridis")
ax[2].set_title("DMR coloured by n_cpg"); fig.colorbar(sp, ax=ax[2], shrink=.8, label="CpGs per DMR (clip 20)")
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.tight_layout()
out = "deliverables/umap_shapley_%s_%s.png" % (GRP, HEAD)
fig.savefig(out, dpi=170); print("saved", out)
X[["label","n_cpg","u0","u1"] + F].to_csv("deliverables/umap_shapley_%s_%s.tsv" % (GRP, HEAD), sep="\t", index=False)
from scipy import stats
rows = []
for c in F:
    a = X[X.label == 1][c].abs(); b = X[X.label == 0][c].abs()
    u = stats.mannwhitneyu(a, b, alternative="greater")
    rows.append((c, a.mean(), b.mean(), a.mean()/max(b.mean(),1e-9), u.pvalue))
print(pd.DataFrame(rows, columns=["feat","mean_dmr","mean_ctrl","ratio","p"]).round(4).to_string(index=False))