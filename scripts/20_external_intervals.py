"""Coverage of the 90 % intervals of the main table when they are carried to the independent compilation.
Writes results/ext_interval.csv"""
import numpy as np, pandas as pd
from common import GAS, RES
from ext_data import load_ascher
SHARED = ("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011")
e = load_ascher(); e = e[~e.study.str.startswith(SHARED)].reset_index(drop=True); Y, G, C, S = e[GAS].to_numpy(float), e.feed_id.to_numpy(), e.cond_id.to_numpy(), e.study_id.to_numpy()
P = pd.read_csv(RES / "ext_frozen_pred.csv")[[f"Stack|{t}" for t in GAS]].to_numpy()
v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'").groupby("target")[["s2_within", "s2_between"]].mean().loc[GAS]; lam = (v.s2_within / v.s2_between).to_numpy()
Q = pd.read_csv(RES / "syngas_interval.csv").groupby(["k", "target"]).q.mean().unstack()[GAS]
sz = e.groupby("feed_id").cond_id.nunique(); EV = sz[sz >= 4].index; rng = np.random.default_rng(20); o = []
for q in range(50):
    for g in EV:
        r = np.where(G == g)[0]; cp = rng.permutation(np.unique(C[r])); cal = np.array([rng.choice(r[C[r] == c]) for c in cp[:3]]); t = r[~np.isin(C[r], cp[:3])]
        for k in range(4):
            z = cal[:k]; p = np.maximum(P[t] + (k / (k + lam) * (Y[z] - P[z]).mean(0) if k else 0), 0); lp = np.log1p(p); h = Q.loc[k].to_numpy(); lo, hi = np.maximum(np.expm1(lp - h), 0), np.expm1(lp + h); c = (Y[t] >= lo) & (Y[t] <= hi)
            for j, a in enumerate(GAS): o.append((q, k, g, S[r[0]], a, len(t), c[:, j].mean(), np.median(hi[:, j] - lo[:, j]) / Y[:, j].mean()))
o = pd.DataFrame(o, columns="rep k series study target n coverage width".split()); o["hit"] = o.coverage * o.n
a = o.groupby(["k", "target"]).agg(hit=("hit", "sum"), n=("n", "sum"), series_mean=("coverage", "mean"), width=("width", "mean")).reset_index(); a["run_coverage"] = a.hit / a.n; a["study_mean"] = o.groupby(["k", "target", "study"]).coverage.mean().groupby(["k", "target"]).mean().to_numpy()
a.to_csv(RES / "ext_interval.csv", index=False); print(a.pivot(index="k", columns="target", values=["run_coverage", "series_mean", "study_mean", "width"]).round(3).to_string()); print(Q.round(3))
