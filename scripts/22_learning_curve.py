"""How many training series are needed?  Series-held-out error of one learner (extremely randomised trees) with 6-26
training series, without calibration and with one calibration run.  Writes results/learning_curve.csv"""
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from common import GAS, RAW9, RES, load_syngas
d = load_syngas(admissible=True); X, Y, G, C = d[RAW9].to_numpy(float), d[GAS].to_numpy(float), d.feed_id.to_numpy(), d.cond_id.to_numpy(); sd2 = Y.var(0, ddof=1)
nc = d.groupby("feed_id").cond_id.nunique(); EV = nc[nc >= 4].index.to_numpy(); U = np.unique(G); rng = np.random.default_rng(11); rec = []
v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'").groupby("target")[["s2_within", "s2_between"]].mean().loc[GAS]; w = 1 / (1 + (v.s2_within / v.s2_between).to_numpy())
for g in EV:
    te = np.where(G == g)[0]; oth = U[U != g]; cs = np.unique(C[te])
    for rep in range(6):
        order = rng.permutation(oth)
        for m in (6, 11, 16, 21, 26, 31):
            tr = np.where(np.isin(G, order[:m]))[0]; P = np.maximum(ExtraTreesRegressor(120, max_features=.8, random_state=rep, n_jobs=2).fit(X[tr], Y[tr]).predict(X[te]), 0); e0 = ((P - Y[te]) ** 2).mean(0) / sd2; e1 = []
            for c in cs:
                a, b = C[te] == c, C[te] != c; e1.append(((np.maximum(P[b] + w * (Y[te][a] - P[a]).mean(0), 0) - Y[te][b]) ** 2).mean(0) / sd2)
            rec.append(dict(series=g, rep=rep, m=m, zero=e0.mean(), one=np.mean(e1)))
r = pd.DataFrame(rec); a = r.groupby(["series", "m"])[["zero", "one"]].mean().reset_index(); a.to_csv(RES / "learning_curve_series.csv", index=False); S = a.series.unique(); bs = []; pz, po = a.pivot(index="series", columns="m", values="zero"), a.pivot(index="series", columns="m", values="one")
B = [rng.choice(S, len(S)) for _ in range(2000)]; o = []
for nm, p in (("no calibration", pz), ("one calibration run", po)):
    z = np.sqrt(np.array([p.loc[b].mean().to_numpy() for b in B])); o.append(pd.DataFrame(dict(rule=nm, m=p.columns, nrmse=np.sqrt(p.mean()).to_numpy(), lo=np.percentile(z, 2.5, axis=0), hi=np.percentile(z, 97.5, axis=0))))
o = pd.concat(o); o.to_csv(RES / "learning_curve.csv", index=False); print(o.round(3).to_string())
