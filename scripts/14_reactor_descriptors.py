"""Do recorded reactor descriptors remove the study offset?  Study-held-out super learner on the independent compilation,
with the nine inputs of the main table and with nine inputs + gasifying agent, reactor type, bed material, catalyst use,
scale, operating mode and feed moisture.  FEAT=nine|reactor -> results/ext_study_oof_{FEAT}.csv"""
import os
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls
from sklearn.base import clone
from common import GAS, RAW9, RES, group_splits, model_zoo
from ext_data import load_ascher
F = os.environ.get("FEAT", "nine"); BASES = "CatBoost,LightGBM,XGBoost,ExtraTrees,RF,KRR,SVR,GPR".split(",")
e = load_ascher(); Y, G = e[GAS].to_numpy(float), e.study_id.to_numpy(); X = e[RAW9].copy()
if F == "reactor":
    c = pd.get_dummies(e[["gasifying_agent", "reactor_type", "bed_material", "scale", "operating_condition"]].astype(str)).astype(float)
    X = pd.concat([X, c, e[["catalyst"]].astype(float), e[["feed_moisture"]].astype(float)], axis=1)
X = X.to_numpy(float)


def fp(m, tr, te):
    P = np.zeros((len(te), 4))
    for j in range(4):
        z = clone(m); z.fit(X[tr], Y[tr, j]); P[:, j] = np.ravel(z.predict(X[te]))
    return P


def job(ok, tr, te):
    zoo = model_zoo(); tr, te = np.sort(tr), np.sort(te); o = {b: np.zeros((len(tr), 4)) for b in BASES}  # isotropic RBF for GPR in both sets
    for a, b_ in group_splits(G[tr], 5, 1, seed=ok):
        for b in BASES: o[b][b_] = fp(zoo[b], tr[a], tr[b_])
    p = {b: fp(zoo[b], tr, te) for b in BASES}; r = pd.DataFrame({"outer": ok, "repeat": ok // 5, "row": te}); s = np.zeros((len(tr), 4))
    for j, t in enumerate(GAS):
        Q = np.column_stack([o[b][:, j] for b in BASES]); w, _ = nnls(Q, Y[tr, j]); w = w / w.sum(); s[:, j] = Q @ w
        for b in BASES: r[f"{b}|{t}"] = p[b][:, j]
        r[f"Stack|{t}"] = np.column_stack([p[b][:, j] for b in BASES]) @ w
    return r


if __name__ == "__main__":
    out = Parallel(n_jobs=int(os.environ.get("NJOBS", "3")), verbose=5)(delayed(job)(k, a, b) for k, (a, b) in enumerate(group_splits(G, 5, 3, seed=7)))
    pd.concat(out).to_csv(RES / f"ext_study_oof_{F}.csv", index=False); print(F, X.shape)
