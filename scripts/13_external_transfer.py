"""External test: the super learner trained on the whole main table is frozen and applied to the studies of the
independent compilation (Ascher et al. 2022) that the main table does not contain.
Writes results/ext_frozen_pred.csv (one row per external run and learner)."""
import os
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls
from sklearn.base import clone
from common import GAS, RAW9, RES, fix_gpr_dims, group_splits, load_syngas, model_zoo
from ext_data import load_ascher
SHARED = ("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011")
BASES = "CatBoost,LightGBM,XGBoost,ExtraTrees,RF,KRR,SVR,GPR".split(",")
d = load_syngas(admissible=True); X, Y, G = d[RAW9].to_numpy(float), d[GAS].to_numpy(float), d.feed_id.to_numpy()
e = load_ascher(); e = e[~e.study.str.startswith(SHARED)].reset_index(drop=True); Z = e[RAW9].to_numpy(float)
inner = group_splits(G, 5, 1, seed=0)


def job(b, j):
    zoo = model_zoo(); mk = lambda: fix_gpr_dims(clone(zoo[b]), 9); o = np.zeros(len(d))
    for tr, te in inner:
        m = mk(); m.fit(X[tr], Y[tr, j]); o[te] = np.ravel(m.predict(X[te]))
    m = mk(); m.fit(X, Y[:, j]); return b, j, o, np.ravel(m.predict(Z))


if __name__ == "__main__":
    R = Parallel(n_jobs=int(os.environ.get("NJOBS", "3")), verbose=1)(delayed(job)(b, j) for j in range(4) for b in BASES)
    O = {(b, j): (o, p) for b, j, o, p in R}; out = e[["src_row", "study"]].copy(); W = []
    for j, t in enumerate(GAS):
        w, _ = nnls(np.column_stack([O[b, j][0] for b in BASES]), Y[:, j]); w /= w.sum(); W.append(w)
        for b in BASES: out[f"{b}|{t}"] = O[b, j][1]
        out[f"Stack|{t}"] = np.column_stack([O[b, j][1] for b in BASES]) @ w
    out.to_csv(RES / "ext_frozen_pred.csv", index=False); pd.DataFrame(np.array(W).T, index=BASES, columns=GAS).to_csv(RES / "ext_frozen_weights.csv")
    print(len(e), e.study.nunique())
