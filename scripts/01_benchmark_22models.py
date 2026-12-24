"""22-learner benchmark on the syngas dataset under two validation regimes
(random row K-fold as in the source paper vs leave-feedstock-group-out) and
three feature sets (raw / physics descriptors / physics + Gibbs-equilibrium prior).

Outputs: results/bench_folds.csv (per fold), results/bench_summary.csv
"""
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from common import (GAS, RES, equilibrium_features, fix_gpr_dims, group_splits, load_syngas,
                    make_features, model_zoo, r2, random_splits, rmse)

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
FEATS = ARGS[0].split(",") if ARGS else ["raw", "phys", "phys_eq"]
LOGY = "--log" in sys.argv
ADM = "--adm" in sys.argv

d = load_syngas(admissible=ADM)
eq = equilibrium_features(d, cache=str(RES / ("eq_syngas_adm.csv" if ADM else "eq_syngas.csv")))
Xs = {k: make_features(d, k, eq) for k in FEATS}
Y = d[GAS].to_numpy(float)
schemes = {"random": random_splits(len(d), seed=7), "group": group_splits(d.feed_id.values, seed=7)}
zoo = model_zoo()


def run(mname, fset, scheme, k, tr, te):
    X = Xs[fset].to_numpy(float)
    out = []
    for j, t in enumerate(GAS):
        m = fix_gpr_dims(clone(zoo[mname]), X.shape[1])
        y = np.log1p(Y[tr, j]) if LOGY else Y[tr, j]
        m.fit(X[tr], y)
        p = np.ravel(m.predict(X[te]))
        if LOGY:
            p = np.expm1(p)
        out.append(dict(model=mname, feat=fset, scheme=scheme, fold=k, target=t,
                        r2=r2(Y[te, j], p), rmse=rmse(Y[te, j], p), n_test=len(te),
                        rows=te.tolist(), pred=p.tolist()))
    return out


t0 = time.time()
tasks = [(m, f, s, k, tr, te) for m in zoo for f in FEATS for s, sp in schemes.items()
         for k, (tr, te) in enumerate(sp)]
res = Parallel(n_jobs=int(__import__("os").environ.get("NJOBS", "12")), verbose=2)(delayed(run)(*a) for a in tasks)
df = pd.DataFrame([r for rr in res for r in rr])
tag = ("_log" if LOGY else "") + ("_adm" if ADM else "")
# pooled out-of-fold R2 per repeat (folds 0-4, 5-9, 10-14), the headline metric
pooled = []
for (m, f, s_, t), g in df.groupby(["model", "feat", "scheme", "target"]):
    j = GAS.index(t)
    for rep in range(3):
        gg = g[g.fold // 5 == rep]
        rows = np.concatenate([np.array(r) for r in gg.rows]); pred = np.concatenate([np.array(p) for p in gg.pred])
        pooled.append(dict(model=m, feat=f, scheme=s_, target=t, repeat=rep,
                           r2=r2(Y[rows, j], pred), rmse=rmse(Y[rows, j], pred)))
pooled = pd.DataFrame(pooled)
pooled.to_csv(RES / f"bench_pooled{tag}.csv", index=False)
ps = pooled.groupby(["scheme", "feat", "model", "target"]).r2.mean().unstack("target")
ps["meanR2"] = ps[GAS].mean(1)
ps.reset_index().to_csv(RES / f"bench_pooled_summary{tag}.csv", index=False)
print("POOLED", ps.meanR2.unstack(["scheme", "feat"]).sort_values(("group", FEATS[-1]), ascending=False).round(3).to_string())
df = df.drop(columns=["rows", "pred"])
df.to_csv(RES / f"bench_folds{tag}.csv", index=False)

# pooled-over-folds mean R2 per target, then averaged over targets
summ = (df.groupby(["scheme", "feat", "model", "target"]).r2.mean().unstack("target"))
summ["meanR2"] = summ[GAS].mean(1)
summ = summ.reset_index().sort_values(["scheme", "feat", "meanR2"], ascending=[True, True, False])
summ.to_csv(RES / f"bench_summary{tag}.csv", index=False)
pd.set_option("display.width", 200)
for (s, f), g in summ.groupby(["scheme", "feat"]):
    print(f"\n== {s} | {f} ==")
    print(g.drop(columns=["scheme", "feat"]).round(3).head(22).to_string(index=False))
print("elapsed %.1f s" % (time.time() - t0))
