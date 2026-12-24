"""Reproduce the source-paper protocol (Li et al., GCE 2023 notebook) and evaluate the
same GBR configuration under leave-series-out CV, plus the applicability domain of
the published optimum (C 48-62 %, N < 0.5 %, ash 1-5 %, T 800-950 C, S/B 2.7-2.9,
ER 0-0.05)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from common import GAS, RAW9, RES, group_splits, load_syngas, r2

out = {}
d = load_syngas(fix_T=False)  # exactly as published
X, Y = d[RAW9].to_numpy(float), d[GAS].to_numpy(float)
sx, sy = StandardScaler().fit(X), StandardScaler().fit(Y)  # fitted on all rows, as in the notebook
Xtr, Xte, ytr, yte = train_test_split(sx.transform(X), sy.transform(Y), test_size=0.2, random_state=5)
gbr = MultiOutputRegressor(GradientBoostingRegressor(learning_rate=0.1, subsample=0.4, random_state=42,
                                                     n_estimators=31, max_depth=6)).fit(Xtr, ytr)
p = sy.inverse_transform(gbr.predict(Xte)); yt = sy.inverse_transform(yte)
out["Li2023 protocol (single 80/20 split)"] = [r2(yt[:, j], p[:, j]) for j in range(4)]
# random seeds of the same split
rs = []
for seed in range(50):
    Xtr, Xte, ytr, yte = train_test_split(X, Y, test_size=0.2, random_state=seed)
    m = MultiOutputRegressor(GradientBoostingRegressor(learning_rate=0.1, subsample=0.4, random_state=42,
                                                       n_estimators=31, max_depth=6)).fit(Xtr, ytr)
    rs.append([r2(yte[:, j], m.predict(Xte)[:, j]) for j in range(4)])
rs = np.array(rs)
splits = [dict(scheme="random", split=i, target=t, r2=rs[i, j]) for i in range(50) for j, t in enumerate(GAS)]
out["same GBR, 50 random 80/20 splits (mean)"] = rs.mean(0)
out["same GBR, 50 random 80/20 splits (5th pct)"] = np.percentile(rs, 5, axis=0)
# leave-series-out with the same model (pooled OOF over 3 repeats)
for name, dd in [("all rows", d), ("admissible rows", load_syngas(admissible=True))]:
    Xg, Yg = dd[RAW9].to_numpy(float), dd[GAS].to_numpy(float)
    sp = group_splits(dd.feed_id.values, 5, 3, seed=7)
    vals = []
    for rep in range(3):
        P = np.zeros_like(Yg)
        for tr, te in sp[rep * 5:(rep + 1) * 5]:
            m = MultiOutputRegressor(GradientBoostingRegressor(learning_rate=0.1, subsample=0.4, random_state=42,
                                                               n_estimators=31, max_depth=6)).fit(Xg[tr], Yg[tr])
            P[te] = m.predict(Xg[te])
        vals.append([r2(Yg[:, j], P[:, j]) for j in range(4)])
        splits += [dict(scheme=f"loso_{name.split()[0]}", split=rep, target=t, r2=vals[-1][j])
                   for j, t in enumerate(GAS)]
    out[f"same GBR, leave-series-out pooled ({name})"] = np.mean(vals, 0)
tab = pd.DataFrame(out, index=GAS).T
tab["mean"] = tab.mean(1)
tab.round(3).to_csv(RES / "li2023_reproduction.csv")
pub = [dict(scheme="published", split=0, target=t, r2=v) for t, v in
       zip(GAS, out["Li2023 protocol (single 80/20 split)"])]
pd.DataFrame(pub + splits).to_csv(RES / "li2023_splits.csv", index=False)  # per split, Fig. 1d
print(tab.round(3).to_string())

# applicability domain of the published optimum
opt = d[(d.C >= 48) & (d.N < 0.5) & (d.Ash.between(1, 5)) & (d["T"] >= 800) & (d.SB >= 2.5)]
print("\nrows inside the published optimum window:", len(opt), "series:", opt.feed_id.unique(),
      "H2 mean %.1f" % opt.H2.mean() if len(opt) else "")
near = d[(d.C >= 45) & (d.Ash <= 5) & (d.SB >= 2)]
print("rows near window (C>=45, ash<=5, S/B>=2):", len(near), "series:", near.feed_id.unique(),
      "H2 range", near.H2.min(), near.H2.max())
