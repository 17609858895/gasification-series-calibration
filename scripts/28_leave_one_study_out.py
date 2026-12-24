"""Influence of single studies on the transfer test: R2 of the super learner in the independent compilation with zero to three
calibration runs after one study has been left out.  Same calibration draws as 18_external_calibration.py.
Writes results/ext_leave_study_out.csv"""
import numpy as np, pandas as pd
from common import GAS, RES
from ext_data import load_ascher
e = load_ascher(); e = e[~e.study.str.startswith(("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"))].reset_index(drop=True)
Y, G, S, C = e[GAS].to_numpy(float), e.feed_id.to_numpy(), e.study_id.to_numpy(), e.cond_id.to_numpy(); P = pd.read_csv(RES / "ext_frozen_pred.csv")[[f"Stack|{t}" for t in GAS]].to_numpy()
v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'").groupby("target")[["s2_within", "s2_between"]].mean().loc[GAS]; lam = (v.s2_within / v.s2_between).to_numpy()
sz = e.groupby("feed_id").cond_id.nunique(); EV = sz[sz >= 4].index.to_numpy(); rng = np.random.default_rng(20); rec = []
for q in range(50):
    for g in EV:
        r = np.where(G == g)[0]; cp = rng.permutation(np.unique(C[r])); cal = np.array([rng.choice(r[C[r] == c]) for c in cp[:3]]); t = r[~np.isin(C[r], cp[:3])]
        for k in range(4):
            p = np.maximum(P[t] + (k / (k + lam) * (Y[cal[:k]] - P[cal[:k]]).mean(0) if k else 0), 0); rec.append((S[r[0]], k, len(t), *((p - Y[t]) ** 2).sum(0), *Y[t].sum(0), *(Y[t] ** 2).sum(0)))
d = pd.DataFrame(rec, columns=["study", "k", "n"] + [f"{a}_{t}" for a in ("se", "y", "y2") for t in GAS]); out = []
for s in [None, *np.unique(d.study)]:
    a = d[d.study != s].groupby("k").sum()
    for k, x in a.iterrows(): r2 = [1 - x[f"se_{t}"] / (x[f"y2_{t}"] - x[f"y_{t}"] ** 2 / x.n) for t in GAS]; out.append(dict(left_out="none" if s is None else e.study[e.study_id == s].iloc[0], study=s, k=k, **dict(zip(GAS, r2)), mean=np.mean(r2)))
o = pd.DataFrame(out); o.to_csv(RES / "ext_leave_study_out.csv", index=False); print(o[o.k < 2].round(3).to_string())
