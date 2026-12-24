"""Is the run closest to the centre of the operating window also the better calibration run in the independent compilation?
Same procedure and score as 17_calibration_point.py, with weights from the main compilation; paired differences between the
central run, the average run and the run farthest from the centre (bootstrap over series or studies).
Writes results/ext_calibration_point.csv and results/central_run_test.csv"""
import numpy as np, pandas as pd
from common import GAS, RES
from ext_data import load_ascher
SH = ("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"); U = np.array([100, .5, .1])
e = load_ascher(); e = e[~e.study.str.startswith(SH)].reset_index(drop=True); Y, G, C = e[GAS].to_numpy(float), e.feed_id.to_numpy(), e.cond_id.to_numpy(); S = e.groupby("feed_id").study_id.first()
P = pd.read_csv(RES / "ext_frozen_pred.csv")[[f"Stack|{t}" for t in GAS]].to_numpy(); sd = Y.std(0, ddof=1); OP = e[["T", "SB", "ER"]].to_numpy(float) / U
v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'").groupby("target")[["s2_within", "s2_between"]].mean().loc[GAS]; w = 1 / (1 + (v.s2_within / v.s2_between).to_numpy()); rec = []
for g in np.unique(G):
    r = np.where(G == g)[0]; cs = np.unique(C[r])
    if len(cs) < 4: continue
    oc = np.array([OP[r[C[r] == c][0]] for c in cs]); q = np.sqrt(((oc - oc.mean(0)) ** 2).sum(1)); q = q / q.max()
    for c, z in zip(cs, q):
        a, t = r[C[r] == c], r[C[r] != c]; m = np.mean([(((np.maximum(P[t] + w * (Y[i] - P[i]), 0) - Y[t]) / sd) ** 2).mean(0) for i in a], 0); m0 = (((P[t] - Y[t]) / sd) ** 2).mean(0)
        rec.append(dict(study=S[g], series=g, cond=c, dist=z, nmse=m.mean(), nmse0=m0.mean(), **{f"nmse_{x}": m[j] for j, x in enumerate(GAS)}))
o = pd.DataFrame(rec); o.to_csv(RES / "ext_calibration_point.csv", index=False)
main = pd.read_csv(RES / "calibration_point.csv").groupby(["series", "cond"])[["dist", "nmse", "nmse0"]].mean().reset_index(); main["study"] = main.series; rng = np.random.default_rng(26); out = []
for tag, m in (("main", main), ("independent", o)):
    b = m.groupby("series"); near, far = m.loc[b.dist.idxmin()].set_index("series"), m.loc[b.dist.idxmax()].set_index("series"); av = b[["nmse", "nmse0"]].mean(); T = pd.DataFrame(dict(central=near.nmse, edge=far.nmse, average=av.nmse, none=av.nmse0, best=b.nmse.min(), worst=b.nmse.max())); st = m.groupby("series").study.first().loc[T.index].to_numpy(); us = np.unique(st); ix = [np.where(st == s)[0] for s in us]; A = T.to_numpy()
    B = np.array([np.sqrt(A[np.concatenate([ix[i] for i in rng.integers(0, len(us), len(us))])].mean(0)) for _ in range(2000)]); f = np.sqrt(A.mean(0)); c = list(T.columns)
    for j, n in enumerate(c): out.append(dict(compilation=tag, quantity=n, value=f[j], lo=np.percentile(B[:, j], 2.5), hi=np.percentile(B[:, j], 97.5), series=len(T)))
    for a, d in (("edge", "central"), ("average", "central"), ("none", "central"), ("none", "average")): z = B[:, c.index(a)] - B[:, c.index(d)]; out.append(dict(compilation=tag, quantity=f"{a} - {d}", value=f[c.index(a)] - f[c.index(d)], lo=np.percentile(z, 2.5), hi=np.percentile(z, 97.5), series=int((T[d] < T[a]).sum())))
    print(tag, "share of runs that worsen", (m.nmse > m.nmse0).mean().round(3), "median error of the withheld series", round(np.sqrt(m.nmse0[m.nmse > m.nmse0].median()), 2), round(np.sqrt(m.nmse0[m.nmse <= m.nmse0].median()), 2))
out = pd.DataFrame(out); out.to_csv(RES / "central_run_test.csv", index=False); print(out.round(3).to_string())
