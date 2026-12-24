"""Study-held-out predictions with nine inputs versus nine inputs + reactor descriptors: total, level and response R2 and
the paired difference (study bootstrap).  Writes results/ext_descriptor_test.csv"""
import numpy as np, pandas as pd
from common import GAS, RES
from ext_data import load_ascher
e = load_ascher(); Y, S, F, C = e[GAS].to_numpy(float), e.study_id.to_numpy(), e.feed_id.to_numpy(), e.cond_id.to_numpy(); st = np.unique(S); ix = {s: np.where(S == s)[0] for s in st}
def load(f):
    z = pd.read_csv(RES / f"ext_study_oof_{f}.csv"); A = np.zeros((z["repeat"].nunique(), len(Y), 4))
    for rep, x in z.groupby("repeat"): A[int(rep), x.row.to_numpy()] = x[[f"Stack|{t}" for t in GAS]].to_numpy()
    return A
gm = lambda a, g: pd.DataFrame(a).groupby(g).transform("mean").to_numpy()
def met(P, r, g):
    y, p, g = Y[r], P[:, r], g; ybar = y.mean(0); yg = gm(y, g); out = np.zeros((3, 4))
    for q in p:
        d = y - q; dg = gm(d, g); out += np.array([1 - (d ** 2).sum(0) / ((y - ybar) ** 2).sum(0), 1 - (dg ** 2).sum(0) / ((yg - ybar) ** 2).sum(0), 1 - ((d - dg) ** 2).sum(0) / ((y - yg) ** 2).sum(0)])
    return out / len(p)
import sys
FE = [f for f in ("nine", "reactor") if (RES / f"ext_study_oof_{f}.csv").exists()]; A = {f: load(f) for f in FE}; al = np.arange(len(Y)); rng = np.random.default_rng(3); R = []; B0 = {f: met(A[f], al, S) for f in FE}; bs = {f: [] for f in FE}
for _ in range(1000):
    pk = rng.integers(0, len(st), len(st)); r = np.concatenate([ix[st[i]] for i in pk]); g = np.concatenate([np.full(len(ix[st[i]]), a) for a, i in enumerate(pk)])
    for f in FE: bs[f].append(met(A[f], r, g))
bs = {f: np.array(b) for f, b in bs.items()}
for a, nm in enumerate(("total", "level", "response")):
    for f in FE:
        for j, t in enumerate(GAS + ["mean"]):
            v = B0[f][a].mean() if t == "mean" else B0[f][a, j]; b = bs[f][:, a].mean(1) if t == "mean" else bs[f][:, a, j]; R.append(dict(part=nm, features=f, target=t, value=v, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
    if len(FE) == 2:
        for j, t in enumerate(GAS + ["mean"]):
            D = B0["reactor"] - B0["nine"]; b = bs["reactor"] - bs["nine"]; v = D[a].mean() if t == "mean" else D[a, j]; b = b[:, a].mean(1) if t == "mean" else b[:, a, j]; R.append(dict(part=nm, features="reactor - nine", target=t, value=v, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
R = pd.DataFrame(R); R.to_csv(RES / "ext_descriptor_test.csv", index=False); print(R.pivot_table(index=["part", "features"], columns="target", values="value")[GAS + ["mean"]].round(3).to_string()); print(R[(R.target == "mean")].round(3).to_string())
