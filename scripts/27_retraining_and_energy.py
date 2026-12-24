"""(a) On the same runs of the independent studies: the frozen model against the same super learner retrained on the other
independent studies, without calibration and with 1-3 calibration runs.  (b) Error of the energy content of the gas
(lower heating value of H2, CH4 and CO, MJ per kg of dry feed) before and after calibration in both compilations.
Writes results/retraining_test.csv and results/energy_content.csv"""
import numpy as np, pandas as pd
from common import GAS, RES, load_syngas
from ext_data import load_ascher
SH = ("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"); H = np.array([241.8, 802.3, 0.0, 283.0]) / 1000
v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'").groupby("target")[["s2_within", "s2_between"]].mean().loc[GAS]; lam = (v.s2_within / v.s2_between).to_numpy()
def draws(G, C, n, rng):
    sz = pd.Series(C).groupby(G).nunique()
    for q in range(n):
        for g in sz[sz >= 4].index:
            r = np.where(G == g)[0]; cp = rng.permutation(np.unique(C[r])); yield g, np.array([rng.choice(r[C[r] == c]) for c in cp[:3]]), r[~np.isin(C[r], cp[:3])]
def simulate(Y, preds, G, C, unit, n=50, seed=20):
    """the draws are those of 18_external_calibration.py; sums per unit for every prediction set and k: n, squared error, y, y2 for four gases and the energy content"""
    us = np.unique(unit); ui = {u: i for i, u in enumerate(us)}; A = {(m, k): np.zeros((len(us), 16)) for m in preds for k in range(4)}
    for g, cal, t in draws(G, C, n, np.random.default_rng(seed)):
        u = ui[unit[t[0]]]; y = np.column_stack([Y[t], Y[t] @ H])
        for m, PP in preds.items():
            for P in PP:
                for k in range(4):
                    c = cal[:k]; p = np.maximum(P[t] + (k / (k + lam) * (Y[c] - P[c]).mean(0) if k else 0), 0); p = np.column_stack([p, p @ H]); A[m, k][u] += np.r_[len(t), ((p - y) ** 2).sum(0), y.sum(0), (y ** 2).sum(0)]
    return us, A
def r2(s): n = s[..., :1]; return 1 - s[..., 1:6] / (s[..., 11:] - s[..., 6:11] ** 2 / n), np.sqrt(s[..., 1:6] / n)
def boot(us, seed=1): rng = np.random.default_rng(seed); return np.array([np.bincount(rng.integers(0, len(us), len(us)), minlength=len(us)) for _ in range(2000)], float)
a = load_ascher(); keep = ~a.study.str.startswith(SH); pos = np.where(keep)[0]; e = a[keep].reset_index(drop=True); Y, G, C, S = e[GAS].to_numpy(float), e.feed_id.to_numpy(), e.cond_id.to_numpy(), e.study_id.to_numpy()
fz = pd.read_csv(RES / "ext_frozen_pred.csv")[[f"Stack|{t}" for t in GAS]].to_numpy(); z = pd.read_csv(RES / "ext_study_oof_nine.csv"); RT = []
for _, x in z.groupby("repeat"): p = np.full((len(a), 4), np.nan); p[x.row.to_numpy()] = x[[f"Stack|{t}" for t in GAS]].to_numpy(); RT.append(p[pos])
assert not np.isnan(np.array(RT)).any()
us, A = simulate(Y, {"frozen": [fz], "retrained": RT}, G, C, S); W = boot(us); out = []; B = {}
for key, s in A.items(): R, E = r2(s.sum(0)); BR, BE = r2(W @ s); m = BR[:, :4].mean(1); B[key] = m; out.append(dict(model=key[0], k=key[1], **dict(zip(GAS, R[:4])), mean=R[:4].mean(), lo=np.percentile(m, 2.5), hi=np.percentile(m, 97.5)))
o = pd.DataFrame(out); mm = o.set_index(["model", "k"])["mean"]
for x, y in ((("frozen", 1), ("retrained", 0)), (("retrained", 0), ("frozen", 0)), (("retrained", 1), ("retrained", 0)), (("retrained", 1), ("frozen", 1))): q = B[x] - B[y]; o.loc[len(o)] = [f"{x[0]} k={x[1]} minus {y[0]} k={y[1]}", np.nan] + [np.nan] * 4 + [mm[x] - mm[y], np.percentile(q, 2.5), np.percentile(q, 97.5)]
o.to_csv(RES / "retraining_test.csv", index=False); print(o.round(3).to_string())
d = load_syngas(admissible=True); Yd, Gd, Cd = d[GAS].to_numpy(float), d.feed_id.to_numpy(), d.cond_id.to_numpy(); z = pd.read_csv(RES / "final_zeroshot_oof_group.csv"); PM = []
for _, x in z.groupby("repeat"): p = np.full((len(d), 4), np.nan); p[x.row.to_numpy()] = x[[f"Stack|{t}" for t in GAS]].to_numpy(); PM.append(p)
ud, D = simulate(Yd, {"main": PM}, Gd, Cd, Gd); out = []
for tag, u, src, key in (("main", ud, D, "main"), ("independent", us, A, "frozen")):
    W = boot(u)
    for k in range(4): R, E = r2(src[key, k].sum(0)); BR, BE = r2(W @ src[key, k]); s = src[key, k].sum(0); out.append(dict(compilation=tag, k=k, mean_measured=s[10] / s[0], r2=R[4], r2_lo=np.percentile(BR[:, 4], 2.5), r2_hi=np.percentile(BR[:, 4], 97.5), rmse=E[4], rmse_lo=np.percentile(BE[:, 4], 2.5), rmse_hi=np.percentile(BE[:, 4], 97.5), **{f"rmse_{t}": E[j] for j, t in enumerate(GAS)}, **{f"mean_{t}": s[6 + j] / s[0] for j, t in enumerate(GAS)}))
o = pd.DataFrame(out); o.to_csv(RES / "energy_content.csv", index=False); print(o.round(3).to_string())
