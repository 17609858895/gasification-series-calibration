"""Frozen model on the independent compilation: level/response split, 0-3 calibration runs per external series, coverage of
the main-table conformal intervals.
Slopes, shrinkage weights and interval quantiles all come from the main table.  Study-cluster bootstrap.
Writes results/ext_calib_{summary,diff,series}.csv, ext_decomp.csv"""
import numpy as np, pandas as pd
from common import GAS, RES, load_syngas, r2
from ext_data import load_ascher
SHARED = ("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"); U = np.array([100, .5, .1])
d = load_syngas(admissible=True); Yd, Gd = d[GAS].to_numpy(float), d.feed_id.to_numpy()
e = load_ascher(); e = e[~e.study.str.startswith(SHARED)].reset_index(drop=True); f = pd.read_csv(RES / "ext_frozen_pred.csv"); assert (f.src_row == e.src_row).all()
Y, G, S, C = e[GAS].to_numpy(float), e.feed_id.to_numpy(), e.study_id.to_numpy(), e.cond_id.to_numpy(); P = f[[f"Stack|{t}" for t in GAS]].to_numpy(); PX = f[[f"XGBoost|{t}" for t in GAS]].to_numpy()
eq = pd.read_csv(RES / "eq_ext_steps_nasa7.csv") if (RES / "eq_ext_steps_nasa7.csv").exists() else None
gm = lambda a, g: pd.DataFrame(a).groupby(g).transform("mean").to_numpy()
OPd, OP = d[["T", "SB", "ER"]].to_numpy(float) / U, e[["T", "SB", "ER"]].to_numpy(float) / U
Bc = np.linalg.lstsq(OPd - gm(OPd, Gd), Yd - gm(Yd, Gd), rcond=None)[0]; L = OP @ Bc
v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'").groupby("target")[["s2_within", "s2_between"]].mean().loc[GAS]; lam = (v.s2_within / v.s2_between).to_numpy()
def vc(R, g, k):
    q = R - gm(R, g); n = pd.Series(g).value_counts(); se = (q ** 2).sum(0) / (len(g) - len(n) - k); m = pd.DataFrame(R).groupby(g).mean().to_numpy(); return se / np.maximum(m.var(0, ddof=1) - se * np.mean(1 / n), 1e-3 * se), m.mean(0)
lamL, muL = vc(Yd - OPd @ Bc, Gd, 3); mu = pd.DataFrame(Yd).groupby(Gd).mean().mean().to_numpy(); lamC, _ = vc(Yd, Gd, 0)
# decomposition on evaluation series
sz = e.groupby("feed_id").cond_id.nunique(); EV = sz[sz >= 4].index.to_numpy(); ev = np.isin(G, EV); yy, gg = Y[ev], G[ev]; dec = []
for nm, p in {"stack": P, "XGBoost": PX}.items():
    p = p[ev]; r = yy - p; lv, rs = gm(r, gg) , r - gm(r, gg); yl = gm(yy, gg) - yy.mean(0); yr = yy - gm(yy, gg)
    for j, t in enumerate(GAS): dec.append(dict(model=nm, target=t, total=1 - (r[:, j] ** 2).sum() / ((yy[:, j] - yy[:, j].mean()) ** 2).sum(), level=1 - (lv[:, j] ** 2).sum() / (yl[:, j] ** 2).sum(), response=1 - (rs[:, j] ** 2).sum() / (yr[:, j] ** 2).sum(), level_share=(lv[:, j] ** 2).sum() / (r[:, j] ** 2).sum(), icc_obs=(yl[:, j] ** 2).sum() / ((yy[:, j] - yy[:, j].mean()) ** 2).sum(), cor_level=np.corrcoef(gm(yy, gg)[:, j], gm(p, gg)[:, j])[0, 1], bias=lv[:, j].mean()))
D = pd.DataFrame(dec); D.to_csv(RES / "ext_decomp.csv", index=False); print(D.round(3).to_string())
# k-shot
rng = np.random.default_rng(20); NR = 50; rows = []
for q in range(NR):
    for g in EV:
        r = np.where(G == g)[0]; cp = rng.permutation(np.unique(C[r])); cal = np.array([rng.choice(r[C[r] == c]) for c in cp[:3]]); t = r[~np.isin(C[r], cp[:3])]
        for k in range(4):
            z = cal[:k]; o = {"frozen learner": P[t] + (k / (k + lam) * (Y[z] - P[z]).mean(0) if k else 0), "linear EB": L[t] + muL + (k / (k + lamL) * ((Y[z] - L[z]).mean(0) - muL) if k else 0)}
            if k: o["carry-over"] = np.tile(Y[z].mean(0), (len(t), 1)); o["carry-over EB"] = np.tile(mu + k / (k + lamC) * (Y[z].mean(0) - mu), (len(t), 1)); o["linear"] = L[t] + (Y[z] - L[z]).mean(0); o["learner full offset"] = P[t] + (Y[z] - P[z]).mean(0)
            else: o["training mean"] = np.tile(mu, (len(t), 1))
            for m, p in o.items():
                p = np.maximum(p, 0)
                for i, a in enumerate(t): rows.append((q, m, k, g, S[a], a, *p[i]))
R = pd.DataFrame(rows, columns=["rep", "rule", "k", "series", "study", "row"] + GAS); yt = Y[R.row.to_numpy()]
for j, t in enumerate(GAS): R[f"se_{t}"] = (yt[:, j] - R[t]) ** 2; R[f"y_{t}"] = yt[:, j]; R[f"y2_{t}"] = yt[:, j] ** 2
A = R.groupby(["rule", "k", "study"])[[f"{a}_{t}" for a in ("se", "y", "y2") for t in GAS]].sum(); N = R.groupby(["rule", "k", "study"]).size() ; st = np.unique(S[ev]); rep = {}
def score(w):
    out = {}
    for (m, k), x in A.groupby(level=[0, 1]):
        x = x.droplevel([0, 1]).reindex(st).fillna(0); n = N[m, k].reindex(st).fillna(0).to_numpy() @ w; out[m, k] = [1 - (w @ x[f"se_{t}"]) / (w @ x[f"y2_{t}"] - (w @ x[f"y_{t}"]) ** 2 / n) for t in GAS]
    return pd.DataFrame(out, index=GAS)
b0 = score(np.ones(len(st))); bs = [score(np.bincount(rng.integers(0, len(st), len(st)), minlength=len(st)).astype(float)) for _ in range(2000)]; BM = np.array([x.mean().to_numpy() for x in bs]); lo, hi = np.percentile(BM, [2.5, 97.5], axis=0)
T = b0.T; T["mean"] = b0.mean(); T["lo"], T["hi"] = lo, hi; T.index.names = ["rule", "k"]; T.reset_index().to_csv(RES / "ext_calib_summary.csv", index=False); print(T.sort_index(level=1).round(3).to_string())
cols = list(b0.columns); I = lambda a: cols.index(a); dd, dg = [], []; BG = np.array([x.to_numpy() for x in bs])
for a, b in [(("frozen learner", k), (m, k)) for k in (1, 2, 3) for m in ("carry-over", "carry-over EB", "linear", "linear EB", "learner full offset")] + [(("frozen learner", k), ("frozen learner", 0)) for k in (1, 2, 3)]:
    z = BM[:, I(a)] - BM[:, I(b)]; dd.append(dict(a=a[0], b=f"{b[0]} (k={b[1]})", k=a[1], diff=b0.mean()[a] - b0.mean()[b], lo=np.percentile(z, 2.5), hi=np.percentile(z, 97.5)))
    for j, t in enumerate(GAS): zz = BG[:, j, I(a)] - BG[:, j, I(b)]; dg.append(dict(a=a[0], b=f"{b[0]} (k={b[1]})", k=a[1], target=t, diff=b0.loc[t, a] - b0.loc[t, b], lo=np.percentile(zz, 2.5), hi=np.percentile(zz, 97.5)))
dd = pd.DataFrame(dd); dd.to_csv(RES / "ext_calib_diff.csv", index=False); pd.DataFrame(dg).to_csv(RES / "ext_calib_diff_gas.csv", index=False); print(dd.round(3).to_string())
R.groupby(["rule", "k", "study", "series"])[[f"se_{t}" for t in GAS]].mean().reset_index().to_csv(RES / "ext_calib_series.csv", index=False)
print("series", len(EV), "studies", len(st), "rows", ev.sum())
