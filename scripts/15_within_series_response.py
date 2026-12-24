"""Operating responses that are free of series offsets: fixed-effect slopes of gas yields on T, S/B and ER within
feedstock series, against (i) the Gibbs-equilibrium step response of the same runs, (ii) pooled OLS slopes and
(iii) double-machine-learning estimates.  Series-cluster bootstrap (B = 2000).  Also: how well each source of
prediction orders the conditions of one series (pairwise concordance), which an additive offset cannot change.
SET=main|ext -> results/{main,ext}_response.csv, results/{main,ext}_order.csv"""
import os
import numpy as np, pandas as pd
from common import GAS, RES, load_syngas
SET = os.environ.get("SET", "main"); NB = 2000
STEP = {"T": 100.0, "SB": 0.5, "ER": 0.1}; OUT = GAS + ["LHV"]; LH = np.array([0.2418, 0.8026, 0.0, 0.2830])
if SET == "main":
    d = load_syngas(admissible=True); eqs = pd.read_csv(RES / "eq_syngas_steps_nasa7.csv")
    z = pd.read_csv(RES / "final_zeroshot_oof_group.csv")
else:
    from ext_data import load_ascher
    from importlib import import_module
    d = load_ascher(); f = RES / "eq_ext_steps_nasa7.csv"
    if not f.exists():
        from thermo import SP, gibbs
        from common import element_inventory
        tab = lambda x: pd.DataFrame([gibbs(element_inventory(r), r["T"] + 273.15) for _, r in x.iterrows()], columns=["eq_" + s.replace("(s)", "s") for s in SP])
        o = tab(d)
        for k, s in STEP.items():
            dd = d.copy(); dd[k] += s; o = pd.concat([o, tab(dd).add_suffix(f"|{k}")], axis=1)
        o.to_csv(f, index=False)
    eqs = pd.read_csv(f); z = None
    keep = ~d.study.str.startswith(("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011")).to_numpy()  # studies shared with the main table
    d, eqs = d[keep].reset_index(drop=True), eqs[keep].reset_index(drop=True)
G, C = d.feed_id.to_numpy(), d.cond_id.to_numpy(); Yg = d[GAS].to_numpy(float); Y = np.column_stack([Yg, Yg @ LH])
E0 = eqs[[f"eq_{t}" for t in GAS]].to_numpy(); E0 = np.column_stack([E0, E0 @ LH])
OP = d[list(STEP)].to_numpy(float) / np.array(list(STEP.values()))
# steam and air are absent in pyrolysis runs: S/B and ER slopes use dose variation among runs of the same series, whatever the mode
dm = lambda a: a - pd.DataFrame(a).groupby(G).transform("mean").to_numpy()
Xw, Yw, Ew = dm(OP), dm(Y), dm(E0); S = np.unique(G); idx = {s: np.where(G == s)[0] for s in S}
XX = np.array([Xw[i].T @ Xw[i] for i in idx.values()]); XY = np.array([Xw[i].T @ Yw[i] for i in idx.values()]); XE = np.array([Xw[i].T @ Ew[i] for i in idx.values()])
fit = lambda w: (np.linalg.lstsq(np.tensordot(w, XX, 1), np.tensordot(w, XY, 1), rcond=None)[0], np.linalg.lstsq(np.tensordot(w, XX, 1), np.tensordot(w, XE, 1), rcond=None)[0])
b, be = fit(np.ones(len(S))); rng = np.random.default_rng(3)
bt = [fit(np.bincount(rng.integers(0, len(S), len(S)), minlength=len(S)).astype(float)) for _ in range(NB)]; B = np.array([x[0] for x in bt])
P = np.column_stack([np.ones(len(d)), OP]); ols = np.linalg.lstsq(P, Y, rcond=None)[0][1:]
sd = Y.std(0, ddof=1); rows = []
for a, k in enumerate(STEP):
    nv = sum(1 for i in idx.values() if np.ptp(OP[i, a]) > 0)
    ste = eqs[[f"eq_{t}|{k}" for t in GAS]].to_numpy(); ste = (np.column_stack([ste, ste @ LH]) - E0).mean(0)
    for j, t in enumerate(OUT):
        lo, hi = np.percentile(B[:, a, j], [2.5, 97.5])
        rows.append(dict(lever=k, step=STEP[k], outcome=t, within=b[a, j], lo=lo, hi=hi, pooled=ols[a, j], equilibrium_within=be[a, j], equilibrium_step=ste[j], sd=sd[j], n_series_varying=nv))
r = pd.DataFrame(rows)
if SET == "main":
    m = pd.read_csv(RES / "dml_ate.csv").set_index(["lever", "outcome"]); r["dml"] = [m.ATE.get((x.lever, x.outcome), np.nan) for x in r.itertuples()]
r.to_csv(RES / f"{SET}_response.csv", index=False)
# ---- ordering of conditions within a series: condition means, all pairs differing by > 5 % of the outcome SD
cm = pd.DataFrame(Y[:, :4]).groupby(C).mean(); gc = pd.Series(G).groupby(C).first()
src = {"Equilibrium": [E0[:, :4]], "Linear slopes": None}
if z is not None:
    for m in ["Stack", "ExtraTrees", "XGBoost"]:
        L = []
        for rep, x in z.groupby("repeat"):
            p = np.zeros((len(d), 4)); p[x.row.to_numpy()] = x[[f"{m}|{t}" for t in GAS]].to_numpy(); L.append(p)
        src["Super learner" if m == "Stack" else m] = L
# leave-one-series-out linear slopes
ls = np.zeros((len(d), 4))
for n_, s in enumerate(S):
    w = np.ones(len(S)); w[n_] = 0; ls[idx[s]] = OP[idx[s]] @ fit(w)[0][:, :4]
src["Linear slopes"] = [ls]; rec = []
for nm, L in src.items():
    for rep, p in enumerate(L):
        pm = pd.DataFrame(p).groupby(C).mean()
        for s in S:
            c = gc.index[gc == s].to_numpy()
            if len(c) < 4: continue
            iu = np.triu_indices(len(c), 1)
            for j, t in enumerate(GAS):
                a = cm.loc[c, j].to_numpy(); q = pm.loc[c, j].to_numpy(); da, dq = (a[:, None] - a)[iu], (q[:, None] - q)[iu]
                ok = np.abs(da) > .05 * sd[j]
                if ok.sum(): rec.append(dict(source=nm, repeat=rep, series=s, target=t, pairs=ok.sum(), conc=np.mean(np.where(np.abs(dq[ok]) < 1e-9, .5, da[ok] * dq[ok] > 0)), best_regret=(a.max() - a[np.argmax(q)]) / max(a.max(), 1e-9)))
o = pd.DataFrame(rec); o.to_csv(RES / f"{SET}_order.csv", index=False)
pd.set_option("display.width", 220); print(r.round(2).to_string()); 
x = o.groupby(["source", "series", "target"])[["conc", "pairs", "best_regret"]].mean().reset_index()
print("series-mean concordance\n", x.groupby(["source", "target"]).conc.mean().unstack().round(3).to_string()); print("pair-weighted\n", x.assign(w=x.conc * x.pairs).groupby(["source", "target"])[["w", "pairs"]].sum().assign(c=lambda v: v.w / v.pairs).c.unstack().round(3).to_string()); print("H2 regret", x[x.target == "H2"].groupby("source").best_regret.median().round(3).to_dict(), "series", x.series.nunique())
