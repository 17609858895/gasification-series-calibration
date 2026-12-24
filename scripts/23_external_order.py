"""Ordering of operating conditions within the external series that the main compilation does not contain: frozen super
learner, main-table linear slopes and Gibbs equilibrium.  Writes results/ext_order_frozen.csv and *_order_summary.csv"""
import numpy as np, pandas as pd
from common import GAS, RES, load_syngas
from ext_data import load_ascher
SH = ("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"); a = load_ascher(); keep = ~a.study.str.startswith(SH); e = a[keep].reset_index(drop=True); Y, G, C, S = e[GAS].to_numpy(float), e.feed_id.to_numpy(), e.cond_id.to_numpy(), e.study_id.to_numpy(); sd = Y.std(0, ddof=1); U = np.array([100, .5, .1])
d = load_syngas(admissible=True); gm = lambda v, g: v - pd.DataFrame(v).groupby(g).transform("mean").to_numpy(); X = d[["T", "SB", "ER"]].to_numpy(float) / U; B = np.linalg.lstsq(gm(X, d.feed_id.to_numpy()), gm(d[GAS].to_numpy(float), d.feed_id.to_numpy()), rcond=None)[0]
src = {"Super learner": pd.read_csv(RES / "ext_frozen_pred.csv")[[f"Stack|{t}" for t in GAS]].to_numpy(), "Linear slopes": e[["T", "SB", "ER"]].to_numpy(float) / U @ B, "Equilibrium": pd.read_csv(RES / "eq_ext_steps_nasa7.csv")[keep.to_numpy()][[f"eq_{t}" for t in GAS]].to_numpy()}
rec = []
for nm, p in src.items():
    for s in np.unique(G):
        r = np.where(G == s)[0]; m = pd.DataFrame(np.hstack([Y[r], p[r]])).groupby(C[r]).mean().to_numpy()
        if len(m) < 4: continue
        iu = np.triu_indices(len(m), 1)
        for j, t in enumerate(GAS):
            x, q = m[:, j], m[:, 4 + j]; da, dq = (x[:, None] - x)[iu], (q[:, None] - q)[iu]; ok = np.abs(da) > .05 * sd[j]
            if ok.sum(): rec.append(dict(source=nm, study=S[r[0]], series=s, target=t, pairs=ok.sum(), conc=np.mean(np.where(np.abs(dq[ok]) < 1e-9, .5, da[ok] * dq[ok] > 0)), best_regret=(x.max() - x[np.argmax(q)]) / max(x.max(), 1e-9)))
o = pd.DataFrame(rec); o.to_csv(RES / "ext_order_frozen.csv", index=False); rng = np.random.default_rng(4)
def summ(o, unit, tag):
    o = o.groupby(["source", unit] + (["series"] if unit != "series" else []) + ["target"])[["conc", "best_regret"]].mean().reset_index(); u = o[unit].unique(); out = []
    for (s, t), x in o.groupby(["source", "target"]):
        g = {k: v for k, v in x.groupby(unit)}; b = []
        for _ in range(1000):
            z = [g[k] for k in rng.choice(u, len(u)) if k in g]; b.append([np.concatenate([v.conc for v in z]).mean(), np.median(np.concatenate([v.best_regret for v in z]))])
        q = np.percentile(b, [2.5, 97.5], axis=0); out.append(dict(source=s, target=t, series=x.series.nunique(), conc=x.conc.mean(), lo=q[0, 0], hi=q[1, 0], median_regret=x.best_regret.median(), r_lo=q[0, 1], r_hi=q[1, 1]))
    out = pd.DataFrame(out); out.to_csv(RES / f"{tag}_order_summary.csv", index=False); print(tag); print(out.round(3).to_string())
summ(o, "study", "ext"); summ(pd.read_csv(RES / "main_order.csv"), "series", "main")
