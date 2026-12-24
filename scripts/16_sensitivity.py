"""Sensitivity of the main comparison to data decisions, with one learner (extremely randomised trees) in place of the
eight-learner stack.  CASE index from the command line -> results/sens_{case}.csv"""
import sys
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from common import COMP, GAS, RAW9, RES, group_splits, load_syngas, r2
from common import _feed_groups
CASES = {"base": {}, "tol_1.00": dict(tol=1.00), "tol_1.10": dict(tol=1.10), "all_rows": dict(adm=False), "drop_series": dict(whole=True), "O_balance": dict(ox=True),
         "drop_T1000fix": dict(noT=True), "group_0.5": dict(g=.5), "group_3": dict(g=3.), "group_5": dict(g=5.), "typical_feed": dict(typ=True), "cond_mean": dict(mean=True), "min_cond_5": dict(mc=5), "steam_air_only": dict(nopyro=True)}


def data(c):
    d = load_syngas(admissible=c.get("adm", True), tol=c.get("tol", 1.05))
    if c.get("whole"):
        a = load_syngas(); bad = set(map(tuple, a[~a.admissible][COMP].to_numpy())); fb = set(a[~a.admissible].feed_id); a = a[~a.feed_id.isin(fb)].reset_index(drop=True); d = a
    if c.get("ox"):
        nC, nH, nO, nS = d.C * 10 / 12.011, d.H * 10 / 1.008, d.O * 10 / 15.999, d.S * 10 / 32.06; o2 = (nC + nH / 4 + nS - nO / 2).clip(lower=0)
        d = d[(d.CO + 2 * d.CO2) <= 1.05 * (nO + d.SB * 1000 / 18.015 + 2 * d.ER * o2)]
    if c.get("noT"): d = d[~d.T_flag]
    if c.get("typ"): d = d[(d.O / d.C > .1) & (d.H / d.C * 12.011 / 1.008 > .5) & (d.H / d.C * 12.011 / 1.008 < 3)]
    if c.get("nopyro"): d = d[d.regime != "Pyrolysis"]
    if c.get("mean"): d = d.groupby(RAW9, sort=False, as_index=False)[GAS].mean()
    d = d.reset_index(drop=True); d["feed_id"] = _feed_groups(d, c.get("g", 1.0)); d["cond_id"] = d.groupby(RAW9, sort=False).ngroup(); return d


def run(name):
    c = CASES[name]; d = data(c); X, Y, G, C = d[RAW9].to_numpy(float), d[GAS].to_numpy(float), d.feed_id.to_numpy(), d.cond_id.to_numpy(); OP = X[:, 6:9] / np.array([100, 1, .1])
    gm = lambda a, g: pd.DataFrame(a).groupby(g).transform("mean").to_numpy(); rng = np.random.default_rng(1); mc = c.get("mc", 4)
    def fp(tr, te):
        return np.column_stack([ExtraTreesRegressor(200, max_features=.8, random_state=0, n_jobs=2).fit(X[tr], Y[tr, j]).predict(X[te]) for j in range(4)])
    def comp(R, g, k=0):
        e = R - gm(R, g); n = pd.Series(g).value_counts(); se = (e ** 2).sum(0) / (len(g) - len(n) - k); m = pd.DataFrame(R).groupby(g).mean().to_numpy(); sb = np.maximum(m.var(0, ddof=1) - se * np.mean(1 / n), 1e-3 * se); return se / sb, m.mean(0), sb / (sb + se)
    out, icc = {}, []; ser = set()
    for ok, (tr, te) in enumerate(group_splits(G, 5, 3, seed=7)):
        o = np.zeros((len(tr), 4))
        for a, b in group_splits(G[tr], 5, 1, seed=ok): o[b] = fp(tr[a], tr[b])
        P = np.zeros_like(Y); P[te] = fp(tr, te); lam, _, i = comp(Y[tr] - o, G[tr]); icc.append(i)
        B = np.linalg.lstsq(OP[tr] - gm(OP[tr], G[tr]), Y[tr] - gm(Y[tr], G[tr]), rcond=None)[0]; L = OP @ B; lamL, muL, _ = comp(Y[tr] - L[tr], G[tr], 3)
        for g in np.unique(G[te]):
            r = te[G[te] == g]; cs = np.unique(C[r])
            if len(cs) < mc: continue
            ser.add(g)
            for q in range(20):
                cp = rng.permutation(cs); cal = np.array([rng.choice(r[C[r] == k]) for k in cp[:3]]); ev = r[~np.isin(C[r], cp[:3])]
                for k in (0, 1, 3):
                    z = cal[:k]; w, wL = k / (k + lam), k / (k + lamL)
                    pr = {"learner": P[ev] + (w * (Y[z] - P[z]).mean(0) if k else 0), "linear": L[ev] + muL + (wL * ((Y[z] - L[z]).mean(0) - muL) if k else 0)}
                    if k: pr["carry-over"] = np.tile(Y[z].mean(0), (len(ev), 1))
                    for m, p in pr.items(): out.setdefault((m, k, ok // 5, q), []).append((ev, np.maximum(p, 0)))
    R = [dict(case=name, rule=m, k=k, r2=np.mean([r2(Y[np.concatenate([a for a, _ in v]), j], np.vstack([b for _, b in v])[:, j]) for j in range(4)])) for (m, k, _, _), v in out.items()]
    s = pd.DataFrame(R).groupby(["case", "rule", "k"]).r2.mean().reset_index(); s["rows"], s["series"], s["eval_series"], s["icc"] = len(d), len(np.unique(G)), len(ser), np.mean(icc); s.to_csv(RES / f"sens_{name}.csv", index=False)
    print(name, len(d), len(np.unique(G)), len(ser), round(np.mean(icc), 2), {f"{a.rule}{a.k}": round(a.r2, 3) for a in s.itertuples()}, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]: run(n)
