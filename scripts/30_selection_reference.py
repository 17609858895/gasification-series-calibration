"""References for the choice of an operating condition for H2 that need no model.
(1) the hottest condition of a series (ties: highest S/B, then lowest ER) and (2) a condition chosen at random.
The loss is the relative difference between the highest measured H2 yield of a series and the yield at the chosen condition.
It also counts the series in which a gas yield rises with T, S/B or ER among runs that differ only in this variable.
Output: results/selection_reference.csv, results/response_direction.csv"""
import numpy as np, pandas as pd
from common import GAS, RES, load_syngas
from ext_data import load_ascher
OVERLAP = ("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011")


def table(name, d, unit):
    out = []; n = d.groupby("feed_id").cond_id.nunique(); sd = d.H2.std(ddof=1)
    for s in n[n >= 4].index:
        q = d[d.feed_id == s].groupby("cond_id")[["T", "SB", "ER", "H2"]].mean(); best = q.H2.max()
        hot = q.sort_values(["T", "SB", "ER"], ascending=[False, False, True]).H2.iloc[0]
        i, j = np.triu_indices(len(q), 1); y = q.H2.to_numpy(); ok = np.abs(y[i] - y[j]) > .05 * sd
        if not ok.any(): continue
        t, b = q["T"].to_numpy(), q.SB.to_numpy(); k = np.sign(t[i] - t[j]); k = np.where(k == 0, np.sign(b[i] - b[j]), k); a = (y[i] - y[j]) * k
        out.append(dict(compilation=name, unit=d.loc[d.feed_id == s, unit].iloc[0], series=s, conditions=len(q), hottest=(best - hot) / best, random=float(np.mean((best - q.H2) / best)), order=np.mean(np.where(k[ok] == 0, .5, a[ok] > 0))))
    return pd.DataFrame(out)


def direction(name, d, v, gas):
    """Series in which a yield rises with v, from runs of a series that share the other two operating variables."""
    other = [x for x in ("T", "SB", "ER") if x != v]; up = n = 0
    for _, q in d.groupby("feed_id"):
        q = q.groupby(other).filter(lambda z: z[v].nunique() > 1)
        if len(q): g = q.groupby(other); n += 1; up += ((q[v] - g[v].transform("mean")) * (q[gas] - g[gas].transform("mean"))).sum() > 0
    return dict(compilation=name, variable=v, target=gas, series=n, rising=int(up))


if __name__ == "__main__":
    d = load_syngas(admissible=True); e = load_ascher(); e = e[~e.study.str.startswith(OVERLAP)].reset_index(drop=True)
    x = pd.concat([table("main", d.assign(u=d.feed_id), "u"), table("independent", e, "study_id")]); rng = np.random.default_rng(4); out = []
    for c, q in x.groupby("compilation"):
        g = [v for _, v in q.groupby("unit")]; bt = {k: [] for k in ("hottest", "random", "order")}
        for _ in range(2000):
            z = pd.concat([g[i] for i in rng.integers(0, len(g), len(g))])
            for k in ("hottest", "random"): bt[k].append(z[k].median())
            bt["order"].append(z.order.mean())
        for k in bt: v = q[k].mean() if k == "order" else q[k].median(); out.append(dict(compilation=c, quantity={"hottest": "median loss, hottest condition", "random": "median loss, random condition", "order": "pairs ordered correctly by temperature, then S/B"}[k], series=len(q), median_conditions=q.conditions.median(), value=v, lo=np.percentile(bt[k], 2.5), hi=np.percentile(bt[k], 97.5)))
    out = pd.DataFrame(out); out.to_csv(RES / "selection_reference.csv", index=False); print(out.round(3).to_string())
    dr = pd.DataFrame([direction(n, q, v, t) for n, q in (("main", d), ("independent", e)) for v in ("T", "SB", "ER") for t in GAS]); dr.to_csv(RES / "response_direction.csv", index=False); print(dr.to_string())
