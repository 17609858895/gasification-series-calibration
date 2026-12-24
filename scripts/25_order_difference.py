"""Paired difference between the linear slopes and the super learner in the share of correctly ordered pairs of conditions.
Series bootstrap (main compilation) and study bootstrap (independent compilation).  Writes results/order_difference.csv"""
import numpy as np, pandas as pd
from common import GAS, RES
rng, out = np.random.default_rng(4), []
for tag, f, unit in (("independent", "ext_order_frozen.csv", "study"), ("main", "main_order.csv", "series")):
    x = pd.read_csv(RES / f)
    if "study" not in x: x["study"] = x.series
    for t in GAS:
        p = x[x.target == t].pivot_table(index=["study", "series"], columns="source", values="conc"); d = (p["Linear slopes"] - p["Super learner"]).dropna()
        g = [v.to_numpy() for _, v in d.groupby("study")]; b = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(2000)]
        out.append(dict(compilation=tag, target=t, series=len(d), diff=d.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), linear_better=int((d > 0).sum()), learner_better=int((d < 0).sum())))
out = pd.DataFrame(out); out.to_csv(RES / "order_difference.csv", index=False); print(out.round(3).to_string())
