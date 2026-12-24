"""Difference in measured H2 yield between pairs of conditions that the super learner orders correctly and incorrectly.
Uses the same pairs as 15_within_series_response.py and 23_external_order.py (difference > 5% of the standard deviation).
Output: results/order_pairs.csv"""
import itertools
import numpy as np, pandas as pd
from common import RES, load_syngas
from ext_data import load_ascher
OVERLAP = ("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011")


def pairs(name, d, pred):
    n = d.groupby("feed_id").cond_id.nunique(); out = []
    for s in n[n >= 4].index:
        q = pd.DataFrame({"c": d.cond_id, "y": d.H2, "p": pred})[d.feed_id == s].groupby("c").mean()
        for i, j in itertools.combinations(range(len(q)), 2):
            dy, dp = q.y.iloc[i] - q.y.iloc[j], q.p.iloc[i] - q.p.iloc[j]
            if abs(dy) > .05 * d.H2.std(): out.append(dict(compilation=name, series=s, diff=abs(dy), correct=dy * dp > 0))
    o = pd.DataFrame(out); return o.groupby(["compilation", "correct"])["diff"].agg(["size", "median"]).reset_index()


if __name__ == "__main__":
    d = load_syngas(admissible=True).reset_index(drop=True); z = pd.read_csv(RES / "final_zeroshot_oof_group.csv")
    e = load_ascher(); e = e[~e.study.str.startswith(OVERLAP)].reset_index(drop=True); p = pd.read_csv(RES / "ext_frozen_pred.csv")
    o = pd.concat([pairs("main", d, z.groupby("row")["Stack|H2"].mean().reindex(range(len(d)))), pairs("independent", e, p["Stack|H2"])])
    o.to_csv(RES / "order_pairs.csv", index=False); print(o.to_string())
