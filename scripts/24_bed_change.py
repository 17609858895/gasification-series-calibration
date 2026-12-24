"""Does an offset survive a change of bed material or catalyst inside one external series?  One calibration run applied to
runs with the same or with a different bed/catalyst.  Writes results/ext_bed_change.csv"""
import numpy as np, pandas as pd
from common import GAS, RES
from ext_data import load_ascher
e = load_ascher(); e = e[~e.study.str.startswith(("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"))].reset_index(drop=True); Y = e[GAS].to_numpy(float); P = pd.read_csv(RES / "ext_frozen_pred.csv")[[f"Stack|{t}" for t in GAS]].to_numpy(); vy = Y.var(0, ddof=1)
v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'").groupby("target")[["s2_within", "s2_between"]].mean().loc[GAS]; w = 1 / (1 + (v.s2_within / v.s2_between).to_numpy()); bed = (e.bed_material.astype(str) + "|" + e.catalyst.astype(str) + "|" + e.reactor_type.astype(str)).to_numpy(); out = []
for g, r in e.groupby("feed_id").indices.items():
    if len(set(bed[r])) < 2: continue
    print(g, e.study.iloc[r[0]], pd.Series(bed[r]).value_counts().to_dict())
    for c in r:
        for t in r:
            if t != c: out.append(dict(study=e.study.iloc[c], series=g, same=bed[t] == bed[c], none=(((P[t] - Y[t]) ** 2) / vy).mean(), one=(((np.maximum(P[t] + w * (Y[c] - P[c]), 0) - Y[t]) ** 2) / vy).mean(), dT=abs(e["T"][t] - e["T"][c])))
o = pd.DataFrame(out); s = o.groupby(["series", "same"])[["none", "one"]].mean().reset_index(); s.to_csv(RES / "ext_bed_change.csv", index=False); print(np.sqrt(s.pivot(index="series", columns="same", values="one")).round(2).to_string()); q = s.pivot(index="series", columns="same", values="one").dropna(); print("NRMSE same / different", np.sqrt(q[True].mean()).round(3), np.sqrt(q[False].mean()).round(3), "series", len(q), "worse when different in", int((q[False] > q[True]).sum()))
r = e.index[(e.study.str.startswith("Arena, Waste")) & (e.O == 0) & (e.Ash == 1.0)] if False else e.index[e.feed_id == e.feed_id[e.study.str.startswith("Arena, Waste")].iloc[0]]; print(e.loc[r, ["T", "ER", "bed_material", "catalyst"] + GAS].round(2).to_string())
