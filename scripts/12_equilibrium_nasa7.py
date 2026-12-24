"""Equilibrium yields with temperature-dependent enthalpies and entropies, and their change for a step in T, S/B and ER,
for the main and the independent compilation.
Writes results/eq_syngas_adm_nasa7.csv, results/eq_syngas_steps_nasa7.csv and results/eq_ext_steps_nasa7.csv"""
import numpy as np, pandas as pd
from common import RES, element_inventory, load_syngas
from ext_data import load_ascher
from thermo import SP, A, gibbs
COL = ["eq_" + s.replace("(s)", "s") for s in SP]
STEP = {"T": 100.0, "SB": 0.5, "ER": 0.1}


def table(d):
    return pd.DataFrame([gibbs(element_inventory(r), r["T"] + 273.15) for _, r in d.iterrows()], columns=COL)


def steps(d):
    out = table(d)
    b = np.array([element_inventory(r) for _, r in d.iterrows()]); print("max element residual (mol/kg)", np.abs(out.to_numpy() @ A.T - np.maximum(b, 1e-9)).max())
    for k, s in STEP.items():
        dd = d.copy(); dd[k] = dd[k] + s; out = pd.concat([out, table(dd).add_suffix(f"|{k}")], axis=1)
    return out


if __name__ == "__main__":
    m = steps(load_syngas(admissible=True)); m[COL].to_csv(RES / "eq_syngas_adm_nasa7.csv", index=False); m.to_csv(RES / "eq_syngas_steps_nasa7.csv", index=False)
    steps(load_ascher()).to_csv(RES / "eq_ext_steps_nasa7.csv", index=False)
