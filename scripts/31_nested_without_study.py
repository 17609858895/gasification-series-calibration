"""Variance components of the residuals after the study of plastic waste with an unusual CO yield (Arena et al. 2010) has been left out.
Same model as in 19_offset_origin.py.  Output: results/ext_nested_without_study.csv"""
import warnings
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from common import GAS, RES
from ext_data import load_ascher
warnings.filterwarnings("ignore"); OVERLAP = ("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011")
if __name__ == "__main__":
    e = load_ascher(); e = e[~e.study.str.startswith(OVERLAP)].reset_index(drop=True); p = pd.read_csv(RES / "ext_frozen_pred.csv"); keep = ~e.study.str.startswith("Arena, Waste"); out = []
    for t in GAS:
        q = pd.DataFrame(dict(r=e[t] - p[f"Stack|{t}"], s=e.study_id, f=e.feed_id.astype(str)))[keep]
        m = smf.mixedlm("r ~ 1", q, groups="s", re_formula="1", vc_formula={"feed": "0 + f"}).fit(reml=True, method="powell"); v = np.array([float(m.cov_re.iloc[0, 0]), float(m.vcomp[0]), m.scale])
        out.append(dict(target=t, study=v[0] / v.sum(), feed=v[1] / v.sum(), run=v[2] / v.sum(), total_var=v.sum()))
    out = pd.DataFrame(out); out.to_csv(RES / "ext_nested_without_study.csv", index=False); print(out.round(3).to_string())
