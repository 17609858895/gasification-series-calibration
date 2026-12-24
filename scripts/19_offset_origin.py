"""Where does the offset of the frozen learner sit?  Nested variance components (study, feedstock within study, run) and
transfer of an offset between two feedstocks of the same study.  Writes results/ext_nested.csv, results/ext_crossfeed.csv"""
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
# offset of the frozen learner: nested components (study / feedstock within study / run), unweighted ANOVA by REML
import statsmodels.formula.api as smf, warnings; warnings.filterwarnings("ignore"); nest = []; multi = e.groupby("study_id").feed_id.nunique()
for j, t in enumerate(GAS):
    q = pd.DataFrame(dict(r=Y[:, j] - P[:, j], y=Y[:, j], s=S, f=G.astype(str)))
    for nm in ("r", "y"):
        m = smf.mixedlm(f"{nm} ~ 1", q, groups="s", re_formula="1", vc_formula={"feed": "0 + f"}).fit(reml=True, method="powell"); a, b_, c = float(m.cov_re.iloc[0, 0]), float(m.vcomp[0]), m.scale; nest.append(dict(target=t, what={"r": "frozen residual", "y": "observed yield"}[nm], study=a / (a + b_ + c), feed=b_ / (a + b_ + c), run=c / (a + b_ + c), total_var=a + b_ + c))
nest = pd.DataFrame(nest); nest.to_csv(RES / "ext_nested.csv", index=False); print(nest.round(3).to_string()); print("studies with >1 feed", int((multi > 1).sum()), "of", len(multi))
# offset learnt on one feedstock applied to another feedstock of the same study
cf = []
for s in multi[multi > 1].index:
    fs = np.unique(G[S == s])
    for a in fs:
        for b in fs:
            if a == b: continue
            ra, rb = np.where(G == a)[0], np.where(G == b)[0]; w1 = 1 / (1 + lam)
            own = np.mean([((P[rb] + w1 * (Y[c] - P[c]) - Y[rb]) ** 2)[np.arange(len(rb)) != i].mean(0) for i, c in enumerate(rb)], 0) if len(rb) > 1 else np.full(4, np.nan)
            cf.append(dict(study=s, cal=a, test=b, **{f"zero_{t}": z for t, z in zip(GAS, ((P[rb] - Y[rb]) ** 2).mean(0))}, **{f"cross_{t}": z for t, z in zip(GAS, np.mean([((P[rb] + w1 * (Y[c] - P[c]) - Y[rb]) ** 2).mean(0) for c in ra], 0))}, **{f"own_{t}": z for t, z in zip(GAS, own)}))
cf = pd.DataFrame(cf).groupby(["study", "test"]).mean().drop(columns="cal").reset_index().dropna(); cf.to_csv(RES / "ext_crossfeed.csv", index=False); vy = Y.var(0, ddof=1); h = cf.groupby("study").mean()
for a in ("zero", "cross", "own"): print(a, [round(float(np.sqrt(h[f"{a}_{t}"].mean() / vy[j])), 3) for j, t in enumerate(GAS)], "mean NRMSE", round(float(np.sqrt(np.mean([h[f"{a}_{t}"].mean() / vy[j] for j, t in enumerate(GAS)]))), 3), "n studies", len(h))
