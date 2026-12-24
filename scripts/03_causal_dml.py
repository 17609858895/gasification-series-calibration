"""Group-aware double machine learning for the three operating levers
(temperature, equivalence ratio, steam/biomass) and a thermodynamic sign test.

For every lever x outcome pair:
  * LinearDML (heterogeneous in feedstock descriptors) with cross-fitting folds
    grouped by feedstock, so replicated conditions never straddle nuisance folds;
  * CausalForestDML for CATE surfaces;
  * refutations: placebo (within-group permuted treatment), random common cause,
    80 % feedstock-group subsets, and omitted-confounder robustness value;
  * equilibrium reference effect: finite-difference derivative of the Gibbs
    prior for the same rows ("what thermodynamics alone predicts");
  * unadjusted association: univariate OLS slope.
Outputs: results/dml_ate.csv, results/dml_refute.csv, results/dml_cate_*.csv
"""
import numpy as np
import pandas as pd
import econml_compat  # noqa: F401
from econml.dml import CausalForestDML, LinearDML
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor

from common import (COMP, RES, element_inventory, equilibrium_features, gibbs_equilibrium,
                    load_syngas, physics_descriptors)

rng = np.random.default_rng(42)
d = load_syngas(admissible=True)
eq = equilibrium_features(d, cache=str(RES / "eq_syngas_adm.csv"))
ph = physics_descriptors(d)
d["logH2CO"] = np.log((d.H2 + 0.05) / (d.CO + 0.05))
OUTCOMES = ["H2", "CO", "CH4", "CO2", "LHV", "logH2CO"]
LEVERS = {"T": 100.0, "ER": 0.1, "SB": 0.5}       # effect per unit change
MODIFIERS = ["Ash", "H_C", "O_C"]
groups = d.feed_id.values


def nuisance():
    return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.7,
                               random_state=0, n_jobs=8)


def design(lever):
    others = [o for o in LEVERS if o != lever]
    X = pd.concat([d[["Ash"]], ph[["H_C", "O_C"]]], axis=1)
    W = pd.concat([d[COMP[:-1]], d[others], ph[[c for c in ph.columns if c.startswith("clr_")]]], axis=1)
    return X.to_numpy(float), W.to_numpy(float)


def eq_effect(lever, delta):
    """Average finite-difference effect of the equilibrium prior."""
    base = eq[["eq_H2", "eq_CO", "eq_CH4", "eq_CO2"]].to_numpy()
    pert = []
    for _, r in d.iterrows():
        r2 = r.copy(); r2[lever] = r[lever] + delta
        n = gibbs_equilibrium(element_inventory(r2), r2["T"] + 273.15)
        pert.append([n[0], n[1], n[3], n[2]])
    diff = np.array(pert) - base
    out = dict(zip(["H2", "CO", "CH4", "CO2"], diff.mean(0)))
    out["LHV"] = (0.2418 * diff[:, 0] + 0.2830 * diff[:, 1] + 0.8026 * diff[:, 2]).mean()
    p = np.array(pert)
    out["logH2CO"] = np.mean(np.log((p[:, 0] + .05) / (p[:, 1] + .05)) -
                             np.log((base[:, 0] + .05) / (base[:, 1] + .05)))
    return out


pd.options.mode.chained_assignment = None
ate_rows, ref_rows = [], []
for lever, delta in LEVERS.items():
    X, W = design(lever)
    t = d[lever].to_numpy(float)
    eqe = eq_effect(lever, delta)
    for yname in OUTCOMES:
        y = d[yname].to_numpy(float)
        est = LinearDML(model_y=nuisance(), model_t=nuisance(), cv=5, random_state=0)
        est.fit(y, t, X=X, W=W, groups=groups)
        eff = est.effect(X, T0=t, T1=t + delta)
        lo, hi = est.effect_interval(X, T0=t, T1=t + delta, alpha=0.05)
        ate = est.ate_inference(X=X, T0=0, T1=delta)
        ci = ate.conf_int_mean(alpha=0.05)
        try:
            rv = float(est.robustness_value(alpha=0.05))
        except Exception:
            rv = np.nan
        slope = np.polyfit(t, y, 1)[0] * delta
        ate_rows.append(dict(lever=lever, delta=delta, outcome=yname, ATE=float(np.mean(eff)),
                             lo=float(ci[0]), hi=float(ci[1]), pval=float(ate.pvalue()),
                             robustness_value=rv, equilibrium_effect=eqe[yname],
                             unadjusted_slope=slope, sign_agree=np.sign(np.mean(eff)) == np.sign(eqe[yname])))
        # ---- refutations
        # placebo: globally permuted treatment (true effect = 0 by construction)
        tp = rng.permutation(t)
        pl = LinearDML(model_y=nuisance(), model_t=nuisance(), cv=5, random_state=0)
        pl.fit(y, tp, X=X, W=W, groups=groups)
        # random common cause
        Wr = np.column_stack([W, rng.normal(size=(len(d), 3))])
        rc = LinearDML(model_y=nuisance(), model_t=nuisance(), cv=5, random_state=0)
        rc.fit(y, t, X=X, W=Wr, groups=groups)
        # subsets of feedstock groups
        sub = []
        ug = np.unique(groups)
        for b in range(5):
            keep = np.isin(groups, rng.choice(ug, int(0.8 * len(ug)), replace=False))
            sb = LinearDML(model_y=nuisance(), model_t=nuisance(), cv=5, random_state=b)
            sb.fit(y[keep], t[keep], X=X[keep], W=W[keep], groups=groups[keep])
            sub.append(float(np.mean(sb.effect(X, T0=t, T1=t + delta))))
        ref_rows.append(dict(lever=lever, outcome=yname, ATE=float(np.mean(eff)),
                             placebo=float(np.mean(pl.effect(X, T0=tp, T1=tp + delta))),
                             random_cause=float(np.mean(rc.effect(X, T0=t, T1=t + delta))),
                             subset_mean=float(np.mean(sub)), subset_sd=float(np.std(sub))))
        print(lever, yname, "ATE=%.3f [%.3f, %.3f] eq=%.3f slope=%.3f RV=%.3f" %
              (np.mean(eff), ci[0], ci[1], eqe[yname], slope, rv))
    # CATE surface with causal forest for H2 and LHV
    for yname in ["H2", "LHV"]:
        cf = CausalForestDML(model_y=nuisance(), model_t=nuisance(), cv=5, n_estimators=600,
                             min_samples_leaf=5, random_state=0)
        cf.fit(d[yname].to_numpy(float), t, X=X, W=W, groups=groups)
        te = cf.effect(X, T0=t, T1=t + delta)
        lo, hi = cf.effect_interval(X, T0=t, T1=t + delta, alpha=0.1)
        pd.DataFrame({"Ash": X[:, 0], "H_C": X[:, 1], "O_C": X[:, 2], lever: t,
                      "regime": d.regime, "cate": te, "lo": lo, "hi": hi}).to_csv(
            RES / f"dml_cate_{lever}_{yname}.csv", index=False)

pd.DataFrame(ate_rows).to_csv(RES / "dml_ate.csv", index=False)
pd.DataFrame(ref_rows).to_csv(RES / "dml_refute.csv", index=False)
pd.set_option("display.width", 220)
print(pd.DataFrame(ate_rows).round(3).to_string())
print(pd.DataFrame(ref_rows).round(3).to_string())
