"""Replication of the final pipeline on the three-phase product table (char/tar/gas, wt%).
Identical code path to 06_final_pipeline.py with PHASE targets.

Final pipeline: super learner (9 recorded inputs) + few-shot empirical-Bayes
series calibration + k-shot conformal intervals.

Stage 1  Super learner (NNLS stack) over 8 learners chosen from the 22-model
         benchmark, trained on 9 raw + physics descriptors + Gibbs-equilibrium
         prior features; weights from inner leave-series-out predictions.
Stage 2  For an unseen feedstock/reactor series with k calibration runs, the
         series offset is estimated with empirical-Bayes shrinkage:
            univariate   w_j = k / (k + s2_within_j / s2_between_j)
            multivariate b = S_b (S_b + S_e / k)^-1 rbar   (cross-species covariance)
         S_b, S_e are estimated from inner leave-series-out residuals only.
Stage 3  k-shot conformal intervals: the same calibration is simulated on the
         inner leave-series-out predictions to obtain nonconformity scores on the
         log1p scale for each k; the (1-alpha) quantile gives multiplicative bands.
         Superseded: these inner-OOF scores also fitted the stacking weights and under-cover;
         the reported intervals come from 11_transfer_comparators.py (held-out-series scores).

Evaluation: outer leave-series-out (5 folds x 3 repeats); within each test series
with >= 4 distinct conditions, 10 random calibration draws; evaluation rows never
share an operating condition with any calibration run.  The random-row scheme is
also run (zero-shot) for the interpolation reference.
Outputs: results/phase_*.csv (FEATSET=phys|phys_eq -> results/phase_{FEATSET}_*.csv)
"""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls
from sklearn.base import clone

from common import (PHASE as GAS, RAW9, load_phase, RES, equilibrium_features, fix_gpr_dims, group_splits, load_syngas,
                    make_features, model_zoo, r2, random_splits, rmse)

BASES = os.environ.get("BASES", "CatBoost,LightGBM,XGBoost,ExtraTrees,RF,KRR,SVR,GPR").split(",")
KS = [0, 1, 2, 3]
NREP_CAL = 10
MIN_COND = 4
ALPHA = 0.10

d = load_phase()
eq = equilibrium_features(d, cache=str(RES / "eq_phase.csv"))
FEATSET = os.environ.get("FEATSET", "raw")  # raw (main) | phys | phys_eq (ablations)
PFX = "phase_" if FEATSET == "raw" else f"phase_{FEATSET}_"
SCHEMES = os.environ.get("SCHEMES", "group,random").split(",")
FEAT = make_features(d, FEATSET, eq)
FC = list(FEAT.columns)
XA = FEAT.to_numpy(float)
Y = d[GAS].to_numpy(float)
G = d.feed_id.to_numpy()
COND = d.cond_id.to_numpy()
zoo = model_zoo()


def fit_pred(b, tr, te):
    P = np.zeros((len(te), len(GAS)))
    for j in range(len(GAS)):
        m = fix_gpr_dims(clone(zoo[b]), XA.shape[1])
        m.fit(XA[tr], Y[tr, j])
        P[:, j] = np.ravel(m.predict(XA[te]))
    return P


def nnls_w(P, y):
    w, _ = nnls(P, y)
    return w / w.sum() if w.sum() > 0 else np.full(P.shape[1], 1 / P.shape[1])


def var_comp(R, g):
    """Univariate and multivariate between/within covariance of residuals."""
    df = pd.DataFrame(R); df["g"] = g
    gm = df.groupby("g").transform("mean").to_numpy()
    E = R - gm
    Se = np.cov(E.T)
    means = df.groupby("g").mean().to_numpy()
    sizes = df.groupby("g").size().to_numpy()
    Sb = np.cov(means.T) - Se * np.mean(1 / sizes)
    # project to PSD
    vals, vecs = np.linalg.eigh(Sb)
    Sb = vecs @ np.diag(np.maximum(vals, 1e-3 * np.trace(Se) / len(GAS))) @ vecs.T
    return Sb, Se


def calibrate(pred_ev, rbar, k, Sb, Se, how):
    if k == 0 or how == "none":
        return pred_ev
    if how == "naive":
        return pred_ev + rbar
    if how == "EB-uni":
        w = k / (k + np.diag(Se) / np.diag(Sb))
        return pred_ev + w * rbar
    if how == "EB-multi":
        b = Sb @ np.linalg.solve(Sb + Se / k, rbar)
        return pred_ev + b
    raise ValueError(how)


def draw_calibration(rows, rng):
    """rows: indices of one series. Returns calibration rows (max(KS)) and evaluation rows."""
    conds = np.unique(COND[rows])
    cperm = rng.permutation(conds)
    cal = np.array([rng.choice(rows[COND[rows] == c]) for c in cperm[:max(KS)]])
    ev = rows[~np.isin(COND[rows], cperm[:max(KS)])]
    return cal, ev


def kshot_scores(oof, tr, Sb, Se, rng, how="EB-multi"):
    """Simulate k-shot calibration inside the training series to get conformal scores."""
    scores = {k: [] for k in KS}
    for g in np.unique(G[tr]):
        rows = tr[G[tr] == g]
        loc = np.searchsorted(tr, rows)  # positions in oof (tr is sorted)
        if len(np.unique(COND[rows])) < MIN_COND:
            # zero-shot scores still usable
            scores[0].append(np.abs(np.log1p(np.maximum(oof[loc], 0)) - np.log1p(Y[rows])))
            continue
        for _ in range(5):
            cal, ev = draw_calibration(rows, rng)
            pc = oof[np.searchsorted(tr, cal)]; pe = oof[np.searchsorted(tr, ev)]
            for k in KS:
                rbar = (Y[cal[:k]] - pc[:k]).mean(0) if k else 0
                p = np.maximum(calibrate(pe, rbar, k, Sb, Se, how), 0)
                scores[k].append(np.abs(np.log1p(p) - np.log1p(Y[ev])))
    return {k: np.vstack(v) for k, v in scores.items()}


def outer_job(ok, tr, te, scheme):
    tr = np.sort(tr); te = np.sort(te)
    rng = np.random.default_rng(100 + ok)
    inner = (group_splits(G[tr], n_splits=5, n_repeats=1, seed=ok) if scheme == "group"
             else random_splits(len(tr), n_splits=5, n_repeats=1, seed=ok))
    oof = {b: np.zeros((len(tr), len(GAS))) for b in BASES}
    for itr, ite in inner:
        for b in BASES:
            oof[b][ite] = fit_pred(b, tr[itr], tr[ite])
    test = {b: fit_pred(b, tr, te) for b in BASES}
    W = np.column_stack([nnls_w(np.column_stack([oof[b][:, j] for b in BASES]), Y[tr, j]) for j in range(len(GAS))])
    oof["Stack"] = np.column_stack([np.column_stack([oof[b][:, j] for b in BASES]) @ W[:, j] for j in range(len(GAS))])
    test["Stack"] = np.column_stack([np.column_stack([test[b][:, j] for b in BASES]) @ W[:, j] for j in range(len(GAS))])
    zero = pd.DataFrame({"outer": ok, "row": te, **{f"{m}|{t}": test[m][:, j] for m in test
                                                      for j, t in enumerate(GAS)}})
    wts = pd.DataFrame(W, index=BASES, columns=GAS).assign(outer=ok, scheme=scheme)
    if scheme != "group":
        return zero, wts, None, None, None
    # ---------- few-shot calibration on the test series
    comps = {m: var_comp(Y[tr] - oof[m], G[tr]) for m in ["Stack", "CatBoost", "KRR", "ExtraTrees"]}
    Sb, Se = comps["Stack"]
    sc = kshot_scores(oof["Stack"], tr, Sb, Se, rng)
    q = {k: np.quantile(v, min(1, np.ceil((len(v) + 1) * (1 - ALPHA)) / len(v)), axis=0) for k, v in sc.items()}
    recs = []
    for g in np.unique(G[te]):
        rows = te[G[te] == g]
        if len(np.unique(COND[rows])) < MIN_COND:
            continue
        for rep in range(NREP_CAL):
            cal, ev = draw_calibration(rows, rng)
            ci = np.searchsorted(te, cal); ei = np.searchsorted(te, ev)
            for m in ["Stack", "CatBoost", "KRR", "ExtraTrees"]:
                Sbm, Sem = comps[m]
                for how in ["naive", "EB-uni", "EB-multi"]:
                    if m != "Stack" and how != "EB-multi":
                        continue
                    for k in KS:
                        rbar = (Y[cal[:k]] - test[m][ci[:k]]).mean(0) if k else 0
                        p = np.maximum(calibrate(test[m][ei], rbar, k, Sbm, Sem, how), 0)
                        rec = dict(outer=ok, repeat=ok // 5, rep=rep, group=g, model=m, how=how, k=k)
                        for i, row in enumerate(ev):
                            r_ = dict(rec, row=row, **{f"p_{t}": p[i, j] for j, t in enumerate(GAS)})
                            if m == "Stack" and how == "EB-multi":
                                lo = np.expm1(np.log1p(p[i]) - q[k]); hi = np.expm1(np.log1p(p[i]) + q[k])
                                r_.update({f"lo_{t}": max(lo[j], 0) for j, t in enumerate(GAS)})
                                r_.update({f"hi_{t}": hi[j] for j, t in enumerate(GAS)})
                            recs.append(r_)
    vc = pd.DataFrame([dict(outer=ok, model=m, target=t, s2_between=comps[m][0][j, j],
                            s2_within=comps[m][1][j, j]) for m in comps for j, t in enumerate(GAS)])
    corr_b = pd.DataFrame(comps["Stack"][0], index=GAS, columns=GAS).assign(outer=ok)
    return zero, wts, pd.DataFrame(recs), vc, corr_b


if __name__ == "__main__":
    nj = int(os.environ.get("NJOBS", "6"))
    pd.set_option("display.width", 200)
    for scheme in SCHEMES:
        splits = (group_splits(G, 5, 3, seed=7) if scheme == "group" else random_splits(len(d), 5, 3, seed=7))
        out = Parallel(n_jobs=nj, verbose=5)(delayed(outer_job)(ok, tr, te, scheme)
                                             for ok, (tr, te) in enumerate(splits))
        zero = pd.concat([o[0] for o in out]); zero["repeat"] = zero.outer // 5
        pd.concat([o[1] for o in out]).to_csv(RES / f"{PFX}stack_weights_{scheme}.csv")
        zero.to_csv(RES / f"{PFX}zeroshot_oof_{scheme}.csv", index=False)
        pooled = []
        for rep, g in zero.groupby("repeat"):
            rows = g.row.to_numpy()
            for m in BASES + ["Stack"]:
                for j, t in enumerate(GAS):
                    pooled.append(dict(scheme=scheme, model=m, repeat=rep, target=t,
                                       r2=r2(Y[rows, j], g[f"{m}|{t}"]), rmse=rmse(Y[rows, j], g[f"{m}|{t}"])))
        pooled = pd.DataFrame(pooled)
        pooled.to_csv(RES / f"{PFX}zeroshot_pooled_{scheme}.csv", index=False)
        s = pooled.groupby(["model", "target"]).r2.mean().unstack(); s["meanR2"] = s[GAS].mean(1)
        print(f"\n=== zero-shot pooled R2 ({scheme}) ===\n", s.sort_values("meanR2", ascending=False).round(3).to_string())
        if scheme != "group":
            continue
        fs = pd.concat([o[2] for o in out]); fs.to_csv(RES / f"{PFX}fewshot_preds.csv", index=False)
        pd.concat([o[3] for o in out]).to_csv(RES / f"{PFX}varcomp.csv", index=False)
        pd.concat([o[4] for o in out]).to_csv(RES / f"{PFX}between_cov.csv")
        res = []
        for (m, how, k, repeat, rep), g in fs.groupby(["model", "how", "k", "repeat", "rep"]):
            rows = g.row.to_numpy()
            for j, t in enumerate(GAS):
                rr = dict(model=m, how=how, k=k, repeat=repeat, rep=rep, target=t,
                          r2=r2(Y[rows, j], g[f"p_{t}"]), rmse=rmse(Y[rows, j], g[f"p_{t}"]))
                if f"lo_{t}" in g and g[f"lo_{t}"].notna().all():
                    rr["coverage"] = float(np.mean((Y[rows, j] >= g[f"lo_{t}"]) & (Y[rows, j] <= g[f"hi_{t}"])))
                    rr["rel_width"] = float(np.median((g[f"hi_{t}"] - g[f"lo_{t}"]) / (Y[rows, j].mean())))
                res.append(rr)
        res = pd.DataFrame(res); res.to_csv(RES / f"{PFX}fewshot_metrics.csv", index=False)
        s = res.groupby(["model", "how", "k", "target"]).r2.mean().unstack("target"); s["meanR2"] = s[GAS].mean(1)
        print("\n=== few-shot pooled R2 on condition-disjoint rows ===\n", s.round(3).to_string())
        cv = res[(res.model == "Stack") & (res.how == "EB-multi")].groupby(["k", "target"])[["coverage", "rel_width"]].mean()
        print("\n=== k-shot conformal (target 0.90) ===\n", cv.round(3).to_string())
