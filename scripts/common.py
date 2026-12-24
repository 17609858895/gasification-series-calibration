"""Shared utilities: data loading, thermodynamic equilibrium prior, feature sets,
grouped CV splitters and a 22-model zoo for the biomass-gasification study.

Data source: Li J. et al., Green Chem. Eng. 4 (2023) 123-133 (author GitHub, MIT).
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.cluster.hierarchy import fcluster, linkage

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

COMP = ["S", "O", "C", "H", "N", "Ash"]
OPS = ["T", "SB", "ER"]
RAW9 = COMP + OPS
GAS = ["H2", "CH4", "CO2", "CO"]
PHASE = ["Char", "Tar", "Gas"]

# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def _feed_groups(df: pd.DataFrame, tol: float = 1.0) -> np.ndarray:
    """Cluster near-identical feedstock compositions (Chebyshev distance < tol, wt%)."""
    X = df[COMP].to_numpy(float)
    if len(np.unique(X, axis=0)) == 1:
        return np.zeros(len(df), int)
    Z = linkage(X, method="complete", metric="chebyshev")
    return fcluster(Z, t=tol, criterion="distance") - 1


def regime_of(df: pd.DataFrame) -> np.ndarray:
    return np.select(
        [(df.SB == 0) & (df.ER == 0), (df.SB > 0) & (df.ER == 0),
         (df.SB == 0) & (df.ER > 0), (df.SB > 0) & (df.ER > 0)],
        ["Pyrolysis", "Steam", "Air", "Air-steam"], "NA")


def load_syngas(fix_T: bool = True, admissible: bool = False, tol: float = 1.05) -> pd.DataFrame:
    """admissible=True keeps rows whose gas-phase carbon and hydrogen do not exceed the
    recorded inputs (feed + steam) by more than `tol`; the excluded rows imply an
    unrecorded carbon/hydrogen source (e.g. CO2 sweep gas, carbonate sorbent)."""
    d = pd.read_csv(DATA / "Gasification_syngas.csv", encoding="unicode_escape")
    d.columns = RAW9 + GAS
    d["T_flag"] = d["T"] < 300
    if fix_T:  # 600/800/100 sequences of one study: 100 is a truncated 1000 degC
        d.loc[d["T"] == 100, "T"] = 1000
    d["feed_id"] = _feed_groups(d)
    d["cond_id"] = d.groupby(RAW9, sort=False).ngroup()
    d["regime"] = regime_of(d)
    nC = d.C * 10 / 12.011
    d["CCE"] = (d.CH4 + d.CO2 + d.CO) / nC
    d["LHV"] = 0.2418 * d.H2 + 0.2830 * d.CO + 0.8026 * d.CH4  # MJ per kg feed
    d["H2CO"] = d.H2 / d.CO.clip(lower=0.05)
    h_av = d.H * 10 / 1.008 + d.SB * 1000 / 18.015 * 2
    d["HCE"] = (2 * d.H2 + 4 * d.CH4) / h_av
    d["admissible"] = (d.CCE <= tol) & (d.HCE <= tol)
    if admissible:
        d = d[d.admissible].reset_index(drop=True)
        d["feed_id"] = pd.factorize(d.feed_id)[0]
        d["cond_id"] = d.groupby(RAW9, sort=False).ngroup()
    return d


def load_phase() -> pd.DataFrame:
    d = pd.read_csv(DATA / "No_catalyst_phase.csv", encoding="unicode_escape")
    d.columns = RAW9 + PHASE
    d["feed_id"] = _feed_groups(d)
    d["cond_id"] = d.groupby(RAW9, sort=False).ngroup()
    d["regime"] = regime_of(d)
    return d


# --------------------------------------------------------------------------
# thermodynamic equilibrium prior (Gibbs minimisation, C-H-O-N + graphite)
# --------------------------------------------------------------------------
# Delta_f H (J/mol) and S (J/mol/K) at 298 K; Ellingham approximation (Delta Cp = 0)
_THERMO = {
    "H2": (0.0, 130.68), "CO": (-110530.0, 197.66), "CO2": (-393510.0, 213.79),
    "CH4": (-74870.0, 186.25), "H2O": (-241830.0, 188.84), "N2": (0.0, 191.61),
    "C(s)": (0.0, 5.74),
}
_SP = ["H2", "CO", "CO2", "CH4", "H2O", "N2", "C(s)"]
#               H2 CO CO2 CH4 H2O N2 C
_A = np.array([[0, 1, 1, 1, 0, 0, 1],    # C
               [2, 0, 0, 4, 2, 0, 0],    # H
               [0, 1, 2, 0, 1, 0, 0],    # O
               [0, 0, 0, 0, 0, 2, 0]],   # N
              float)
_R = 8.314462


def element_inventory(row) -> np.ndarray:
    nC = row["C"] * 10 / 12.011
    nH = row["H"] * 10 / 1.008
    nO = row["O"] * 10 / 15.999
    nN = row["N"] * 10 / 14.007
    nS = row["S"] * 10 / 32.06
    steam = row["SB"] * 1000 / 18.015
    o2_st = max(nC + nH / 4 + nS - nO / 2, 0.0)
    o2 = row["ER"] * o2_st
    n2 = 3.76 * o2
    return np.array([nC, nH + 2 * steam, nO + steam + 2 * o2, nN + 2 * n2])


def gibbs_equilibrium(b: np.ndarray, T_K: float) -> np.ndarray:
    """Return equilibrium moles of _SP per kg feed for element vector b."""
    g = np.array([_THERMO[s][0] - T_K * _THERMO[s][1] for s in _SP]) / (_R * T_K)
    gas = np.arange(6)
    b = np.maximum(b, 1e-9)

    def f(n):
        n = np.maximum(n, 1e-14)
        ng = n[gas].sum()
        return float(n @ g + np.sum(n[gas] * np.log(n[gas] / ng)))

    def grad(n):
        n = np.maximum(n, 1e-14)
        ng = n[gas].sum()
        gr = g.copy()
        gr[gas] += np.log(n[gas] / ng)
        return gr

    # feasible initial point
    x0 = np.full(7, 1e-3)
    x0[6] = b[0] * 0.3
    x0[1] = b[0] * 0.3
    x0[3] = b[0] * 0.1
    x0[2] = b[0] * 0.3
    x0[5] = b[3] / 2 + 1e-6
    x0[0] = max(b[1] / 4, 1e-3)
    x0[4] = max(b[1] / 4, 1e-3)
    cons = {"type": "eq", "fun": lambda n: _A @ n - b, "jac": lambda n: _A}
    best = None
    for start in (x0, np.full(7, max(b.sum() / 20, 1e-3))):
        r = minimize(f, start, jac=grad, constraints=[cons], method="SLSQP",
                     bounds=[(1e-14, None)] * 7, options={"maxiter": 500, "ftol": 1e-12})
        if best is None or (r.success and r.fun < best.fun):
            best = r
    return np.maximum(best.x, 0)


def equilibrium_features(df: pd.DataFrame, cache: str | None = None) -> pd.DataFrame:
    if cache and Path(cache).exists():
        eq = pd.read_csv(cache)
        if len(eq) == len(df):
            return eq
    rows = []
    for _, r in df.iterrows():
        b = element_inventory(r)
        n = gibbs_equilibrium(b, r["T"] + 273.15)
        rows.append(dict(zip(["eq_" + s.replace("(s)", "s") for s in _SP], n)))
    eq = pd.DataFrame(rows)
    if cache:
        eq.to_csv(cache, index=False)
    return eq


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------

def physics_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    nC = df.C * 10 / 12.011; nH = df.H * 10 / 1.008; nO = df.O * 10 / 15.999
    out["H_C"] = nH / nC
    out["O_C"] = nO / nC
    steam = df.SB * 1000 / 18.015
    o2_st = (nC + nH / 4 - nO / 2).clip(lower=0)
    out["O2_in"] = df.ER * o2_st
    out["steam_C"] = steam / nC                      # steam-to-carbon molar ratio
    out["Oin_C"] = (nO + steam + 2 * out.O2_in) / nC  # total O/C of the reacting system
    out["Hin_C"] = (nH + 2 * steam) / nC
    out["VM_proxy"] = 100 - df.Ash                  # combustible fraction
    # centred log-ratio of the closed composition (S,O,C,H,N,Ash)
    comp = df[COMP].clip(lower=0.01).to_numpy(float)
    clr = np.log(comp) - np.log(comp).mean(1, keepdims=True)
    for i, c in enumerate(COMP):
        out[f"clr_{c}"] = clr[:, i]
    return out


def make_features(df: pd.DataFrame, kind: str, eq: pd.DataFrame | None = None) -> pd.DataFrame:
    X = df[RAW9].copy()
    if kind == "raw":
        return X
    X = pd.concat([X, physics_descriptors(df)], axis=1)
    if kind == "phys":
        return X
    if kind == "phys_eq":
        e = eq.copy(); e.index = df.index
        e = e[["eq_H2", "eq_CO", "eq_CO2", "eq_CH4", "eq_H2O", "eq_Cs"]]
        return pd.concat([X, e], axis=1)
    raise ValueError(kind)


# --------------------------------------------------------------------------
# splitters
# --------------------------------------------------------------------------

def random_splits(n, n_splits=5, n_repeats=3, seed=0):
    from sklearn.model_selection import RepeatedKFold
    return list(RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(np.arange(n)))


def group_splits(groups, n_splits=5, n_repeats=3, seed=0):
    """Repeated GroupKFold with random group-to-fold assignment, size-balanced."""
    groups = np.asarray(groups)
    ug, counts = np.unique(groups, return_counts=True)
    splits = []
    rng = np.random.default_rng(seed)
    for rep in range(n_repeats):
        order = rng.permutation(len(ug))
        # greedy balance by size after random shuffle
        order = sorted(order, key=lambda i: -counts[i] + rng.uniform(0, 3))
        fold_of = {}
        load = np.zeros(n_splits)
        for i in order:
            k = int(np.argmin(load)); fold_of[ug[i]] = k; load[k] += counts[i]
        f = np.array([fold_of[g] for g in groups])
        for k in range(n_splits):
            splits.append((np.where(f != k)[0], np.where(f == k)[0]))
    return splits


# --------------------------------------------------------------------------
# model zoo (22 learners)
# --------------------------------------------------------------------------

def model_zoo(seed: int = 0) -> dict:
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import (AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor,
                                  GradientBoostingRegressor, HistGradientBoostingRegressor,
                                  RandomForestRegressor)
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import (BayesianRidge, ElasticNet, HuberRegressor, Lasso,
                                      LinearRegression, Ridge)
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor
    from catboost import CatBoostRegressor

    def sc(m):
        return make_pipeline(StandardScaler(), m)

    def sy(m):  # scale X and y
        return TransformedTargetRegressor(regressor=sc(m), transformer=StandardScaler())

    gpr_kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(1)) + WhiteKernel(0.1)
    zoo = {
        "LR": sc(LinearRegression()),
        "Ridge": sc(Ridge(alpha=1.0)),
        "Lasso": sc(Lasso(alpha=0.01, max_iter=20000)),
        "ElasticNet": sc(ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000)),
        "BayesRidge": sc(BayesianRidge()),
        "PLS": sy(PLSRegression(n_components=4)),
        "Huber": sy(HuberRegressor(max_iter=2000)),
        "KNN": sc(KNeighborsRegressor(n_neighbors=5, weights="distance")),
        "SVR": sy(SVR(C=10.0, epsilon=0.05, gamma="scale")),
        "KRR": sy(KernelRidge(kernel="rbf", alpha=0.05, gamma=0.05)),
        "GPR": sy(GaussianProcessRegressor(kernel=gpr_kernel, normalize_y=False,
                                           n_restarts_optimizer=1, random_state=seed)),
        "DT": DecisionTreeRegressor(max_depth=8, min_samples_leaf=2, random_state=seed),
        "RF": RandomForestRegressor(n_estimators=400, max_features=0.6, random_state=seed, n_jobs=1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=400, max_features=0.8, random_state=seed, n_jobs=1),
        "Bagging": BaggingRegressor(DecisionTreeRegressor(), n_estimators=200, random_state=seed, n_jobs=1),
        "AdaBoost": AdaBoostRegressor(DecisionTreeRegressor(max_depth=4), n_estimators=300,
                                      learning_rate=0.05, random_state=seed),
        "GBDT": GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, max_depth=3,
                                          subsample=0.8, random_state=seed),
        "HistGB": HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, min_samples_leaf=5,
                                                random_state=seed),
        "XGBoost": XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=4, subsample=0.8,
                                colsample_bytree=0.8, n_jobs=1, random_state=seed, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=1,
                                  random_state=seed, verbose=-1),
        "CatBoost": CatBoostRegressor(iterations=800, learning_rate=0.05, depth=5, verbose=0,
                                      random_seed=seed, thread_count=1, allow_writing_files=False),
        "MLP": sy(MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-2, solver="lbfgs", max_iter=4000,
                               random_state=seed)),
    }
    return zoo


def fix_gpr_dims(model, n_features):
    """Give the GPR an ARD length-scale vector matching the feature count."""
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    try:
        gpr = model.regressor.steps[-1][1]
        if gpr.__class__.__name__ == "GaussianProcessRegressor":
            gpr.kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(n_features),
                                                   length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(0.1)
    except AttributeError:
        pass
    return model


def r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
