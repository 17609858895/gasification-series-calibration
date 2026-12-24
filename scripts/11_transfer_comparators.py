"""Level-response decomposition of held-out-series skill, and calibration against rules that need no learner.

Part 1  Exact split of the squared error of out-of-series predictions into a level part (series means) and a
        response part (deviations from the series mean), each as an R2 against the same split of the observations.
Part 2  k-run calibration of a held-out series (k = 0-3) with common calibration draws for all rules:
          carry-over   mean of the calibration runs, no model
          carry-over-EB  the same, shrunk towards the training mean
          equilibrium  Gibbs equilibrium yields + mean calibration residual
          linear       additive T, S/B, ER slopes estimated within the training series + mean calibration residual
          linear EB    the same slopes, with the series level shrunk towards the mean level of the training series
          stack        super learner + naive / univariate-EB offset
        Evaluation runs never share an operating condition with a calibration run and are the same for every k.
Part 3  90 % split-conformal intervals with scores from the other held-out series (EB-univariate rule).
Uncertainty: percentile bootstrap over evaluation series (B = 2000).
TABLE=syngas|phase.  Outputs: results/{syngas,phase}_{decomp,calib_long,calib_summary,calib_diff,calib_series,interval}.csv
"""
import os
import numpy as np
import pandas as pd
from common import GAS, PHASE, RES, group_splits, load_phase, load_syngas, r2

TABLE = os.environ.get("TABLE", "syngas")
NDRAW, NB, ALPHA, KS = 50, 2000, 0.10, [0, 1, 2, 3]
if TABLE == "syngas":
    TG, PFX, d = GAS, "final_", load_syngas(admissible=True)
    eq = pd.read_csv(RES / os.environ.get("EQFILE", "eq_syngas_adm_nasa7.csv"))
else:
    TG, PFX, d, eq = PHASE, "phase_", load_phase(), None
Y, G, C = d[TG].to_numpy(float), d.feed_id.to_numpy(), d.cond_id.to_numpy()
OP = d[["T", "SB", "ER"]].to_numpy(float) / np.array([100.0, 1.0, 0.1])
z = pd.read_csv(RES / f"{PFX}zeroshot_oof_group.csv")
zr = pd.read_csv(RES / f"{PFX}zeroshot_oof_random.csv")
vc = pd.read_csv(RES / f"{PFX}varcomp.csv").query("model == 'Stack'")
MODELS = sorted({c.split("|")[0] for c in z.columns if "|" in c})


def gmean(a, g=G):
    return pd.DataFrame(a).groupby(g).transform("mean").to_numpy()


def split_skill(P):
    """level R2, response R2, total R2, level share of squared error; per target"""
    E = P - Y
    ym, em = gmean(Y), gmean(E)
    lev = 1 - (em ** 2).sum(0) / ((ym - Y.mean(0)) ** 2).sum(0)
    rsp = 1 - ((E - em) ** 2).sum(0) / ((Y - ym) ** 2).sum(0)
    return lev, rsp, 1 - (E ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0), (em ** 2).sum(0) / (E ** 2).sum(0)


# ---------------------------------------------------------------- part 1
rows = []
ym = gmean(Y)
obs_share = ((ym - Y.mean(0)) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
for sch, zz in [("group", z), ("random", zr)]:
    for rep, x in zz.groupby("repeat"):
        for m in MODELS:
            P = np.zeros_like(Y); P[x.row.to_numpy()] = x[[f"{m}|{t}" for t in TG]].to_numpy()
            for nm, v in zip(["level", "response", "total", "level_share_of_error"], split_skill(P)):
                rows += [dict(scheme=sch, repeat=rep, model=m, target=t, part=nm, value=v[j]) for j, t in enumerate(TG)]
rows += [dict(scheme="observed", repeat=0, model="-", target=t, part="between_share", value=obs_share[j]) for j, t in enumerate(TG)]
if eq is not None:
    for nm, v in zip(["level", "response", "total", "level_share_of_error"], split_skill(eq[[f"eq_{t}" for t in TG]].to_numpy())):
        rows += [dict(scheme="group", repeat=0, model="Equilibrium", target=t, part=nm, value=v[j]) for j, t in enumerate(TG)]
# look-up of the training mean of the same series under random splitting (no operating condition, no learner)
from sklearn.model_selection import RepeatedKFold
sp = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=7).split(np.arange(len(d))))
for rep in range(3):
    P = np.zeros_like(Y)
    for tr, te in sp[rep * 5:(rep + 1) * 5]:
        for i in te:
            s = tr[G[tr] == G[i]]
            P[i] = Y[s].mean(0) if len(s) else Y[tr].mean(0)
    rows += [dict(scheme="random", repeat=rep, model="Series look-up", target=t, part="total", value=r2(Y[:, j], P[:, j])) for j, t in enumerate(TG)]
dec = pd.DataFrame(rows); dec.to_csv(RES / f"{TABLE}_decomp.csv", index=False)

# ---------------------------------------------------------------- part 2
rng = np.random.default_rng(27)
spl = group_splits(G, 5, 3, seed=7)
long, scores = [], {}
for ok, (tr, te) in enumerate(spl):
    tr, te = np.sort(tr), np.sort(te); rep = ok // 5
    zz = z[z.outer == ok]; P = np.full_like(Y, np.nan); P[zz.row.to_numpy()] = zz[[f"Stack|{t}" for t in TG]].to_numpy()
    v = vc[vc.outer == ok].set_index("target").loc[TG]; lam = (v.s2_within / v.s2_between).to_numpy()
    # raw outcome variance components (for the shrunken carry-over)
    e = Y[tr] - gmean(Y[tr], G[tr]); ng = len(np.unique(G[tr])); se = (e ** 2).sum(0) / (len(tr) - ng)
    gm = pd.DataFrame(Y[tr]).groupby(G[tr]).mean().to_numpy(); n_ = pd.Series(G[tr]).value_counts()
    sb = np.maximum(gm.var(0, ddof=1) - se * np.mean(1 / n_), 1e-3 * se); lamY = se / sb; mu = gm.mean(0)
    # within-series slopes
    X = OP[tr] - gmean(OP[tr], G[tr]); B_, *_ = np.linalg.lstsq(X, e, rcond=None)
    L = OP @ B_
    RL = Y[tr] - L[tr]; eL = RL - gmean(RL, G[tr]); seL = (eL ** 2).sum(0) / (len(tr) - ng - 3); gL = pd.DataFrame(RL).groupby(G[tr]).mean().to_numpy()
    sbL = np.maximum(gL.var(0, ddof=1) - seL * np.mean(1 / n_), 1e-3 * seL); lamL = seL / sbL; muL = gL.mean(0)
    base = {"stack": P, "linear": L}
    if eq is not None:
        base["equilibrium"] = eq[[f"eq_{t}" for t in TG]].to_numpy()
    for g in np.unique(G[te]):
        r = te[G[te] == g]; cs = np.unique(C[r])
        for q in range(NDRAW):
            cp = rng.permutation(cs)
            # interval scores: every series with at least k + 1 conditions
            for k in KS:
                if len(cs) < k + 1:
                    continue
                cal = np.array([rng.choice(r[C[r] == c]) for c in cp[:k]], int); ev = r[~np.isin(C[r], cp[:k])]
                if k == 0 and q > 0:
                    continue
                w = k / (k + lam); p = np.maximum(P[ev] + (w * (Y[cal] - P[cal]).mean(0) if k else 0), 0)
                scores.setdefault((rep, k), {}).setdefault(g, []).append(np.abs(np.log1p(p) - np.log1p(Y[ev])))
            if len(cs) < 4:
                continue
            cal3 = np.array([rng.choice(r[C[r] == c]) for c in cp[:3]]); ev = r[~np.isin(C[r], cp[:3])]
            for k in KS:
                c = cal3[:k]; out = {}
                if k == 0:
                    out["stack"] = P[ev]
                    if eq is not None:
                        out["equilibrium"] = base["equilibrium"][ev]
                    out["training mean"] = np.tile(mu, (len(ev), 1)); out["linear EB"] = muL + L[ev]
                else:
                    ob = Y[c].mean(0); out["carry-over"] = np.tile(ob, (len(ev), 1))
                    out["carry-over EB"] = np.tile(mu + k / (k + lamY) * (ob - mu), (len(ev), 1))
                    for nm in base:
                        if nm != "stack":
                            out[nm] = base[nm][ev] + (Y[c] - base[nm][c]).mean(0)
                    out["linear EB"] = L[ev] + muL + k / (k + lamL) * ((Y[c] - L[c]).mean(0) - muL)
                    rb = (Y[c] - P[c]).mean(0); out["stack naive"] = P[ev] + rb; out["stack EB"] = P[ev] + k / (k + lam) * rb
                for nm, p in out.items():
                    p = np.maximum(p, 0)
                    long.append(pd.DataFrame({"rule": nm, "k": k, "repeat": rep, "draw": q, "series": g, "row": ev,
                                              **{t: p[:, j].astype("float32") for j, t in enumerate(TG)}}))
L_ = pd.concat(long, ignore_index=True)
Yev = Y[L_.row.to_numpy()]
for j, t in enumerate(TG):
    L_[f"se_{t}"] = (L_[t].to_numpy() - Yev[:, j]) ** 2
    L_[f"y_{t}"] = Yev[:, j]
# sums per rule x k x repeat x draw x series let every pooled metric and its bootstrap be rebuilt
agg = L_.groupby(["rule", "k", "repeat", "draw", "series"]).agg(n=("row", "size"), **{f"sse_{t}": (f"se_{t}", "sum") for t in TG},
        **{f"sy_{t}": (f"y_{t}", "sum") for t in TG}).reset_index()
yy = L_.assign(**{f"y2_{t}": L_[f"y_{t}"] ** 2 for t in TG}).groupby(["rule", "k", "repeat", "draw", "series"])[[f"y2_{t}" for t in TG]].sum().reset_index(drop=True)
agg = pd.concat([agg, yy], axis=1)
RULES = list(agg.groupby(["rule", "k"]).groups)
S = np.sort(agg.series.unique()); six = {s: i for i, s in enumerate(S)}
nr, nd = agg.repeat.nunique(), agg.draw.nunique()
cub = {}
for key, a in agg.groupby(["rule", "k"]):
    M = np.zeros((nr, nd, len(S), 1 + 3 * len(TG)))
    M[a.repeat.to_numpy(), a.draw.to_numpy(), a.series.map(six).to_numpy()] = a[["n"] + [f"sse_{t}" for t in TG] + [f"sy_{t}" for t in TG] + [f"y2_{t}" for t in TG]].to_numpy()
    cub[key] = M


def pooled(M, w):
    s = np.tensordot(M, w, axes=([2], [0]))  # repeat x draw x stats
    q = len(TG); n = s[..., 0:1]; sst = s[..., 1 + 2 * q:] - s[..., 1 + q:1 + 2 * q] ** 2 / n
    return (1 - s[..., 1:1 + q] / sst).mean((0, 1)), np.sqrt(s[..., 1:1 + q] / n).mean((0, 1))


bs = np.random.default_rng(1); W = np.array([np.bincount(bs.integers(0, len(S), len(S)), minlength=len(S)) for _ in range(NB)], float)
one = np.ones(len(S)); summ, boot = [], {}
for key, M in cub.items():
    R, E = pooled(M, one); bR = np.array([pooled(M, w)[0] for w in W]); boot[key] = np.column_stack([bR, bR.mean(1)])
    R = np.append(R, R.mean()); lo, hi = np.percentile(boot[key], [2.5, 97.5], axis=0)
    summ += [dict(rule=key[0], k=key[1], target=t, r2=R[j], lo=lo[j], hi=hi[j], rmse=E[j] if j < len(TG) else np.nan) for j, t in enumerate(TG + ["mean"])]
summ = pd.DataFrame(summ); summ.to_csv(RES / f"{TABLE}_calib_summary.csv", index=False)
dif = []
pt = summ.set_index(["rule", "k", "target"]).r2
for k in KS[1:]:
    for a, b in [("stack EB", "carry-over"), ("stack EB", "carry-over EB"), ("stack EB", "linear"), ("stack EB", "linear EB"), ("stack EB", "equilibrium"), ("stack EB", "stack naive"), ("stack EB", "stack")]:
        kb = 0 if b == "stack" else k
        if (b, kb) not in boot:
            continue
        D = boot[(a, k)] - boot[(b, kb)]
        for j, t in enumerate(TG + ["mean"]):
            dif.append(dict(a=a, b=b, k=k, target=t, diff=pt[a, k, t] - pt[b, kb, t], lo=np.percentile(D[:, j], 2.5), hi=np.percentile(D[:, j], 97.5), p_gt0=(D[:, j] > 0).mean()))
dif = pd.DataFrame(dif); dif.to_csv(RES / f"{TABLE}_calib_diff.csv", index=False)
# per-series standardised RMSE
sd = Y.std(0, ddof=1)
ser = agg.copy()
for j, t in enumerate(TG):
    ser[t] = np.sqrt(ser[f"sse_{t}"] / ser.n) / sd[j]
ser["mean"] = ser[TG].mean(1)
ser.groupby(["rule", "k", "series"])[TG + ["mean"]].mean().reset_index().to_csv(RES / f"{TABLE}_calib_series.csv", index=False)

# ---------------------------------------------------------------- part 3
iv = []
eb = L_[((L_.rule == "stack EB") & (L_.k > 0)) | ((L_.rule == "stack") & (L_.k == 0))]
for (rep, k, g), x in eb.groupby(["repeat", "k", "series"]):
    s = np.vstack([np.vstack(v) for h, v in scores[(rep, k)].items() if h != g]); n = len(s)
    q = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), axis=0, method="higher")
    for j, t in enumerate(TG):
        lp = np.log1p(x[t].to_numpy(float)); lo, hi = np.maximum(np.expm1(lp - q[j]), 0), np.expm1(lp + q[j]); y = x[f"y_{t}"].to_numpy()
        iv.append(dict(repeat=rep, k=k, series=g, target=t, n=len(x), coverage=((y >= lo) & (y <= hi)).mean(), width=np.median(hi - lo) / Y[:, j].mean(), q=q[j], n_series=len(scores[(rep, k)]) - 1))
iv = pd.DataFrame(iv); iv.to_csv(RES / f"{TABLE}_interval.csv", index=False)

pd.set_option("display.width", 220)
print(TABLE, "evaluation series", len(S))
print(dec.groupby(["scheme", "model", "part", "target"]).value.mean().unstack().assign(mean=lambda x: x.mean(1)).loc[lambda x: x.index.get_level_values(1).isin(["Stack", "Equilibrium", "Series look-up", "-", "ExtraTrees", "CatBoost", "XGBoost"])].round(3).to_string())
print(summ.pivot_table(index=["k", "rule"], columns="target", values="r2")[TG + ["mean"]].round(3).to_string())
print(dif[dif.target == "mean"].round(3).to_string())
print(iv.assign(c=iv.coverage * iv.n).groupby(["k", "target"]).agg(c=("c", "sum"), n=("n", "sum"), cs=("coverage", "mean"), w=("width", "mean")).assign(cov=lambda x: x.c / x.n)[["cov", "cs", "w"]].unstack().round(3).to_string())
