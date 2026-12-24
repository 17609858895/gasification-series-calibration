"""When does empirical-Bayes shrinkage beat the naive offset?  Observed vs BLUP-predicted gain.

For a new series with offset b ~ (0, s2_b) and k calibration runs with within-series noise s2_e, the naive offset
(mean calibration residual) gives prediction MSE s2_e (1 + 1/k); the BLUP/EB offset with weight
w_k = k / (k + s2_e/s2_b) gives s2_e (1 + w_k/k).  Hence the expected MSE reduction is (1 - w_k)/(k + 1).
Variance components are the Stack's inner leave-series-out estimates (mean over outer folds).
Reads results/{final,phase}_{varcomp,fewshot_metrics}.csv; writes results/eb_gain_vs_icc.csv.
"""
import numpy as np
import pandas as pd

from common import GAS, PHASE, RES

out = []
for pre, targets in [("final", GAS), ("phase", PHASE)]:
    v = pd.read_csv(RES / f"{pre}_varcomp.csv").query("model == 'Stack'")
    v = v.groupby("target")[["s2_between", "s2_within"]].mean()
    icc = v.s2_between / (v.s2_between + v.s2_within)
    m = pd.read_csv(RES / f"{pre}_fewshot_metrics.csv").query("model == 'Stack'")
    for k in [1, 2, 3]:
        for t in targets:
            a = m[(m.how == "EB-uni") & (m.k == k) & (m.target == t)]
            b = m[(m.how == "naive") & (m.k == k) & (m.target == t)]
            j = a.merge(b, on=["repeat", "rep", "target"], suffixes=("_eb", "_nv"))
            lam = (1 - icc[t]) / icc[t]
            w = k / (k + lam)
            out.append(dict(set=pre, target=t, k=k, icc=icc[t], w=w, pred=(1 - w) / (k + 1),
                            mse_red=1 - (j.rmse_eb ** 2).mean() / (j.rmse_nv ** 2).mean(),
                            dR2=(j.r2_eb - j.r2_nv).mean(), n=len(j)))
o = pd.DataFrame(out)
o.to_csv(RES / "eb_gain_vs_icc.csv", index=False)
pd.set_option("display.width", 200)
print(o.round(3).to_string(index=False))
print("Pearson r(pred, observed) =", round(np.corrcoef(o.pred, o.mse_red)[0, 1], 3),
      "| MAE =", round((o.pred - o.mse_red).abs().mean(), 3))
for k in [1, 2, 3]:
    s = o[o.k == k]
    print(f"k={k}: Spearman(1-ICC, observed) = {s[['icc', 'mse_red']].corr('spearman').iloc[0, 1] * -1:.2f}")
