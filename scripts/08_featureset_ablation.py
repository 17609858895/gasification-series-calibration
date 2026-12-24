"""Feature-set ablation of the calibrate-once pipeline: raw vs phys vs phys_eq.

Reads results/final_fewshot_metrics.csv (raw, main run) and results/final_{phys,phys_eq}_fewshot_metrics.csv
(06_final_pipeline.py with FEATSET=phys|phys_eq, SCHEMES=group).  The three runs share outer splits, test series and
calibration draws (seeded identically), so differences are paired over the 3 outer repeats x 10 draws.
Outputs: results/ablation_featureset_summary.csv, results/ablation_featureset_paired.csv,
         results/ablation_featureset_vs_raw.csv (Stack + univariate EB, contrasts against the main raw set,
         mean over gases and per gas; Fig. 2d, e)
"""
import numpy as np
import pandas as pd

from common import GAS, RES

SETS = {"raw": "final_", "phys": "final_phys_", "phys_eq": "final_phys_eq_"}  # raw = main pipeline
KEY = ["model", "how", "k", "repeat", "rep", "target"]

# 1) check that evaluation rows are identical across runs
ev = {}
for f, pfx in SETS.items():
    p = pd.read_csv(RES / f"{pfx}fewshot_preds.csv", usecols=["outer", "group", "rep", "model", "how", "k", "row"])
    p = p[(p.model == "Stack") & (p.how == "EB-multi") & (p.k == 1)]
    ev[f] = set(map(tuple, p[["outer", "group", "rep", "row"]].to_numpy()))
same = all(ev[f] == ev["phys_eq"] for f in SETS)
print("identical evaluation rows across feature sets:", same, {f: len(v) for f, v in ev.items()})

# 2) few-shot R2 per feature set (mean over gases, then over repeats x draws)
met = pd.concat([pd.read_csv(RES / f"{pfx}fewshot_metrics.csv").assign(feat=f) for f, pfx in SETS.items()])
per = met.groupby(["feat", "model", "how", "k", "repeat", "rep"]).r2.mean().reset_index()  # mean over 4 gases
summ = per.groupby(["model", "how", "k", "feat"]).r2.mean().unstack("feat")[list(SETS)]
pd.set_option("display.width", 200)
print("\n=== mean R2 over 4 gases (held-out series, condition-disjoint rows) ===")
print(summ.round(3).to_string())
summ.reset_index().to_csv(RES / "ablation_featureset_summary.csv", index=False)

# 3) paired differences vs phys_eq with bootstrap CI over the 30 (repeat, draw) pairs
rng = np.random.default_rng(0)
rows = []
wide = per.pivot_table(index=["model", "how", "k", "repeat", "rep"], columns="feat", values="r2")
for (m, how, k), g in wide.groupby(level=["model", "how", "k"]):
    for f in ["raw", "phys"]:
        dlt = (g[f] - g["phys_eq"]).to_numpy()
        bs = [rng.choice(dlt, len(dlt)).mean() for _ in range(4000)]
        rows.append(dict(model=m, how=how, k=k, contrast=f"{f} - phys_eq", mean=dlt.mean(),
                         lo=np.quantile(bs, 0.025), hi=np.quantile(bs, 0.975), n=len(dlt),
                         win_share=float((dlt > 0).mean())))
pr = pd.DataFrame(rows)
pr.to_csv(RES / "ablation_featureset_paired.csv", index=False)
print("\n=== paired difference in mean R2 (bootstrap 95% CI over repeat x draw) ===")
print(pr.round(3).to_string(index=False))

# 4) per-gas view for the headline method
g = met[(met.model == "Stack") & (met.how.isin(["EB-uni", "EB-multi"]))]
print("\n=== Stack, per gas ===")
print(g.groupby(["how", "k", "target", "feat"]).r2.mean().unstack("feat")[list(SETS)].round(3).to_string())

# 5) zero-shot pooled LOSO R2 per feature set
z = pd.concat([pd.read_csv(RES / f"{pfx}zeroshot_pooled_group.csv").assign(feat=f) for f, pfx in SETS.items()])
zs = z.groupby(["model", "feat"]).r2.mean().unstack("feat")[list(SETS)]
print("\n=== zero-shot pooled LOSO R2 (mean over gases and repeats) ===")
print(zs.round(3).to_string())

# 6) contrasts against the main (raw) feature set, Stack + univariate EB, mean and per gas
gm = met[(met.model == "Stack") & (met.how == "EB-uni")]
gw = pd.concat([gm.groupby(["feat", "k", "repeat", "rep"]).r2.mean().reset_index().assign(target="mean"),
                gm[["feat", "k", "repeat", "rep", "target", "r2"]]])
gw = gw.pivot_table(index=["target", "k", "repeat", "rep"], columns="feat", values="r2")
rng = np.random.default_rng(1)
rows = []
for (t, k), g in gw.groupby(level=["target", "k"]):
    for f in ["phys", "phys_eq"]:
        dlt = (g[f] - g["raw"]).to_numpy()
        bs = [rng.choice(dlt, len(dlt)).mean() for _ in range(4000)]
        rows.append(dict(target=t, k=k, contrast=f"{f} - raw", mean=dlt.mean(), lo=np.quantile(bs, 0.025),
                         hi=np.quantile(bs, 0.975), n=len(dlt), win_share=float((dlt > 0).mean())))
vr = pd.DataFrame(rows)
vr.to_csv(RES / "ablation_featureset_vs_raw.csv", index=False)
print("\n=== Stack + EB-uni, difference to raw (bootstrap 95% CI) ===")
print(vr.round(3).to_string(index=False))
