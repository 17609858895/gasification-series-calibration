"""Which run should be the calibration run?  Every condition of every evaluation series serves once as the single
calibration run; the squared error on the other conditions is related to its distance from the centre of the series'
operating window.  Out-of-series predictions of the super learner, univariate EB weight.
Writes results/calibration_point.csv, results/calibration_point_summary.csv"""
import numpy as np, pandas as pd
from common import GAS, RES, load_syngas
d = load_syngas(admissible=True); Y, G, C = d[GAS].to_numpy(float), d.feed_id.to_numpy(), d.cond_id.to_numpy(); sd = Y.std(0, ddof=1)
OP = d[["T", "SB", "ER"]].to_numpy(float) / np.array([100, .5, .1])
z = pd.read_csv(RES / "final_zeroshot_oof_group.csv"); vc = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'"); rec = []
for rep, x in z.groupby("repeat"):
    P = np.zeros_like(Y); O = np.zeros(len(Y), int); P[x.row.to_numpy()] = x[[f"Stack|{t}" for t in GAS]].to_numpy(); O[x.row.to_numpy()] = x.outer.to_numpy()
    for g in np.unique(G):
        r = np.where(G == g)[0]; cs = np.unique(C[r])
        if len(cs) < 4: continue
        v = vc[vc.outer == O[r[0]]].set_index("target").loc[GAS]; w = 1 / (1 + (v.s2_within / v.s2_between).to_numpy())
        oc = np.array([OP[r[C[r] == c][0]] for c in cs]); u = (oc - oc.mean(0)); dist = np.sqrt((u ** 2).sum(1)); dist = dist / dist.max()
        for c, q in zip(cs, dist):
            a, ev = r[C[r] == c], r[C[r] != c]; ex = []
            for i in a:  # each replicate as the calibration run
                p = np.maximum(P[ev] + w * (Y[i] - P[i]), 0); ex.append((((p - Y[ev]) / sd) ** 2).mean(0))
            ex = np.mean(ex, 0); e0 = (((P[ev] - Y[ev]) / sd) ** 2).mean(0)
            rec.append(dict(repeat=rep, series=g, cond=c, dist=q, T=d["T"][a[0]], SB=d.SB[a[0]], ER=d.ER[a[0]], nmse=ex.mean(), nmse0=e0.mean(), **{f"nmse_{t}": ex[j] for j, t in enumerate(GAS)}))
o = pd.DataFrame(rec); o.to_csv(RES / "calibration_point.csv", index=False)
m = o.groupby(["series", "cond"])[["dist", "nmse", "nmse0"]].mean().reset_index(); m["third"] = pd.cut(m.dist, [-.01, 1 / 3, 2 / 3, 1.0], labels=["inner", "middle", "outer"]); m["rmse"] = np.sqrt(m.nmse); m["rmse0"] = np.sqrt(m.nmse0)
S = m.series.unique(); rng = np.random.default_rng(5); near = m.loc[m.groupby("series").dist.idxmin()].set_index("series"); far = m.loc[m.groupby("series").dist.idxmax()].set_index("series"); avg = m.groupby("series")[["nmse", "nmse0"]].mean(); best = m.groupby("series").nmse.min(); worst = m.groupby("series").nmse.max()
f = lambda s: [np.sqrt(near.nmse[s].mean()), np.sqrt(avg.nmse[s].mean()), np.sqrt(far.nmse[s].mean()), np.sqrt(best[s].mean()), np.sqrt(worst[s].mean()), np.sqrt(avg.nmse0[s].mean())]
b = np.array([f(rng.choice(S, len(S))) for _ in range(2000)]); q = np.percentile(b, [2.5, 97.5], axis=0); D = b[:, 2] - b[:, 0]
out = pd.DataFrame(dict(choice=["most central run", "average run", "most extreme run", "best run (hindsight)", "worst run (hindsight)", "no calibration"], nrmse=f(S), lo=q[0], hi=q[1])); out.to_csv(RES / "calibration_point_summary.csv", index=False)
print(out.round(3).to_string()); print("extreme - central", round(f(S)[2] - f(S)[0], 3), np.percentile(D, [2.5, 97.5]).round(3), "central better in", int((near.nmse < far.nmse).sum()), "of", len(S)); print("within-series Spearman dist vs nmse", m.groupby("series").apply(lambda x: x.dist.corr(x.nmse, "spearman")).describe().round(2).to_dict())
print("calibration worse than none: share of (series, run)", (m.nmse > m.nmse0).mean().round(3), "series with average worse", int((avg.nmse > avg.nmse0).sum()))
