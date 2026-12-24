"""Fig. 4  The super learner trained on the main compilation, applied without refitting to 22 series of 16 studies.  a R2
against k; b share of the error; c paired differences; d R2 by gas; e error per study; f predicted against measured."""
import sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import GAS, RES
from ext_data import load_ascher
from figstyle import *
FOLDER = "Fig04_independent_compilation"; S = pd.read_csv(RES / "ext_calib_summary.csv"); Q = pd.read_csv(RES / "ext_calib_diff.csv"); D = pd.read_csv(RES / "ext_decomp.csv").query("model == 'stack'").set_index("target"); I = pd.read_csv(RES / "ext_interval.csv")
RULES = [("frozen learner", "frozen learner", "Super learner, shrunk offset", SEM["calibrated"], "o"), ("linear EB", "linear EB", "Linear model, shrunk offset", SEM["linear"], "s"), ("carry-over EB", None, "Carry-over, shrunk", SEM["carry"], "D")]
def panel_a(ax):
    for r, z, l, c, m in RULES:
        x = S[(S.rule == r) & (S.k > 0) | (S.rule == z) & (S.k == 0)].sort_values("k"); ax.plot(x.k, x["mean"], color=c, lw=2.3, marker=m, ms=7, mec=INK, mew=.8, label=l, zorder=3)
        if r == "frozen learner": ax.fill_between(x.k, x.lo, x.hi, color=c, alpha=.18, lw=0)
    ax.axhline(0, color=INK, lw=.9); ax.set_xticks(range(4)); ax.set_xlim(-.12, 3.12); ax.set_ylim(-1.1, .85); finish(ax, "Calibration runs, k", "Mean R$^2$ of four gases", x=False); ax.legend(loc="lower right", fontsize=LEG - .6, labelspacing=.25, borderaxespad=0)
CMP = [("carry-over", "Carry-over"), ("carry-over EB", "Carry-over,\nshrunk"), ("linear", "Linear model,\nfull offset"), ("linear EB", "Linear model,\nshrunk offset"), ("learner full offset", "Super learner,\nfull offset")]
def panel_b(ax):
    for i, (b, l) in enumerate(CMP):
        for k, m, o, c in ((1, "o", -.24, PAL[4]), (2, "s", 0, PAL[7]), (3, "D", .24, PAL[5])): q = Q[(Q.b == f"{b} (k={k})") & (Q.k == k)].iloc[0]; ax.plot([q.lo, q.hi], [i + o] * 2, color=INK, lw=1.2, zorder=2); ax.scatter([q["diff"]], [i + o], s=46, marker=m, color=c, edgecolor=INK, lw=.8, zorder=3, label=f"k = {k}" if i == 0 else None)
    ax.axvline(0, color=INK, lw=.9, ls=(0, (4, 3))); ax.set_yticks(range(len(CMP))); ax.set_yticklabels([l for _, l in CMP]); ax.set_ylim(len(CMP) - .5, -.5); finish(ax, "Gain in mean R$^2$", y=False, n=4); ax.legend(loc="lower right", fontsize=LEG - .3, handletextpad=.1, borderaxespad=0)
def panel_c(ax):
    x = np.arange(4); l = D.level_share[GAS].to_numpy() * 100; ax.bar(x, l, .62, color=SEM["loso"], ec=INK, lw=1, label="Level error"); ax.bar(x, 100 - l, .62, bottom=l, color="white", ec=INK, lw=1, hatch="////", label="Response error")
    for i in range(4): ax.text(i, l[i] / 2, f"{l[i]:.0f}%", ha="center", va="center", fontsize=TXT, fontweight="bold", color=INK)
    ax.set_xticks(x); ax.set_xticklabels([GAS_LABEL[g] for g in GAS]); ax.set_ylim(0, 128); finish(ax, None, "Share of squared error (%)", x=False); ax.set_yticks([0, 25, 50, 75, 100]); finish(ax, x=False, y=False); ax.legend(loc="upper left", ncol=2, fontsize=LEG - .8, handlelength=1.1, columnspacing=.9, handletextpad=.4, borderaxespad=0)
e = load_ascher(); e = e[~e.study.str.startswith(("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"))].reset_index(drop=True); P = pd.read_csv(RES / "ext_frozen_pred.csv")[[f"Stack|{t}" for t in GAS]].to_numpy(); Y = e[GAS].to_numpy(float)
v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'").groupby("target")[["s2_within", "s2_between"]].mean().loc[GAS]; W = 1 / (1 + (v.s2_within / v.s2_between).to_numpy())
def pairs(k):
    """Centre-most run of each series as the calibration run; it is left out of the plotted points."""
    a, b = [], []
    for g, r in e.groupby("feed_id").indices.items():
        if e.cond_id.iloc[r].nunique() < 4: continue
        u = e[["T", "SB", "ER"]].to_numpy(float)[r] / np.array([100, .5, .1]); c = r[np.argmin(((u - u.mean(0)) ** 2).sum(1))]; t = r[r != c]; a.append(Y[t]); b.append(np.maximum(P[t] + (W * (Y[c] - P[c]) if k else 0), 0))
    return np.vstack(a), np.vstack(b)
def panel_d(ax, t, k):
    a, b = pairs(k); j = GAS.index(t); hi = max(pairs(0)[1][:, j].max(), a[:, j].max(), b[:, j].max()) * 1.16; ax.plot([0, hi], [0, hi], color=INK, lw=1, ls=(0, (4, 3)), zorder=1); ax.scatter(a[:, j], b[:, j], s=22, color=SEM["calibrated" if k else "loso"], edgecolor=INK, lw=.5, zorder=3); ax.set_xlim(0, hi); ax.set_ylim(0, hi); finish(ax, "Measured (mol/kg)", "Predicted (mol/kg)", n=4); ax.set_yticks([q for q in ax.get_xticks() if q <= hi]); ax.set_xticks(ax.get_yticks()); finish(ax, x=False, y=False); ax.text(.05, .97, f"{GAS_LABEL[t]}, k = {k}", transform=ax.transAxes, ha="left", va="top", fontsize=TXT + .3, fontweight="bold", color=INK); return 1 - ((a[:, j] - b[:, j]) ** 2).sum() / ((a[:, j] - a[:, j].mean()) ** 2).sum()
def panel_e(ax):
    s = pd.read_csv(RES / "ext_calib_series.csv").query("rule == 'frozen learner'"); sd = Y.var(0, ddof=1); s["n"] = np.sqrt(sum(s[f"se_{t}"] / sd[j] for j, t in enumerate(GAS)) / 4); p = s.groupby(["study", "k"]).n.mean().unstack(); [ax.plot(p.columns, r, color=PAL[7], lw=1.1, marker="o", ms=3.8, mec=INK, mew=.4, zorder=2) for _, r in p.iterrows()]; ax.plot(p.columns, p.median(), color=PAL[4], lw=2.8, marker="o", ms=8, mec=INK, mew=.9, zorder=4, label=f"Median of {len(p)} studies"); ax.set_xticks(range(4)); ax.set_ylim(0, None); finish(ax, "Calibration runs, k", "Standardised RMSE", x=False); ax.legend(loc="upper right", fontsize=LEG - .3, borderaxespad=0); return p.round(2)
def panel_f(ax):
    x = S[S.rule == "frozen learner"].sort_values("k")
    for t in GAS: ax.plot(x.k, x[t], color=GAS_COL[t], lw=2.1, marker="o", ms=6.5, mec=INK, mew=.8, label=GAS_LABEL[t])
    ax.axhline(0, color=INK, lw=.9); ax.set_xticks(range(4)); ax.set_xlim(-.15, 3.15); ax.set_ylim(-1.2, 1.0); finish(ax, "Calibration runs, k", "R$^2$", x=False); ax.legend(fontsize=LEG - .3, ncol=2, loc="lower right", handlelength=1.4, columnspacing=.8, labelspacing=.25, borderaxespad=0)
def build():
    fig = plt.figure(figsize=(11, 10.6)); gs = fig.add_gridspec(3, 1, height_ratios=[1.1, 1.0, .92], hspace=.40); t = gs[0].subgridspec(1, 2, width_ratios=[1.15, 1], wspace=.24); m = gs[1].subgridspec(1, 3, width_ratios=[.95, 1.05, 1.0], wspace=.30); b = gs[2].subgridspec(1, 4, wspace=.40); A = {}
    A["a"] = fig.add_subplot(t[0]); panel_a(A["a"]); A["b"] = fig.add_subplot(t[1]); panel_c(A["b"]); A["c"] = fig.add_subplot(m[0]); panel_b(A["c"]); A["d"] = fig.add_subplot(m[1]); panel_f(A["d"]); A["e"] = fig.add_subplot(m[2]); print(panel_e(A["e"]).to_string())
    p = A["c"].get_position(); A["c"].set_position([p.x0 + .115, p.y0, p.width - .055, p.height]); [A[k].set_position([A[k].get_position().x0 + d, A[k].get_position().y0, A[k].get_position().width - .035, A[k].get_position().height]) for k, d in (("d", .055), ("e", .030))]
    for i, (g, k) in enumerate((("H2", 0), ("H2", 1), ("CO", 0), ("CO", 1))): ax = fig.add_subplot(b[i]); print(g, k, "R2 shown", round(panel_d(ax, g, k), 2)); A["f" if i == 0 else f"f{i}"] = ax; ax.set_ylabel(ax.get_ylabel() if i == 0 else "", fontweight="bold")
    letters(fig, A, [["a", "b"], ["c", "d", "e"], ["f"]]); return fig
if __name__ == "__main__":
    save(build(), FOLDER)
    if "sub" in sys.argv:
        for n, f, s, k in [("a", panel_a, (5, 4), {}), ("b", panel_c, (4, 3.4), {}), ("c", panel_b, (6.2, 3.8), {}), ("d", panel_f, (4, 3.4), {}), ("e", panel_e, (4, 3.4), {})] + [(f"f_{g}_k{k}", panel_d, (3.4, 3.2), dict(t=g, k=k)) for g in ("H2", "CO") for k in (0, 1)]: standalone(FOLDER, n, f, s, **k)
