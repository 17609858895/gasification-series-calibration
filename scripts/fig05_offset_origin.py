"""Fig. 5  Where the offset comes from.  a nested variance components of the frozen learner's residual, with and without one study; b the learner trained
on the main compilation or retrained on independent studies; c number of training series; d recorded reactor descriptors
added as inputs; e one plastic in three bed materials; f offset transferred between feedstocks of one study."""
import sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import GAS, RES, load_syngas
from ext_data import load_ascher
from figstyle import *
FOLDER = "Fig05_offset_origin"
def panel_a(ax):
    a = pd.read_csv(RES / "ext_nested.csv").query("what == 'frozen residual'").set_index("target").loc[GAS]; w = pd.read_csv(RES / "ext_nested_without_study.csv").set_index("target").loc[GAS]
    for n, o in ((a, -.21), (w, .21)):  # left, all studies; right, without the study of plastic waste in three beds
        b = np.zeros(4)
        for k, l, c in (("study", "Study", PAL[4]), ("feed", "Feedstock within study", PAL[7]), ("run", "Run", "white")):
            v = n[k].to_numpy() * 100; ax.bar(np.arange(4) + o, v, .38, bottom=b, color=c, ec=INK, lw=1, label=l if o < 0 else None); [ax.text(i + o, b[i] + v[i] / 2, f"{v[i]:.0f}", ha="center", va="center", fontsize=TXT - 2, fontweight="bold", color=INK) for i in range(4) if v[i] > 9]; b += v
    ax.set_xticks(range(4)); ax.set_xticklabels([GAS_LABEL[g] for g in GAS]); ax.set_ylim(0, 142); finish(ax, None, "Share of residual variance (%)", x=False); ax.set_yticks([0, 25, 50, 75, 100]); finish(ax, x=False, y=False); ax.legend(loc="upper left", fontsize=LEG - .5, handlelength=1.1, labelspacing=.2, borderaxespad=0)
def panel_b(ax):
    r = pd.read_csv(RES / "ext_descriptor_test.csv").query("target == 'mean'")
    for i, p in enumerate(("total", "level", "response")):
        for f, o, c, l in (("nine", -.2, PAL[3], "Nine inputs"), ("reactor", .2, PAL[6], "Nine inputs + reactor descriptors")): q = r[(r.part == p) & (r.features == f)].iloc[0]; ax.bar(i + o, q.value, .38, color=c, ec=INK, lw=1, label=l if i == 0 else None); ax.plot([i + o] * 2, [q.lo, q.hi], color=INK, lw=1.2)
    ax.axhline(0, color=INK, lw=.9); ax.set_xticks(range(3)); ax.set_xticklabels(["Total", "Level", "Response"]); ax.set_ylim(-.12, .66); finish(ax, None, "Mean R$^2$, studies withheld", x=False); ax.legend(loc="upper left", fontsize=LEG - .5, handlelength=1.1, labelspacing=.2, borderaxespad=0)
def panel_c(ax):
    c = pd.read_csv(RES / "ext_crossfeed.csv").groupby("study").mean(); vy = Y.var(0, ddof=1); M = np.array([[np.sqrt(np.mean([h[f"{a}_{t}"] / vy[j] for j, t in enumerate(GAS)])) for a in ("zero", "cross", "own")] for _, h in c.iterrows()]); bed = (e.groupby("study_id").catalyst.max().loc[c.index] > 0).to_numpy()  # studies with a catalytic bed in some of the runs
    for m, z in zip(M, bed): ax.plot(range(3), m, color=PAL[0] if z else PAL[7], lw=1.3, ls="--" if z else "-", marker="s" if z else "o", ms=4.5, mec=INK, mew=.5)
    a = np.sqrt((M ** 2).mean(0))
    for q, col, mk, ls, lab in ((M[~bed], PAL[4], "o", "-", "No catalyst (5 studies)"), (M[bed], PAL[0], "s", "--", "Catalyst in some runs (2)")): ax.plot(range(3), np.sqrt((q ** 2).mean(0)), color=col, lw=2.8, ls=ls, marker=mk, ms=8, mec=INK, mew=.9, label=lab)
    ax.set_xticks(range(3)); ax.set_xticklabels(["None", "Other\nfeedstock", "Same\nfeedstock"]); ax.set_xlim(-.2, 2.2); ax.set_ylim(0, M.max() * 1.22); finish(ax, "Source of the calibration run", "Standardised RMSE", x=False); ax.legend(loc="upper right", fontsize=LEG - .5, borderaxespad=0); return a.round(3), M.round(2)
def panel_d(ax):
    l = pd.read_csv(RES / "learning_curve.csv")
    for r, c, m, n in (("no calibration", SEM["loso"], "s", "No calibration"), ("one calibration run", SEM["calibrated"], "o", "One calibration run")): x = l[l.rule == r]; ax.fill_between(x.m, x.lo, x.hi, color=c, alpha=.22, lw=0); ax.plot(x.m, x.nrmse, color=c, lw=2.3, marker=m, ms=7, mec=INK, mew=.8, label=n)
    ax.set_xticks([6, 11, 16, 21, 26, 31]); ax.set_ylim(0, 1.62); finish(ax, "Training series", "Standardised RMSE", x=False); ax.legend(loc="upper right", fontsize=LEG - .5, borderaxespad=0)
e = load_ascher(); e = e[~e.study.str.startswith(("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"))].reset_index(drop=True); Y = e[GAS].to_numpy(float)
def panel_e(ax):
    x = e[e.feed_id == e.feed_id[e.study.str.startswith("Arena, Waste")].iloc[0]].copy(); x["p"] = pd.read_csv(RES / "ext_frozen_pred.csv").loc[x.index, "Stack|H2"]; x["b"] = x.bed_material.map({"silica": 0, "olivine": 1, "dolomite": 2}); x = x.sort_values(["b", "ER"]); q = np.arange(len(x)) + x.b.to_numpy() * .5; ax.bar(q, x.H2, .74, color=[[PAL[3], PAL[6], PAL[0]][b] for b in x.b], ec=INK, lw=1); ax.scatter(q, x.p, marker="_", s=330, color=INK, lw=2, zorder=4); ax.set_xticks(q); ax.set_xticklabels([f"{v:.2f}" for v in x.ER]); ax.set_ylim(0, 74)
    for b, n in enumerate(("Silica", "Olivine", "Dolomite")): m = x.b.to_numpy() == b; ax.text(q[m].mean(), x.H2[m].max() + 1.5, n, ha="center", fontsize=TXT, fontweight="bold", color=INK)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=INK, lw=2, label="Predicted, no calibration")], loc="upper left", fontsize=LEG - .5, borderaxespad=0, handlelength=1.2); finish(ax, "ER of the run", "H$_2$ yield (mol/kg)", x=False); return x[["bed_material", "T", "ER", "H2", "p"]].round(2)
def panel_g(ax):
    r = pd.read_csv(RES / "retraining_test.csv")
    for m, c, k, l in (("frozen", SEM["loso"], "s", "Trained on the main compilation"), ("retrained", PAL[3], "o", "Trained on independent studies")): x = r[r.model == m].sort_values("k"); o = -.05 if m == "frozen" else .05; ax.plot(x.k + o, x["mean"], color=c, lw=2.3, marker=k, ms=7, mec=INK, mew=.8, label=l, zorder=3); ax.vlines(x.k + o, x.lo, x.hi, color=INK, lw=1.1, zorder=2)
    ax.axhline(0, color=INK, lw=.9); ax.set_xticks(range(4)); ax.set_ylim(-1.15, 1.25); finish(ax, "Calibration runs, k", "Mean R$^2$ of four gases", x=False); ax.legend(loc="upper left", fontsize=LEG - .8, borderaxespad=0, labelspacing=.25, handlelength=1.6)
def build():
    fig = plt.figure(figsize=(11, 6.9)); gs = fig.add_gridspec(2, 3, hspace=.42, wspace=.32); A = {}
    for i, (k, f) in enumerate(dict(a=panel_a, b=panel_g, c=panel_d, d=panel_b, e=panel_e, f=panel_c).items()): A[k] = fig.add_subplot(gs[i // 3, i % 3]); r = f(A[k]); print(k, r)
    letters(fig, A, [["a", "b", "c"], ["d", "e", "f"]]); return fig
if __name__ == "__main__":
    save(build(), FOLDER)
    if "sub" in sys.argv: [standalone(FOLDER, k, f, (4.2, 3.5)) for k, f in dict(a=panel_a, b=panel_g, c=panel_d, d=panel_b, e=panel_e, f=panel_c).items()]
