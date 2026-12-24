"""Fig. 3  Calibration runs in withheld series of the main compilation.  a R2 against k for each rule; b R2 by gas; c paired
differences; d position of the calibration run; e error without calibration and with every possible calibration run."""
import sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import GAS, RES
from figstyle import *
FOLDER = "Fig03_calibration_runs"; S = pd.read_csv(RES / "syngas_calib_summary.csv"); Q = pd.read_csv(RES / "syngas_calib_diff.csv"); I = pd.read_csv(RES / "syngas_interval.csv")
RULES = [("stack EB", "stack", "Super learner, shrunk offset", SEM["calibrated"], "o", "-"), ("stack naive", None, "Super learner, full offset", PAL[7], "v", (0, (4, 1.5))), ("linear EB", "linear EB", "Linear model, shrunk offset", SEM["linear"], "s", "-"), ("carry-over EB", None, "Carry-over, shrunk", SEM["carry"], "D", "-"), ("equilibrium", None, "Gibbs equilibrium, full offset", SEM["equilibrium"], "^", "-")]
def curve(rule, zero, t):
    x = S[(S.target == t) & ((S.rule == rule) & (S.k > 0) | (S.rule == zero) & (S.k == 0))].sort_values("k"); return x
def panel_a(ax):
    for r, z, l, c, m, ls in RULES:
        x = curve(r, z, "mean"); ax.plot(x.k, x.r2, color=c, ls=ls, lw=2.3, marker=m, ms=7, mec=INK, mew=.8, label=l, zorder=3)
        if r in ("stack EB",): ax.fill_between(x.k, x.lo, x.hi, color=c, alpha=.18, lw=0)
    ax.axhline(0, color=INK, lw=.9); ax.set_xticks(range(4)); ax.set_xlim(-.12, 3.12); ax.set_ylim(-1.05, 1.0); finish(ax, "Calibration runs, k", "Mean R$^2$ of four gases", x=False); ax.legend(loc="lower right", fontsize=LEG - .8, labelspacing=.25, borderaxespad=0, handlelength=2)
CMP = [("carry-over", "Carry-over"), ("carry-over EB", "Carry-over,\nshrunk"), ("linear", "Linear model,\nfull offset"), ("linear EB", "Linear model,\nshrunk offset"), ("stack naive", "Super learner,\nfull offset")]
def panel_b(ax):
    for i, (b, l) in enumerate(CMP):
        for k, m, o, c in ((1, "o", -.24, PAL[4]), (2, "s", 0, PAL[7]), (3, "D", .24, PAL[5])):
            q = Q[(Q.a == "stack EB") & (Q.b == b) & (Q.k == k) & (Q.target == "mean")].iloc[0]; ax.plot([q.lo, q.hi], [i + o] * 2, color=INK, lw=1.2, zorder=2); ax.scatter([q["diff"]], [i + o], s=46, marker=m, color=c, edgecolor=INK, lw=.8, zorder=3, label=f"k = {k}" if i == 0 else None)
    ax.axvline(0, color=INK, lw=.9, ls=(0, (4, 3))); ax.set_yticks(range(len(CMP))); ax.set_yticklabels([l for _, l in CMP]); ax.set_ylim(len(CMP) - .5, -.5); finish(ax, "Gain in mean R$^2$", y=False, n=4); ax.legend(loc="lower right", fontsize=LEG - .3, handletextpad=.1, borderaxespad=0)
def panel_c(ax, t, leg=False):
    for r, z, l, c, m, ls in (RULES[0], RULES[2], RULES[3]):
        x = curve(r, z, t); ax.plot(x.k, x.r2, color=c, ls=ls, lw=2.1, marker=m, ms=6, mec=INK, mew=.8, label=l)
    ax.axhline(0, color=INK, lw=.9); ax.set_xticks(range(4)); ax.set_ylim(-.8, 1.0); ax.set_xlim(-.15, 3.15); ax.text(.96, .05, GAS_LABEL[t], transform=ax.transAxes, ha="right", va="bottom", fontsize=LAB, fontweight="bold", color=INK); finish(ax, "k", "R$^2$", x=False)
    if leg: ax.legend(fontsize=LEG - 1)
def panel_d(ax):
    r = pd.read_csv(RES / "central_run_test.csv").set_index(["compilation", "quantity"]); q = ["none", "edge", "average", "central"]; x = np.arange(4)
    for c, o, f, l in (("main", -.2, PAL[3], "Main compilation"), ("independent", .2, PAL[7], "Independent compilation")):
        y = r.loc[c].loc[q]; ax.bar(x + o, y.value, .38, color=f, ec=INK, lw=1, yerr=[y.value - y.lo, y.hi - y.value], error_kw=dict(lw=1.1, ecolor=INK, capsize=2.5), label=l)
    ax.set_xticks(x); ax.set_xticklabels(["None", "Edge", "Any", "Central"]); ax.set_ylim(0, 2.15); finish(ax, "Run used for calibration", "Standardised RMSE", x=False, n=5); ax.legend(loc="upper right", fontsize=LEG - .8, handlelength=1.1, labelspacing=.2, borderaxespad=0)
def panel_e(ax):
    a = pd.read_csv(RES / "calibration_point.csv").groupby(["series", "cond"])[["nmse", "nmse0"]].mean(); b = pd.read_csv(RES / "ext_calibration_point.csv")
    for x, c, m, l in ((a, PAL[3], "o", "Main compilation"), (b, PAL[7], "^", "Independent compilation")): ax.scatter(np.sqrt(x.nmse0), np.sqrt(x.nmse), s=26, marker=m, color=c, edgecolor=INK, lw=.5, label=l, zorder=3); print(l, len(x), "worse", round((x.nmse > x.nmse0).mean(), 3))
    ax.plot([.15, 7.5], [.15, 7.5], color=INK, lw=1, ls=(0, (4, 3)), zorder=1); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(.15, 7.5); ax.set_ylim(.15, 7.5); [f([.2, .5, 1, 2, 5]) for f in (ax.set_xticks, ax.set_yticks)]; [f(["0.2", "0.5", "1", "2", "5"]) for f in (ax.set_xticklabels, ax.set_yticklabels)]; ax.minorticks_off(); finish(ax, "Standardised RMSE, k = 0", "Standardised RMSE, k = 1", x=False, y=False); ax.legend(loc="upper left", fontsize=LEG - .8, handletextpad=.1, labelspacing=.2, borderaxespad=0)
def build():
    fig = plt.figure(figsize=(11, 8.6)); gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1], hspace=.30); t = gs[0].subgridspec(1, 2, width_ratios=[1, 1.05], wspace=.22); g4 = t[1].subgridspec(2, 2, wspace=.30, hspace=.38); b = gs[1].subgridspec(1, 3, width_ratios=[.95, 1.1, 1.0], wspace=.30); A = {}
    A["a"] = fig.add_subplot(t[0]); panel_a(A["a"])
    for i, g in enumerate(GAS): ax = fig.add_subplot(g4[i // 2, i % 2]); panel_c(ax, g); A["b" if i == 0 else f"b{g}"] = ax; ax.set_ylabel("R$^2$" if i % 2 == 0 else "", fontweight="bold"); ax.set_xlabel("Calibration runs, k" if i > 1 else "", fontweight="bold")
    A["c"] = fig.add_subplot(b[0]); panel_b(A["c"]); A["d"] = fig.add_subplot(b[1]); panel_d(A["d"]); A["e"] = fig.add_subplot(b[2]); panel_e(A["e"]); p = A["c"].get_position(); A["c"].set_position([p.x0 + .115, p.y0, p.width - .055, p.height]); [A[k].set_position([A[k].get_position().x0 + d, A[k].get_position().y0, A[k].get_position().width - .035, A[k].get_position().height]) for k, d in (("d", .055), ("e", .030))]; letters(fig, A, [["a", "b"], ["c", "d", "e"]]); return fig
if __name__ == "__main__":
    save(build(), FOLDER)
    if "sub" in sys.argv:
        for n, f, s, k in [("a", panel_a, (5, 4.2), {}), ("c", panel_b, (6.2, 4), {}), ("d", panel_d, (4.6, 3.4), {}), ("e", panel_e, (4, 3.6), {})] + [(f"b_{g}", panel_c, (3.4, 3), dict(t=g, leg=True)) for g in GAS]: standalone(FOLDER, n, f, s, **k)
