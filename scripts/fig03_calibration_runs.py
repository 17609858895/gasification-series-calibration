"""Fig. 3  Calibration runs in withheld series of the main compilation.  a R2 against k for each rule; b R2 by gas; c paired
differences; d position of the calibration run; e error without calibration and with every possible calibration run."""
import numpy as np, pandas as pd
from matplotlib.lines import Line2D
from common import GAS, RES
from figstyle_main import *
FOLDER = "Fig03_calibration_runs"; S = pd.read_csv(RES / "syngas_calib_summary.csv"); Q = pd.read_csv(RES / "syngas_calib_diff.csv")
RULES = [("stack EB", "stack", "Super learner, shrunk offset", SEM["calibrated"], "o", "-"), ("stack naive", None, "Super learner, full offset", PAL[7], "v", (0, (4, 1.5))), ("linear EB", "linear EB", "Linear model, shrunk offset", SEM["linear"], "s", "-"), ("carry-over EB", None, "Carry-over, shrunk", SEM["carry"], "D", "-"), ("equilibrium", None, "Gibbs equilibrium, full offset", SEM["equilibrium"], "^", "-")]
def curve(rule, zero, t):
    x = S[(S.target == t) & ((S.rule == rule) & (S.k > 0) | (S.rule == zero) & (S.k == 0))].sort_values("k"); return x
def panel_a(ax):
    for r, z, l, c, m, ls in RULES:
        x = curve(r, z, "mean"); ax.plot(x.k, x.r2, color=c, ls=ls, lw=1.6, marker=m, ms=4.6, mec=INK, mew=.6, label=l, zorder=3)
        if r == "stack EB": ax.fill_between(x.k, x.lo, x.hi, color=c, alpha=.18, lw=0)
    ax.axhline(0, color=INK, lw=.6); ax.set_xticks(range(4)); ax.set_xlim(-.12, 3.12); ax.set_ylim(-.3, 1.0); finish(ax, CAL, "Mean R$^2$ of four gases", x=False, y=False); ax.set_yticks([-.25, 0, .25, .5, .75, 1])
CMP = [("carry-over", "Carry-over"), ("carry-over EB", "Carry-over,\nshrunk"), ("linear", "Linear model,\nfull offset"), ("linear EB", "Linear model,\nshrunk offset"), ("stack naive", "Super learner,\nfull offset")]
def panel_c(ax):
    for i, (b, l) in enumerate(CMP):
        for k, m, o, c in ((1, "o", -.25, PAL[4]), (2, "s", 0, PAL[7]), (3, "D", .25, PAL[5])): q = Q[(Q.a == "stack EB") & (Q.b == b) & (Q.k == k) & (Q.target == "mean")].iloc[0]; ax.plot([q.lo, q.hi], [i + o] * 2, color=INK, lw=.8, zorder=2); ax.scatter([q["diff"]], [i + o], s=17, marker=m, color=c, edgecolor=INK, lw=.6, zorder=3, label=f"$\\it{{k}}$ = {k}" if i == 0 else None)
    ax.axvline(0, color=INK, lw=.6, ls=DASH); ax.set_yticks(range(len(CMP))); ax.set_yticklabels([l for _, l in CMP], linespacing=1.05); ax.set_ylim(len(CMP) - .5, -.5); finish(ax, "Gain in mean R$^2$", y=False, n=4); ax.legend(loc="lower right", bbox_to_anchor=(1, .03), handletextpad=.0)
def panel_b(ax, t, left):
    for r, z, l, c, m, ls in (RULES[0], RULES[2], RULES[3]): x = curve(r, z, t); ax.plot(x.k, x.r2, color=c, ls=ls, lw=1.4, marker=m, ms=4, mec=INK, mew=.6, label=l)
    ax.axhline(0, color=INK, lw=.6); ax.set_xticks(range(4)); ax.set_ylim(-.85, 1.0); ax.set_xlim(-.2, 3.2); ax.text(.97, .05, GAS_LABEL[t], transform=ax.transAxes, ha="right", va="bottom"); finish(ax, x=False, y=False); ax.set_yticks([-.5, 0, .5, 1]); ax.set_yticklabels(["−0.5", "0", "0.5", "1"] if left else [])
def panel_d(ax):
    r = pd.read_csv(RES / "central_run_test.csv").set_index(["compilation", "quantity"]); q = ["none", "edge", "average", "central"]; x = np.arange(4)
    for c, o, f, l in (("main", -.2, PAL[3], MAIN), ("independent", .2, PAL[7], IND)): y = r.loc[c].loc[q]; ax.bar(x + o, y.value, .38, color=f, ec=INK, lw=.7, yerr=[y.value - y.lo, y.hi - y.value], error_kw=dict(lw=.8, ecolor=INK, capsize=1.8, capthick=.8), label=l)
    ax.set_xticks(x); ax.set_xticklabels(["None", "Edge", "Any", "Central"]); ax.set_ylim(0, 2.25); finish(ax, "Run used for calibration", "Standardised RMSE", x=False, y=False); ax.set_yticks([0, .5, 1, 1.5, 2]); ax.legend(loc="upper right")
def panel_e(ax, x, c, m, title):
    ax.scatter(np.sqrt(x.nmse0), np.sqrt(x.nmse), s=11, marker=m, color=c, edgecolor=INK, lw=.35, zorder=3); print(title, len(x), "worse", round((x.nmse > x.nmse0).mean(), 3))
    ax.plot([.15, 4.5], [.15, 4.5], color=INK, lw=.7, ls=DASH, zorder=1); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(.15, 4.5); ax.set_ylim(.15, 4.5); [f([.2, .5, 1, 2, 4]) for f in (ax.set_xticks, ax.set_yticks)]; [f(["0.2", "0.5", "1", "2", "4"]) for f in (ax.set_xticklabels, ax.set_yticklabels)]; ax.minorticks_off(); finish(ax, "Standardised RMSE, $\\it{k}$ = 0", None, x=False, y=False); ax.text(.04, .98, title, transform=ax.transAxes, ha="left", va="top")
def build():
    H = 177; C = Canvas(H); C.legend([Line2D([], [], color=c, ls=ls, lw=1.6, marker=m, ms=4.6, mec=INK, mew=.6, label=l) for _, _, l, c, m, ls in (RULES[0], RULES[3], RULES[1], RULES[4], RULES[2])], 3.5, .8, ncol=3, handlelength=2.0, columnspacing=1.0)
    C.letter("a", 0, 10.5, (0, 0, 73, 71)); panel_a(C.ax(14.5, 13, 56, 49)); C.letter("b", 76, 10.5, (76, 10.5, W, 71))
    for i, g in enumerate(GAS):
        ax = C.ax(86.5 + (i % 2) * 31, 13 + (i // 2) * 27.5, 28, 21.5); panel_b(ax, g, i % 2 == 0)
        if i % 2 == 0: ax.set_ylabel("R$^2$", labelpad=0)
        if i > 1: ax.set_xlabel(CAL, labelpad=2)
    C.letter("c", 0, 74, (0, 74, 73, 124)); panel_c(C.ax(22, 76, 49.5, 40)); C.letter("d", 76, 74, (76, 74, W, 124)); panel_d(C.ax(86.5, 76, 59, 40))
    C.letter("e", 0, 127, (0, 127, W, H)); a = pd.read_csv(RES / "calibration_point.csv").groupby(["series", "cond"])[["nmse", "nmse0"]].mean(); b = pd.read_csv(RES / "ext_calibration_point.csv"); ax = C.ax(14.5, 129, 56, 39); panel_e(ax, a, PAL[3], "o", MAIN); ax.set_ylabel("Standardised RMSE, $\\it{k}$ = 1", labelpad=2); panel_e(C.ax(86.5, 129, 59, 39), b, PAL[7], "^", IND); return C
if __name__ == "__main__":
    build().save(FOLDER)
