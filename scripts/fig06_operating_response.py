"""Fig. 6  Response to the operating variables inside a series.  a within-series slopes in both compilations against Gibbs
equilibrium; b ordering of conditions; c loss in H2 yield
against the highest-temperature rule and a random choice."""
import sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import GAS, RES
from figstyle import *
FOLDER = "Fig06_operating_response"; M, E = (pd.read_csv(RES / f"{s}_response.csv") for s in ("main", "ext")); LV = [("T", "T, +100 °C"), ("SB", "S/B, +0.5"), ("ER", "ER, +0.1")]
def panel_a(ax, lever, leg=False, ylab=True):
    for i, g in enumerate(GAS):
        for r, o, c, m, l in ((M, -.2, PAL[3], "o", "Main compilation"), (E, .08, PAL[7], "^", "Independent compilation")): q = r[(r.lever == lever) & (r.outcome == g)].iloc[0]; ax.plot([q.lo, q.hi], [i + o] * 2, color=INK, lw=1.2, zorder=2); ax.scatter([q.within], [i + o], s=52, marker=m, color=c, edgecolor=INK, lw=.8, zorder=3, label=l if i == 0 else None); ax.scatter([q.equilibrium_within], [i + .32], s=42, marker="D" if r is M else "s", color=PAL[2], edgecolor=INK, lw=.8, zorder=3, label=("Gibbs equilibrium, main" if r is M else "Gibbs equilibrium, independent") if i == 0 else None)
    ax.axvline(0, color=INK, lw=.9, ls=(0, (4, 3))); ax.set_yticks(range(4)); ax.set_yticklabels([GAS_LABEL[g] for g in GAS] if ylab else []); ax.set_ylim(3.6, -.5); finish(ax, "Change in yield (mol/kg)", n=5, y=False); ax.set_title(dict(LV)[lever], fontsize=LAB, fontweight="bold", color=INK, pad=6)
    if leg: ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.12), ncol=4, fontsize=LEG - .3, handletextpad=.1, columnspacing=1.2)
SRC = [("Super learner", SEM["calibrated"], "o"), ("Linear slopes", SEM["linear"], "s"), ("Equilibrium", SEM["equilibrium"], "^")]; SHOW = {"Equilibrium": "Gibbs equilibrium", "Linear slopes": "Linear model"}; OM, OE = (pd.read_csv(RES / f"{s}_order_summary.csv") for s in ("main", "ext"))
def panel_c(ax, which="main", leg=True):
    o = OM if which == "main" else OE
    for a, (s, c, m) in enumerate(SRC):
        for i, g in enumerate(GAS): q = o[(o.source == s) & (o.target == g)].iloc[0]; x = i + (a - (1.5 if g == "H2" else 1)) * .22; ax.plot([x, x], [q.lo, q.hi], color=INK, lw=1.2, zorder=2); ax.scatter([x], [q.conc], s=52, marker=m, color=c, edgecolor=INK, lw=.8, zorder=3, label=SHOW.get(s, s) if i == 0 else None)
    q = REF.loc[("main" if which == "main" else "independent", "pairs ordered correctly by temperature, then S/B")]; ax.plot([.33] * 2, [q.lo, q.hi], color=INK, lw=1.2, zorder=2); ax.scatter([.33], [q.value], s=48, marker="D", color=PAL[0], edgecolor=INK, lw=.8, zorder=3, label="Highest T, then S/B")
    ax.axhline(.5, color=INK, lw=.9, ls=(0, (4, 3))); ax.set_xticks(range(4)); ax.set_xticklabels([GAS_LABEL[g] for g in GAS]); ax.set_ylim(.1, 1.0); finish(ax, None, "Pairs ordered correctly", x=False); ax.set_yticks([.2, .4, .6, .8, 1.0]); finish(ax, x=False, y=False); ax.set_title("Main compilation" if which == "main" else "Independent compilation", fontsize=LAB, fontweight="bold", color=INK, pad=5); (ax.legend(loc="lower center", bbox_to_anchor=(1.12, 1.10), ncol=4, fontsize=LEG - .3, handletextpad=.1, columnspacing=1.2, borderaxespad=0) if leg else None)
REF = pd.read_csv(RES / "selection_reference.csv").set_index(["compilation", "quantity"]); COMP = ("main", "independent")
def panel_d(ax):
    for i, (o, n) in enumerate(zip((OM, OE), COMP)):
        q = [(SHOW.get(s, s), c, *o[(o.source == s) & (o.target == "H2")].iloc[0][["median_regret", "r_lo", "r_hi"]]) for s, c, _ in SRC] + [(l, c, *REF.loc[(n, k), ["value", "lo", "hi"]]) for l, c, k in (("Highest T, then S/B", PAL[0], "median loss, hottest condition"), ("Random condition", GREY, "median loss, random condition"))]
        for a, (l, c, v, lo, hi) in enumerate(q): x = i + (a - 2) * .17; ax.bar(x, v * 100, .17, color=c, ec=INK, lw=1, label=l if i == 0 else None); ax.plot([x, x], [lo * 100, hi * 100], color=INK, lw=1.2)
    ax.set_xticks(range(2)); ax.set_xticklabels(["Main", "Independent"]); ax.set_ylim(0, 92); finish(ax, "Compilation", "Loss in H$_2$ yield (%)", x=False); ax.legend(loc="upper left", fontsize=LEG - .8, handlelength=1.1, labelspacing=.18, borderaxespad=0)
def build():
    fig = plt.figure(figsize=(11, 7.9)); gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1], hspace=.52); t = gs[0].subgridspec(1, 3, wspace=.10); b = gs[1].subgridspec(1, 3, width_ratios=[1.25, 1.25, 1], wspace=.26); A = {}
    for i, (l, _) in enumerate(LV): ax = fig.add_subplot(t[i]); panel_a(ax, l, i == 1, i == 0); A["a" if i == 0 else f"a{l}"] = ax
    A["b"] = fig.add_subplot(b[0]); panel_c(A["b"]); A["b2"] = fig.add_subplot(b[1]); panel_c(A["b2"], "ext", False); A["b2"].set_ylabel(""); A["c"] = fig.add_subplot(b[2]); panel_d(A["c"]); letters(fig, A, [["a"], ["b", "c"]]); return fig
if __name__ == "__main__":
    save(build(), FOLDER)
    if "sub" in sys.argv:
        for n, f, s, k in [(f"a_{l}", panel_a, (4.6, 3.8), dict(lever=l)) for l, _ in LV] + [("b_main", panel_c, (4.4, 3.5), {}), ("b_independent", panel_c, (4.4, 3.5), dict(which="ext")), ("c", panel_d, (3.8, 3.4), {})]: standalone(FOLDER, n, f, s, **k)
