"""Fig. 6  Response to the operating variables inside a series.  a within-series slopes in both compilations against Gibbs
equilibrium; b ordering of conditions; c loss in H2 yield against the highest-temperature rule and a random choice."""
import numpy as np, pandas as pd
from matplotlib.lines import Line2D
from common import GAS, RES
from figstyle_main import *
FOLDER = "Fig06_operating_response"; M, E = (pd.read_csv(RES / f"{s}_response.csv") for s in ("main", "ext")); LV = [("T", "T, +100 °C", [-2, 0, 2, 4, 6]), ("SB", "S/B, +0.5", [-3, 0, 3, 6]), ("ER", "ER, +0.1", [-2, 0, 2])]
KEY = lambda c, m, l, s=4.6: Line2D([], [], ls="", marker=m, ms=s, mfc=c, mec=INK, mew=.6, label=l)
def panel_a(ax, lever, title, ticks, ylab):
    for i, g in enumerate(GAS):
        for r, o, c, m in ((M, -.24, PAL[3], "o"), (E, .04, PAL[7], "^")): q = r[(r.lever == lever) & (r.outcome == g)].iloc[0]; ax.plot([q.lo, q.hi], [i + o] * 2, color=INK, lw=.8, zorder=2); ax.scatter([q.within], [i + o], s=21, marker=m, color=c, edgecolor=INK, lw=.6, zorder=3); ax.scatter([q.equilibrium_within], [i + .31], s=17, marker="D" if r is M else "s", color=PAL[2], edgecolor=INK, lw=.6, zorder=3)
    ax.axvline(0, color=INK, lw=.6, ls=DASH); ax.set_yticks(range(4)); ax.set_yticklabels([GAS_LABEL[g] for g in GAS] if ylab else []); ax.set_ylim(3.6, -.5); finish(ax, "Change in yield (mol/kg)", x=False, y=False); ax.set_xticks(ticks); ax.set_title(title, pad=3)
SRC = [("Super learner", SEM["calibrated"], "o"), ("Linear slopes", SEM["linear"], "s"), ("Equilibrium", SEM["equilibrium"], "^")]; SHOW = {"Equilibrium": "Gibbs equilibrium", "Linear slopes": "Linear model"}; OM, OE = (pd.read_csv(RES / f"{s}_order_summary.csv") for s in ("main", "ext"))
REF = pd.read_csv(RES / "selection_reference.csv").set_index(["compilation", "quantity"]); COMP = {"main": (OM, MAIN), "independent": (OE, IND)}; HOT = ("Highest T, then S/B", PAL[0], "D")
def panel_b(ax, which):
    o, title = COMP[which]
    for a, (s, c, m) in enumerate(SRC):
        for i, g in enumerate(GAS): q = o[(o.source == s) & (o.target == g)].iloc[0]; x = i + (a - (1.5 if g == "H2" else 1)) * .2; ax.plot([x, x], [q.lo, q.hi], color=INK, lw=.8, zorder=2); ax.scatter([x], [q.conc], s=21, marker=m, color=c, edgecolor=INK, lw=.6, zorder=3)
    q = REF.loc[(which, "pairs ordered correctly by temperature, then S/B")]; ax.plot([.3] * 2, [q.lo, q.hi], color=INK, lw=.8, zorder=2); ax.scatter([.3], [q.value], s=19, marker=HOT[2], color=HOT[1], edgecolor=INK, lw=.6, zorder=3)
    ax.axhline(.5, color=INK, lw=.6, ls=DASH); gas_axis(ax, GAS); ax.set_ylim(.1, 1.0); finish(ax, x=False, y=False); ax.set_yticks([.2, .4, .6, .8, 1.0]); ax.set_title(title, pad=3)
def panel_c(ax, which, ylab):
    o, title = COMP[which]; q = [(SHOW.get(s, s), c, m, *o[(o.source == s) & (o.target == "H2")].iloc[0][["median_regret", "r_lo", "r_hi"]]) for s, c, m in SRC] + [(l, c, m, *REF.loc[(which, k), ["value", "lo", "hi"]]) for (l, c, m), k in ((HOT, "median loss, hottest condition"), (("Random condition", GREY, "v"), "median loss, random condition"))]
    for i, (l, c, m, v, lo, hi) in enumerate(q): ax.plot([lo * 100, hi * 100], [i, i], color=INK, lw=.8, zorder=2); ax.scatter([v * 100], [i], s=24, marker=m, color=c, edgecolor=INK, lw=.6, zorder=3, clip_on=False); print(which, l, round(v * 100, 1), round(lo * 100, 1), round(hi * 100, 1))
    ax.set_yticks(range(5)); ax.set_yticklabels([r[0] for r in q] if ylab else []); ax.set_ylim(4.5, -.5); ax.set_xlim(-2, 54); finish(ax, "Loss in H$_2$ yield (%)", x=False, y=False); ax.set_xticks([0, 10, 20, 30, 40, 50]); ax.set_title(title, pad=3)
def build():
    H = 172; C = Canvas(H); C.letter("a", 0, 0, (0, 0, W, 65))
    C.legend([KEY(PAL[3], "o", MAIN), KEY(PAL[7], "^", IND), KEY(PAL[2], "D", "Gibbs equilibrium, main", 4.2), KEY(PAL[2], "s", "Gibbs equilibrium, independent", 4.2)], 30, .8, ncol=2, handletextpad=.1, columnspacing=2)
    for i, (l, t, k) in enumerate(LV): panel_a(C.ax(10 + i * 47, 14, 41, 41.5), l, t, k, i == 0)
    C.letter("b", 0, 68, (0, 68, W, 123)); C.legend([KEY(c, m, SHOW.get(s, s)) for s, c, m in SRC] + [KEY(HOT[1], HOT[2], HOT[0], 4.4)], 12, 68.5, ncol=4, handletextpad=.1, columnspacing=1.6)
    for i, w in enumerate(COMP): ax = C.ax(12.5 + i * 70.5, 77.5, 62.5, 39.5); panel_b(ax, w); i or ax.set_ylabel("Pairs ordered correctly", labelpad=2)
    C.letter("c", 0, 126, (0, 126, W, H)); [panel_c(C.ax(30 + i * 60, 131, 55, 31.5), w, i == 0) for i, w in enumerate(COMP)]; return C
if __name__ == "__main__":
    build().save(FOLDER)
