"""Fig. 1  Study design, data and validation schemes.  a steps of the study; b feedstock map; c operating windows; d schemes;
e one withheld series before and after one calibration run; f share of the yield variance between series."""
import numpy as np, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from common import GAS, RES, load_syngas
from ext_data import load_ascher
from figstyle_main import *
FOLDER = "Fig01_data_and_design"; d = load_syngas(admissible=True); e = load_ascher(); e = e[~e.study.str.startswith(("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"))].reset_index(drop=True)
for t in (d, e): t["HC"], t["OC"] = t.H / 1.008 / (t.C / 12.011), t.O / 15.999 / (t.C / 12.011)
def share(t):
    Y = t[GAS].to_numpy(float); q = Y - pd.DataFrame(Y).groupby(t.feed_id.to_numpy()).transform("mean").to_numpy(); return 1 - (q ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)


# ---- a: drawing of the study design; one unit is 1 mm and y points downwards
def arrow(ax, p, q, c=INK, lw=.9, ms=6, z=5, style="-|>"): ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=c, shrinkA=0, shrinkB=0, zorder=z))
def tile(ax, x, y, w, h, fc): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec="none", zorder=0))
def gasifier(ax, x, y, s, c, bed):
    """Fluidised-bed gasifier: wider freeboard, conical transition, bed of particles, gasifying agent from below."""
    P = lambda *q: [(x + s * a, y + s * b) for a, b in q]
    ax.add_patch(Polygon(P((-2.6, 0), (2.6, 0), (2.6, 4.4), (1.8, 6), (1.8, 11), (-1.8, 11), (-1.8, 6), (-2.6, 4.4)), closed=True, fc="white", ec=INK, lw=.8, joinstyle="round", zorder=2)); ax.add_patch(Polygon(P((-1.8, 7.4), (1.8, 7.4), (1.8, 11), (-1.8, 11)), closed=True, fc=c, ec=INK, lw=.6, zorder=3))
    r = np.random.default_rng(3); [ax.add_patch(Circle((x + s * u, y + s * v), .3 * s, fc=bed, ec=INK, lw=.3, zorder=4)) for u, v in ((-1.2, 10.3), (-.3, 10.4), (.6, 10.2), (1.3, 10.4), (-.8, 9.5), (.2, 9.4), (1.1, 9.3), (-1.3, 8.5), (-.2, 8.4), (.8, 8.3), (-.5, 6.9), (.6, 6.6), (.0, 5.6))]
    arrow(ax, (x, y + 13.6 * s), (x, y + 11.2 * s), lw=.8, ms=5); arrow(ax, (x + 2.6 * s, y + 1.4 * s), (x + 5.0 * s, y + 1.4 * s), lw=.8, ms=5); arrow(ax, (x - 4.2 * s, y + 8.6 * s), (x - 1.8 * s, y + 8.6 * s), lw=.8, ms=5)
def frame(ax, x, y, w=19, h=13.2):
    ax.plot([x, x, x + w], [y, y + h, y + h], color=INK, lw=.8, solid_capstyle="round", zorder=3); u = np.linspace(.08, .9, 5); v = np.array([.62, .53, .38, .30, .26]); return x + w * u, y + h * v
def panel_a(ax):
    ax.set_xlim(0, W); ax.set_ylim(31.5, 0); ax.set_aspect("equal"); ax.axis("off"); X = [15.0, 44.0, 73.0, 102.0, 131.0]; hw = 12.2
    for x, c in zip(X, (PAL[3], PAL[6], PAL[0], PAL[4], PAL[7])): tile(ax, x - hw, 3.2, 2 * hw, 18.6, lighten(c))
    for a, b in zip(X[:-1], X[1:]): arrow(ax, (a + hw + .7, 12.4), (b - hw - .7, 12.4), lw=1.1, ms=8)
    gasifier(ax, X[0] - 3.4, 5.4, 1.08, PAL[3], PAL[6]); [ax.text(X[0] + 2.9, 7.2 + i * 3.9, GAS_LABEL[g], fontsize=FS, ha="left", va="center") for i, g in enumerate(GAS)]
    n = 8; ys = 5.0 + np.arange(n) * 2.14                                                   # eight base learners, one combination
    for i, y in enumerate(ys): ax.plot([X[1] - 2.6, X[1] + 5.2], [y, 12.5], color=INK, lw=.45, zorder=1); ax.add_patch(FancyBboxPatch((X[1] - 9.6, y - .72), 7, 1.44, boxstyle="round,pad=0,rounding_size=.4", fc=[PAL[1], PAL[3], PAL[2], PAL[4]][i % 4], ec=INK, lw=.5, zorder=3))
    ax.add_patch(Circle((X[1] + 7.0, 12.5), 2.9, fc=PAL[6], ec=INK, lw=.8, zorder=4)); ax.text(X[1] + 7.0, 12.5, "Σ", ha="center", va="center", fontsize=FS + 1, zorder=5)
    for x, k in ((X[2], 0), (X[3], 1)):                                                      # level error and its correction
        u, v = frame(ax, x - 9.6, 5.6); s = 4.2; w = .8 if k else 0
        ax.plot(u, v, color=INK, lw=.9, ls=(0, (3, 2)), marker="o", ms=3.2, mfc="white", mec=INK, mew=.7, zorder=4); ax.plot(u, v + s, color=SEM["loso"], lw=1.3, alpha=1 if not k else .45, marker="s", ms=2.8, mec=INK, mew=.4 if not k else .2, zorder=3)
        if k: ax.plot(u, v + s * (1 - w), color=SEM["calibrated"], lw=1.4, marker="D", ms=2.8, mec=INK, mew=.4, zorder=3); ax.add_patch(Circle((u[2], v[2]), 1.35, fc="none", ec=INK, lw=.8, zorder=6)); arrow(ax, (u[3], v[3] + s - .7), (u[3], v[3] + s * (1 - w) + .9), lw=.8, ms=5)
        else: arrow(ax, (u[3], v[3] + .8), (u[3], v[3] + s - .7), lw=.7, ms=4, style="<|-|>")
    for (dx, y, s), c in zip(((-7.2, 6.4, .62), (.2, 6.4, .62), (7.4, 6.4, .62)), (PAL[7], PAL[2], PAL[1])): gasifier(ax, X[4] + dx - .3, y, s, c, "white")
    ax.text(X[4], 18.7, "other feedstocks", ha="center", va="center", fontsize=FS)
    for x, t in zip(X, ("Main compilation\n294 runs, 32 series", "Super learner\n8 learners, 9 inputs", "Unseen series\nlevel is displaced", "One calibration run\nshifts the level", "Independent studies\n199 runs, 22 studies")): ax.text(x, 23.2, t, ha="center", va="top", fontsize=FS, linespacing=1.15)
def lighten(c, f=.72):
    from matplotlib.colors import to_rgb
    return tuple(1 - (1 - v) * (1 - f) for v in to_rgb(c))


def panel_b(ax, cax):
    s = d.groupby("feed_id").agg(n=("C", "size"), HC=("HC", "mean"), OC=("OC", "mean"), ash=("Ash", "mean")).sort_values("n", ascending=False); u = e.groupby("feed_id").agg(HC=("HC", "mean"), OC=("OC", "mean"), ash=("Ash", "mean")); cm = seq_cmap(PAL[6], PAL[4], "ash"); q = .30  # symbol area relative to the number of runs
    sc = ax.scatter(s.OC, s.HC, s=(s.n * 11 + 14) * q, c=s.ash, cmap=cm, vmin=0, vmax=70, edgecolor=INK, lw=.5, zorder=3); ax.scatter(u.OC, u.HC, s=11, marker="^", c=u.ash, cmap=cm, vmin=0, vmax=70, edgecolor=INK, lw=.5, zorder=4)
    ax.set_xlim(-.05, 1.3); ax.set_ylim(-.25, 2.75); finish(ax, "O/C (atomic)", "H/C (atomic)", x=False, y=False); ax.set_xticks([0, .4, .8, 1.2]); ax.set_yticks([0, 1, 2]); cb = plt.colorbar(sc, cax=cax, ticks=[0, 35, 70]); cb.set_label("Ash (wt%)", labelpad=1); cb.ax.tick_params(width=LW, length=2, pad=1.5, colors=INK); cb.outline.set_linewidth(LW); cb.outline.set_edgecolor(INK)
    h = [Line2D([], [], ls="", marker="o", ms=np.sqrt((m * 11 + 14) * q), mfc="white", mec=INK, mew=.5, label=l) for m, l in ((1, "1 run"), (10, "10"), (30, "30"))]; l = ax.legend(handles=h, title=MAIN, loc="lower right", bbox_to_anchor=(1.0, .045), ncol=3, columnspacing=.9, handletextpad=.3, handlelength=1.2); l._legend_box.align = "left"; ax.add_artist(l)
    ax.legend(handles=[Line2D([], [], ls="", marker="^", ms=3.6, mfc="white", mec=INK, mew=.6, label=IND)], loc="lower right", bbox_to_anchor=(1.0, .27), handletextpad=.1)
def panel_c(ax, var, show=True):
    for i, r in enumerate(REGIMES):
        for t, off, c, m in ((d, -.18, PAL[3], "o"), (e, .20, PAL[7], "^")): v = t.loc[t.regime == r, var].to_numpy(); ax.scatter(v, i + off + np.random.default_rng(i).uniform(-.10, .10, len(v)), s=5, marker=m, color=c, edgecolor=INK, lw=.25, zorder=2)
    ax.set_yticks(range(4)); ax.set_yticklabels([r.replace("-", "–") for r in REGIMES] if show else []); ax.set_ylim(3.5, -.5); finish(ax, {"T": "T (°C)", "SB": "S/B", "ER": "ER"}[var], x=False, y=False); ax.set_xticks({"T": [500, 900], "SB": [0, 1.5, 3], "ER": [0, .3, .6]}[var])
    if var != "T": ax.set_xticklabels({"SB": ["0", "1.5", "3"], "ER": ["0", "0.3", "0.6"]}[var])
SER, TR = [5, 4, 6, 3, 5, 4], {(0, 1), (1, 3), (2, 0), (2, 4), (3, 1), (4, 2), (5, 0), (5, 3)}
def panel_d(ax):
    ax.set_xlim(0, W); ax.set_ylim(27.5, 0); ax.axis("off"); cw, ch = 4.5, 3.1
    for x, k, lab in ((8, "r", "Random\ncross-validation"), (43, "l", "Leave-series-out\ncross-validation"), (78, "k", "Leave-series-out +\none calibration run")):
        for si, n in enumerate(SER):
            for ri in range(n):
                fc = SEM["random"] if k == "r" and (si, ri) in TR else (SEM["calibrated"] if k == "k" and ri == 0 else SEM["loso"]) if k != "r" and si in (2, 4) else "white"; ax.add_patch(Rectangle((x + si * cw, 8.2 + ri * ch), cw - .8, ch - .6, fc=fc, ec=INK, lw=.6))
        ax.text(x + 3 * cw - .4, 0, lab, ha="center", va="top", fontsize=FS, linespacing=1.12)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=c, ec=INK, lw=.6, label=l) for c, l in (("white", "Training"), (SEM["random"], "Test, random"), (SEM["loso"], "Test, withheld series"), (SEM["calibrated"], "Calibration"))], loc="upper left", bbox_to_anchor=(112 / W, 1 - 8.2 / 27.5), labelspacing=.55, handlelength=1.2)
def panel_e(ax, g=19):
    z = pd.read_csv(RES / "final_zeroshot_oof_group.csv").groupby("row")["Stack|CO2"].mean(); x = d.assign(p=z)[lambda q: (q.feed_id == g) & (q["T"] == 750) & (q.ER == .3)].groupby("SB")[["CO2", "p"]].mean(); v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack' and target == 'CO2'")[["s2_within", "s2_between"]].mean(); w = 1 / (1 + v.s2_within / v.s2_between); c = .5; o = w * (x.CO2[c] - x.p[c]); q = np.maximum(x.p + o, 0)
    ax.plot(x.index, x.CO2, color=INK, lw=.9, ls=(0, (4, 2)), marker="o", ms=4.4, mfc="white", mec=INK, mew=.8, label="Measured", zorder=4); ax.plot(x.index, q, color=SEM["calibrated"], lw=1.5, marker="D", ms=4, mec=INK, mew=.6, label="Predicted, one calibration run"); ax.plot(x.index, x.p, color=SEM["loso"], lw=1.5, marker="s", ms=4, mec=INK, mew=.6, label="Predicted, no calibration")
    ax.plot([c], [x.CO2[c]], marker="o", ms=8, mfc="none", mec=INK, mew=.9, ls=""); ax.annotate("Calibration run", (c, x.CO2[c]), xytext=(c - .06, x.CO2[c] + 3.0), fontsize=FS, color=INK, ha="right", va="center", arrowprops=dict(arrowstyle="-", lw=.6, color=INK, shrinkB=4)); ax.set_ylim(0, 26); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"]); finish(ax, "S/B", "CO$_2$ yield (mol/kg)", x=False, n=6); ax.legend(loc="lower right", handlelength=1.8); return x.round(1), round(o, 2), round(w, 2)
def panel_f(ax):
    a, b = share(d) * 100, share(e) * 100; x = np.arange(4); ax.bar(x - .2, a, .38, color=PAL[3], ec=INK, lw=.7, label=MAIN); ax.bar(x + .2, b, .38, color=PAL[7], ec=INK, lw=.7, label=IND)
    for i in range(4): ax.text(i - .2, a[i] + 1.5, f"{a[i]:.0f}", ha="center", fontsize=FS); ax.text(i + .2, b[i] + 1.5, f"{b[i]:.0f}", ha="center", fontsize=FS)
    gas_axis(ax, GAS); ax.set_ylim(0, 134); finish(ax, None, "Between-series share (%)", x=False, y=False); ax.set_yticks([0, 25, 50, 75, 100]); ax.legend(loc="upper left", bbox_to_anchor=(.04, 1.02))
def build():
    H = 177; C = Canvas(H); C.letter("a", 0, 0, (0, 0, W, 32)); panel_a(C.ax(0, 0, W, 31.5))
    C.letter("b", 0, 35, (0, 35, 73, 87)); panel_b(C.ax(9.5, 38, 49, 40), C.ax(60.5, 38, 2.2, 40)); C.letter("c", 75, 35, (75, 35, W, 87))
    for i, v in enumerate(("T", "SB", "ER")): panel_c(C.ax(90.5 + i * 19, 43, 16.2, 35), v, i == 0)
    C.legend([Line2D([], [], ls="", marker="o", ms=4, mfc=PAL[3], mec=INK, mew=.5, label=MAIN), Line2D([], [], ls="", marker="^", ms=4, mfc=PAL[7], mec=INK, mew=.5, label=IND)], 145.5, 37, loc="upper right", ncol=2, handletextpad=.0, columnspacing=.6)
    C.letter("d", 0, 91, (0, 91, W, 119)); panel_d(C.ax(0, 91.5, W, 27.5)); C.letter("e", 0, 123, (0, 123, 81, H)); print(panel_e(C.ax(9.5, 126, 68, 42))); C.letter("f", 85, 123, (85, 123, W, H)); panel_f(C.ax(97, 126, 48.5, 42)); return C
if __name__ == "__main__":
    build().save(FOLDER); print(share(d).round(3), share(e).round(3), len(e), e.feed_id.nunique(), e.study_id.nunique())
