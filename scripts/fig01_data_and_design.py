"""Fig. 1  Data, validation schemes and the level/response split.  a feedstock map; b operating windows; c schemes;
d one withheld series before and after one calibration run; e share of the yield variance between series."""
import sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from common import GAS, RES, load_syngas
from ext_data import load_ascher
from figstyle import *
FOLDER = "Fig01_data_and_design"; d = load_syngas(admissible=True); e = load_ascher(); e = e[~e.study.str.startswith(("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"))].reset_index(drop=True)
for t in (d, e): t["HC"], t["OC"] = t.H / 1.008 / (t.C / 12.011), t.O / 15.999 / (t.C / 12.011)
def share(t):
    Y = t[GAS].to_numpy(float); q = Y - pd.DataFrame(Y).groupby(t.feed_id.to_numpy()).transform("mean").to_numpy(); return 1 - (q ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
def panel_a(ax, cbar=True):
    s = d.groupby("feed_id").agg(n=("C", "size"), HC=("HC", "mean"), OC=("OC", "mean"), ash=("Ash", "mean")).sort_values("n", ascending=False); u = e.groupby("feed_id").agg(HC=("HC", "mean"), OC=("OC", "mean"), ash=("Ash", "mean")); cm = seq_cmap(PAL[6], PAL[4], "ash")
    sc = ax.scatter(s.OC, s.HC, s=s.n * 11 + 14, c=s.ash, cmap=cm, vmin=0, vmax=70, edgecolor=INK, lw=0.8, zorder=3); ax.scatter(u.OC, u.HC, s=34, marker="^", c=u.ash, cmap=cm, vmin=0, vmax=70, edgecolor=INK, lw=0.8, zorder=4)
    ax.set_xlim(-.03, 1.3); ax.set_ylim(-.1, 3.0); finish(ax, "O/C (atomic)", "H/C (atomic)")
    if cbar: cb = plt.colorbar(sc, ax=ax, fraction=.045, pad=.02, aspect=18); cb.set_label("Ash (wt%)", fontsize=LAB - .5, fontweight="bold", color=INK); cb.ax.tick_params(labelsize=TICK - .5, width=1, length=3); cb.outline.set_linewidth(1)
    h = [Line2D([], [], ls="", marker="o", ms=m, mfc="white", mec=INK, label=l) for m, l in ((np.sqrt(25), "1 run"), (np.sqrt(124), "10"), (np.sqrt(344), "30"))] + [Line2D([], [], ls="", marker="^", ms=6, mfc="white", mec=INK, label="Independent compilation")]
    ax.legend(handles=h[:3], title="Main compilation", loc="lower right", fontsize=LEG - .7, title_fontsize=LEG - .5, handletextpad=.5, labelspacing=.55, borderaxespad=0); ax.add_artist(ax.get_legend()); ax.legend(handles=h[3:], loc="upper right", fontsize=LEG - .5, handletextpad=.2, borderaxespad=0)
def panel_b(ax, var, show=True):
    for i, r in enumerate(REGIMES):
        for t, off, c, m in ((d, -.18, PAL[3], "o"), (e, .20, PAL[7], "^")):
            v = t.loc[t.regime == r, var].to_numpy(); ax.scatter(v, i + off + np.random.default_rng(i).uniform(-.10, .10, len(v)), s=11, marker=m, color=c, edgecolor=INK, lw=.35, zorder=2)
    ax.set_yticks(range(4)); ax.set_yticklabels(REGIMES if show else []); ax.set_ylim(3.5, -.5); finish(ax, {"T": "T (°C)", "SB": "S/B", "ER": "ER"}[var], n=3, y=False)
SER, TR = [5, 4, 6, 3, 5, 4], {(0, 1), (1, 3), (2, 0), (2, 4), (3, 1), (4, 2), (5, 0), (5, 3)}
def panel_c(ax):
    ax.set_xlim(-.005, 1); ax.set_ylim(-.22, 1.08); ax.axis("off")
    for i, (k, lab) in enumerate((("r", "Random\ncross-validation"), ("l", "Leave-series-out\ncross-validation"), ("k", "Leave-series-out +\none calibration run"))):
        x = .0 + i * .355
        for si, n in enumerate(SER):
            for ri in range(n):
                fc = SEM["random"] if k == "r" and (si, ri) in TR else (SEM["calibrated"] if k == "k" and ri == 0 else SEM["loso"]) if k != "r" and si in (2, 4) else "white"; ax.add_patch(Rectangle((x + si * .046, .70 - ri * .125), .038, .105, fc=fc, ec=INK, lw=.8))
        ax.text(x + .134, .86, lab, ha="center", va="bottom", fontsize=TXT - 1.7, fontweight="bold", color=INK, linespacing=1.1)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=c, ec=INK, lw=.8, label=l) for c, l in (("white", "Training"), (SEM["random"], "Test, random"), (SEM["loso"], "Test, withheld series"), (SEM["calibrated"], "Calibration"))], loc="lower center", bbox_to_anchor=(.5, -.22), ncol=4, fontsize=LEG - .8, handlelength=1, handleheight=1, columnspacing=1.0, handletextpad=.4)
def panel_d(ax):
    a, b = share(d) * 100, share(e) * 100; x = np.arange(4)
    ax.bar(x - .2, a, .38, color=PAL[3], ec=INK, lw=1, label="Main compilation"); ax.bar(x + .2, b, .38, color=PAL[7], ec=INK, lw=1, label="Independent compilation")
    for i in range(4): ax.text(i - .2, a[i] + 1.5, f"{a[i]:.0f}", ha="center", fontsize=TXT - 1.2, fontweight="bold", color=INK); ax.text(i + .2, b[i] + 1.5, f"{b[i]:.0f}", ha="center", fontsize=TXT - 1.2, fontweight="bold", color=INK)
    ax.set_xticks(x); ax.set_xticklabels([GAS_LABEL[g] for g in GAS]); ax.set_ylim(0, 128); finish(ax, None, "Between-series share (%)", x=False); ax.set_yticks([0, 25, 50, 75, 100]); finish(ax, x=False, y=False); ax.legend(loc="upper right", fontsize=LEG - .7, handlelength=1, handletextpad=.4, labelspacing=.25, borderaxespad=0)
def panel_e(ax, g=19):
    z = pd.read_csv(RES / "final_zeroshot_oof_group.csv").groupby("row")["Stack|CO2"].mean(); x = d.assign(p=z)[lambda q: (q.feed_id == g) & (q["T"] == 750) & (q.ER == .3)].groupby("SB")[["CO2", "p"]].mean(); v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack' and target == 'CO2'")[["s2_within", "s2_between"]].mean(); w = 1 / (1 + v.s2_within / v.s2_between); c = .5; o = w * (x.CO2[c] - x.p[c]); q = np.maximum(x.p + o, 0)
    ax.plot(x.index, x.CO2, color=INK, lw=1.2, ls=(0, (4, 2)), marker="o", ms=6.5, mfc="white", mec=INK, mew=1.1, label="Measured", zorder=4); ax.plot(x.index, q, color=SEM["calibrated"], lw=2.2, marker="D", ms=6, mec=INK, mew=.8, label="Predicted, one calibration run"); ax.plot(x.index, x.p, color=SEM["loso"], lw=2.2, marker="s", ms=6, mec=INK, mew=.8, label="Predicted, no calibration")
    ax.plot([c], [x.CO2[c]], marker="o", ms=12, mfc="none", mec=INK, mew=1.3, ls=""); ax.annotate("Calibration run", (c, x.CO2[c]), xytext=(c - .42, x.CO2[c] + 2.6), fontsize=TXT - .7, color=INK, ha="left", arrowprops=dict(arrowstyle="-", lw=.9, color=INK, shrinkB=7)); ax.set_ylim(3, 26); ax.set_xticks([0, .25, .5, .75, 1]); finish(ax, "S/B", "CO$_2$ yield (mol/kg)", x=False); ax.legend(loc="lower right", fontsize=LEG - 1, handlelength=1.3, handletextpad=.5, borderaxespad=0); return x.round(1), round(o, 2), round(w, 2)
def build():
    fig = plt.figure(figsize=(11, 7.6)); gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1], hspace=.34); t = gs[0].subgridspec(1, 5, width_ratios=[2.45, .80, .85, .85, .85], wspace=.10); m = gs[1].subgridspec(1, 3, width_ratios=[2.0, 1.12, 1.0], wspace=.30); A = {"a": fig.add_subplot(t[0])}; panel_a(A["a"])
    for i, v in enumerate(("T", "SB", "ER")): ax = fig.add_subplot(t[i + 2]); panel_b(ax, v, i == 0); A["b" if i == 0 else f"_{v}"] = ax
    A["_T"] = None; A["_ER"].legend(handles=[Line2D([], [], ls="", marker="o", ms=6, mfc=PAL[3], mec=INK, label="Main compilation"), Line2D([], [], ls="", marker="^", ms=6, mfc=PAL[7], mec=INK, label="Independent compilation")], loc="lower right", bbox_to_anchor=(1.02, .995), ncol=2, fontsize=LEG - .5, columnspacing=1, handletextpad=.2)
    for k, f, g in (("c", panel_c, m[0]), ("d", panel_e, m[1]), ("e", panel_d, m[2])): A[k] = fig.add_subplot(g); r = f(A[k]); print(r if r else "")
    letters(fig, A, [["a", "b"], ["c", "d", "e"]]); return fig
if __name__ == "__main__":
    save(build(), FOLDER); print(share(d).round(3), share(e).round(3), len(e), e.feed_id.nunique(), e.study_id.nunique())
    if "sub" in sys.argv:
        for n, f, s, k in (("a", panel_a, (5.2, 3.9), {}), ("b_T", panel_b, (3, 3.2), dict(var="T")), ("b_SB", panel_b, (3, 3.2), dict(var="SB")), ("b_ER", panel_b, (3, 3.2), dict(var="ER")), ("c", panel_c, (5.4, 3.2), {}), ("d", panel_e, (4, 3.5), {}), ("e", panel_d, (4, 3.5), {})): standalone(FOLDER, n, f, s, **k)
