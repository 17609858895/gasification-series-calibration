"""Fig. 4  The super learner trained on the main compilation, applied without refitting to 22 series of 16 studies.  a R2
against k; b share of the error; c paired differences; d R2 by gas; e error per study; f predicted against measured."""
import numpy as np, pandas as pd
from matplotlib.ticker import MaxNLocator
from common import GAS, RES
from ext_data import load_ascher
from figstyle_main import *
FOLDER = "Fig04_independent_compilation"; S = pd.read_csv(RES / "ext_calib_summary.csv"); Q = pd.read_csv(RES / "ext_calib_diff.csv"); D = pd.read_csv(RES / "ext_decomp.csv").query("model == 'stack'").set_index("target")
RULES = [("frozen learner", "frozen learner", "Super learner, shrunk offset", SEM["calibrated"], "o"), ("linear EB", "linear EB", "Linear model, shrunk offset", SEM["linear"], "s"), ("carry-over EB", None, "Carry-over, shrunk", SEM["carry"], "D")]
def panel_a(ax):
    for r, z, l, c, m in RULES:
        x = S[(S.rule == r) & (S.k > 0) | (S.rule == z) & (S.k == 0)].sort_values("k"); ax.plot(x.k, x["mean"], color=c, lw=1.6, marker=m, ms=4.8, mec=INK, mew=.6, label=l, zorder=3)
        if r == "frozen learner": ax.fill_between(x.k, x.lo, x.hi, color=c, alpha=.18, lw=0)
    ax.axhline(0, color=INK, lw=.6); ax.set_xticks(range(4)); ax.set_xlim(-.12, 3.12); ax.set_ylim(-1.1, .75); finish(ax, CAL, "Mean R$^2$ of four gases", x=False, y=False); ax.set_yticks([-1, -.5, 0, .5]); ax.legend(loc="lower right", bbox_to_anchor=(1, .03), handlelength=1.8)
CMP = [("carry-over", "Carry-over"), ("carry-over EB", "Carry-over,\nshrunk"), ("linear", "Linear model,\nfull offset"), ("linear EB", "Linear model,\nshrunk offset"), ("learner full offset", "Super learner,\nfull offset")]
def panel_c(ax):
    for i, (b, l) in enumerate(CMP):
        for k, m, o, c in ((1, "o", -.25, PAL[4]), (2, "s", 0, PAL[7]), (3, "D", .25, PAL[5])): q = Q[(Q.b == f"{b} (k={k})") & (Q.k == k)].iloc[0]; ax.plot([q.lo, q.hi], [i + o] * 2, color=INK, lw=.8, zorder=2); ax.scatter([q["diff"]], [i + o], s=17, marker=m, color=c, edgecolor=INK, lw=.6, zorder=3, label=f"$\\it{{k}}$ = {k}" if i == 0 else None)
    ax.axvline(0, color=INK, lw=.6, ls=DASH); ax.set_yticks(range(len(CMP))); ax.set_yticklabels([l for _, l in CMP], linespacing=1.05); ax.set_ylim(len(CMP) - .5, -.5); finish(ax, "Gain in mean R$^2$", y=False, n=4); ax.legend(loc="lower right", bbox_to_anchor=(1.0, .02), handletextpad=.0)
def panel_b(ax):
    x = np.arange(4); l = D.level_share[GAS].to_numpy() * 100; ax.bar(x, l, .62, color=SEM["loso"], ec=INK, lw=.7, label="Level error"); ax.bar(x, 100 - l, .62, bottom=l, color="white", ec=INK, lw=.7, hatch="////", label="Response error")
    for i in range(4): ax.text(i, l[i] / 2, f"{l[i]:.0f}%", ha="center", va="center", fontsize=FS)
    gas_axis(ax, GAS); ax.set_ylim(0, 114); finish(ax, None, "Share of squared error (%)", x=False, y=False); ax.set_yticks([0, 25, 50, 75, 100]); ax.legend(loc="upper left", bbox_to_anchor=(.02, 1.02), ncol=2)
e = load_ascher(); e = e[~e.study.str.startswith(("Song, Biomass Bioenergy 2012", "de Andres, Fuel Processing Technology 2011"))].reset_index(drop=True); P = pd.read_csv(RES / "ext_frozen_pred.csv")[[f"Stack|{t}" for t in GAS]].to_numpy(); Y = e[GAS].to_numpy(float)
v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'").groupby("target")[["s2_within", "s2_between"]].mean().loc[GAS]; W_ = 1 / (1 + (v.s2_within / v.s2_between).to_numpy())
def pairs(k):
    """Centre-most run of each series as the calibration run; it is left out of the plotted points."""
    a, b = [], []
    for g, r in e.groupby("feed_id").indices.items():
        if e.cond_id.iloc[r].nunique() < 4: continue
        u = e[["T", "SB", "ER"]].to_numpy(float)[r] / np.array([100, .5, .1]); c = r[np.argmin(((u - u.mean(0)) ** 2).sum(1))]; t = r[r != c]; a.append(Y[t]); b.append(np.maximum(P[t] + (W_ * (Y[c] - P[c]) if k else 0), 0))
    return np.vstack(a), np.vstack(b)
def panel_f(ax, t, k):
    a, b = pairs(k); j = GAS.index(t); hi = max(pairs(0)[1][:, j].max(), a[:, j].max(), b[:, j].max()) * 1.08; lo = -.03 * hi; ax.plot([lo, hi], [lo, hi], color=INK, lw=.7, ls=DASH, zorder=1); ax.scatter(a[:, j], b[:, j], s=8, color=SEM["calibrated" if k else "loso"], edgecolor=INK, lw=.35, zorder=3); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); finish(ax, "Measured (mol/kg)", None, x=False, y=False); q = [z for z in (0, 20, 40) if z <= hi]; ax.set_xticks(q); ax.set_yticks(q); ax.text(.05, .98, f"{GAS_LABEL[t]}, $\\it{{k}}$ = {k}", transform=ax.transAxes, ha="left", va="top"); return round(hi, 1), round(1 - ((a[:, j] - b[:, j]) ** 2).sum() / ((a[:, j] - a[:, j].mean()) ** 2).sum(), 2)
def panel_e(ax):
    s = pd.read_csv(RES / "ext_calib_series.csv").query("rule == 'frozen learner'"); sd = Y.var(0, ddof=1); s["n"] = np.sqrt(sum(s[f"se_{t}"] / sd[j] for j, t in enumerate(GAS)) / 4); p = s.groupby(["study", "k"]).n.mean().unstack(); [ax.plot(p.columns, r, color=PAL[7], lw=.8, marker="o", ms=2.4, mec=INK, mew=.3, zorder=2) for _, r in p.iterrows()]; ax.plot(p.columns, p.median(), color=PAL[4], lw=2, marker="o", ms=5.2, mec=INK, mew=.7, zorder=4, label=f"Median of\n{len(p)} studies"); ax.set_xticks(range(4)); ax.set_ylim(0, None); finish(ax, CAL, "Standardised RMSE", x=False, y=False); ax.yaxis.set_major_locator(MaxNLocator(4, integer=True)); ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1)); return p.round(2)
def panel_d(ax):
    x = S[S.rule == "frozen learner"].sort_values("k")
    for t in GAS: ax.plot(x.k, x[t], color=GAS_COL[t], lw=1.5, marker="o", ms=4.4, mec=INK, mew=.6, label=GAS_LABEL[t])
    ax.axhline(0, color=INK, lw=.6); ax.set_xticks(range(4)); ax.set_xlim(-.15, 3.15); ax.set_ylim(-1.2, 1.0); finish(ax, CAL, "R$^2$", x=False, y=False); ax.set_yticks([-1, -.5, 0, .5, 1]); ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.02, .03), handlelength=1.4, columnspacing=.8)
def build():
    H = 164; C = Canvas(H); C.letter("a", 0, 0, (0, 0, 80, 60)); panel_a(C.ax(13.5, 2, 64, 49)); C.letter("b", 84, 0, (84, 0, W, 60)); panel_b(C.ax(97, 2, 48.5, 49))
    C.letter("c", 0, 63, (0, 63, 59, 121)); panel_c(C.ax(22, 65, 35, 47)); C.letter("d", 60, 63, (60, 63, 102.5, 121)); panel_d(C.ax(71.5, 65, 30, 47)); C.letter("e", 104, 63, (104, 63, W, 121)); print(panel_e(C.ax(114.5, 65, 31, 47)).to_string()); C.letter("f", 0, 124, (0, 124, W, H))
    for i, (g, k) in enumerate((("H2", 0), ("H2", 1), ("CO", 0), ("CO", 1))):
        ax = C.ax(12.5 + i * 35.6, 126, 26.5, 28); print(g, k, "axis limit, R2 shown", panel_f(ax, g, k))
        if i == 0: ax.set_ylabel("Predicted (mol/kg)", labelpad=2)
    return C
if __name__ == "__main__":
    build().save(FOLDER)
