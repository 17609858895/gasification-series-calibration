"""Fig. 2  What random cross-validation measures.  a 22 learners under both schemes; b super learner against the mean of
the same series; c level and response R2; d share of the squared error; e, f series means and within-series deviations."""
import sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import GAS, RES, load_syngas
from figstyle import *
FOLDER = "Fig02_level_and_response"; d = load_syngas(admissible=True); Y, G = d[GAS].to_numpy(float), d.feed_id.to_numpy(); D = pd.read_csv(RES / "syngas_decomp.csv").groupby(["scheme", "model", "part", "target"]).value.mean()
FAM = {"Tree ensemble": ("LightGBM XGBoost RF GBDT CatBoost ExtraTrees Bagging HistGB AdaBoost".split(), PAL[3], "o"), "Kernel": ("SVR GPR KRR".split(), PAL[4], "D"), "Linear": ("LR ElasticNet Lasso Ridge BayesRidge PLS Huber".split(), PAL[6], "s"), "Other": ("KNN DT MLP".split(), PAL[7], "^")}
def panel_a(ax):
    b = pd.read_csv(RES / "bench_pooled_summary_adm.csv").query("feat == 'raw'").pivot(index="model", columns="scheme", values="meanR2")
    for f, (m, c, k) in FAM.items(): ax.scatter(b.random[m], b.group[m], s=52, color=c, marker=k, edgecolor=INK, lw=.8, label=f, zorder=3)
    ax.scatter([D["random", "Stack", "total"].mean()], [D["group", "Stack", "total"].mean()], s=170, marker="*", color=PAL[0], edgecolor=INK, lw=.8, label="Super learner", zorder=4); ax.axhline(0, color=INK, lw=.9); ax.plot([.42, .95], [.42, .95], color=INK, lw=1, ls=(0, (4, 3))); ax.text(.66, .72, "1:1", fontsize=TXT - .5, color=INK)
    ax.set_xlim(.42, .93); ax.set_ylim(-1.4, 1.0); finish(ax, "R$^2$ (random)", "R$^2$ (leave-series-out)"); ax.legend(loc="lower center", bbox_to_anchor=(.44, 0), fontsize=LEG - .5, handletextpad=.2, labelspacing=.3, borderaxespad=.1); return len(b)
def panel_b(ax):
    s = [("Super learner, random", D["random", "Stack", "total"], SEM["random"]), ("Mean of the same series, random", D["random", "Series look-up", "total"], GREY), ("Super learner, leave-series-out", D["group", "Stack", "total"], SEM["loso"])]; x = np.arange(5)
    for i, (l, v, c) in enumerate(s): h = list(v[GAS]) + [v[GAS].mean()]; ax.bar(x + (i - 1) * .27, h, .27, color=c, ec=INK, lw=.9, label=l)
    ax.axvline(3.5, color=INK, lw=.9, ls=(0, (1, 2))); ax.set_xticks(x); ax.set_xticklabels([GAS_LABEL[g] for g in GAS + ["mean"]]); ax.set_ylim(0, 1.38); finish(ax, None, "R$^2$", x=False); ax.set_yticks([0, .25, .5, .75, 1]); finish(ax, x=False, y=False); ax.legend(loc="upper left", fontsize=LEG - .5, handlelength=1.1, labelspacing=.25, borderaxespad=0)
def panel_c(ax):
    for i, g in enumerate(GAS + ["mean"]):
        for p, off, m in (("level", -.17, "o"), ("response", .17, "D")):
            a, b = [D[s, "Stack", p][GAS].mean() if g == "mean" else D[s, "Stack", p, g] for s in ("random", "group")]; ax.plot([i + off] * 2, [a, b], color=GREY, lw=3, zorder=1)
            ax.scatter([i + off], [a], s=56, marker=m, color=SEM["random"], edgecolor=INK, lw=.8, zorder=3); ax.scatter([i + off], [b], s=56, marker=m, color=SEM["loso"], edgecolor=INK, lw=.8, zorder=3)
    ax.axhline(0, color=INK, lw=.9); ax.axvline(3.5, color=INK, lw=.9, ls=(0, (1, 2))); ax.set_xticks(range(5)); ax.set_xticklabels([GAS_LABEL[g] for g in GAS + ["mean"]]); ax.set_ylim(-.25, 1.55); finish(ax, None, "Component R$^2$", x=False); ax.set_yticks([0, .25, .5, .75, 1]); finish(ax, x=False, y=False)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=INK, label="Level"), Line2D([], [], ls="", marker="D", ms=6.5, mfc="white", mec=INK, label="Response"), Line2D([], [], ls="", marker="s", ms=8, mfc=SEM["random"], mec=INK, label="Random"), Line2D([], [], ls="", marker="s", ms=8, mfc=SEM["loso"], mec=INK, label="Leave-series-out")], ncol=2, loc="upper left", fontsize=LEG - .5, handletextpad=.2, columnspacing=1, borderaxespad=0)
def panel_d(ax):
    for i, g in enumerate(GAS):
        for s, off in (("random", -.2), ("group", .2)):
            e = 1 - D[s, "Stack", "total", g]; l = D[s, "Stack", "level_share_of_error", g] * e; ax.bar(i + off, l, .38, color=SEM["random" if s == "random" else "loso"], ec=INK, lw=.9); ax.bar(i + off, e - l, .38, bottom=l, color="white", ec=INK, lw=.9, hatch="////"); ax.text(i + off, e + .015, f"{l / e:.0%}", ha="center", fontsize=TXT - 1.2, fontweight="bold", color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([GAS_LABEL[g] for g in GAS]); ax.set_ylim(0, 1.45); finish(ax, None, "Error / total variance", x=False, n=4)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=SEM["random"], ec=INK, label="Level error, random"), plt.Rectangle((0, 0), 1, 1, fc=SEM["loso"], ec=INK, label="Level error, leave-series-out"), plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="////", label="Response error")], loc="upper left", fontsize=LEG - .5, handlelength=1.1, labelspacing=.25, borderaxespad=0)
Z = pd.read_csv(RES / "final_zeroshot_oof_group.csv").groupby("row")[[f"Stack|{t}" for t in GAS]].mean().to_numpy(); gm = lambda a: pd.DataFrame(a).groupby(G).transform("mean").to_numpy()
def panel_e(ax, t, part):
    j = GAS.index(t)
    if part == "level": a, b = pd.Series(Y[:, j]).groupby(G).mean(), pd.Series(Z[:, j]).groupby(G).mean(); n = pd.Series(G).value_counts().sort_index(); hi = max(a.max(), b.max()) * 1.07; lo = 0; ax.scatter(a, b, s=n * 4 + 14, color=GAS_COL[t], edgecolor=INK, lw=.7, zorder=3)
    else: a, b = (Y - gm(Y))[:, j], (Z - gm(Z))[:, j]; hi = np.abs(a).max() * 1.05; lo = -hi; ax.scatter(a, b, s=15, color=GAS_COL[t], edgecolor=INK, lw=.45, zorder=3)
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1, ls=(0, (4, 3)), zorder=1); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); finish(ax, "Measured", "Predicted", n=4); ax.set_yticks([v for v in ax.get_xticks() if lo <= v <= hi]); ax.set_xticks(ax.get_yticks()); finish(ax, x=False, y=False); ax.text(.04, .97, GAS_LABEL[t], transform=ax.transAxes, ha="left", va="top", fontsize=LAB - .5, fontweight="bold", color=INK); return np.corrcoef(a, b)[0, 1]
def build():
    fig = plt.figure(figsize=(11, 11.2)); gs = fig.add_gridspec(3, 1, height_ratios=[1.12, 1.0, 1.95], hspace=.27); A = {}
    t = gs[0].subgridspec(1, 2, width_ratios=[1, 1.35], wspace=.22); m = gs[1].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=.22); b = gs[2].subgridspec(2, 4, wspace=.42, hspace=.40)
    for k, f, g in (("a", panel_a, t[0]), ("b", panel_b, t[1]), ("c", panel_c, m[0]), ("d", panel_d, m[1])): A[k] = fig.add_subplot(g); f(A[k])
    for r, p in enumerate(("level", "response")):
        for i, g in enumerate(GAS):
            ax = fig.add_subplot(b[r, i]); c = panel_e(ax, g, p); print(p, g, "r", round(c, 2)); A[("e" if r == 0 else "f") if i == 0 else f"{p}{g}"] = ax; ax.set_ylabel(("Predicted series mean" if r == 0 else "Predicted deviation") if i == 0 else "", fontweight="bold", fontsize=LAB, color=INK); ax.set_xlabel("Measured series mean" if r == 0 else "Measured deviation", fontweight="bold", fontsize=LAB, color=INK)
    letters(fig, A, [["a", "b"], ["c", "d"], ["e"], ["f"]]); return fig
if __name__ == "__main__":
    save(build(), FOLDER)
    if "sub" in sys.argv:
        for n, f, s in (("a", panel_a, (4.4, 3.8)), ("b", panel_b, (5.6, 3.8)), ("c", panel_c, (5, 3.6)), ("d", panel_d, (4.8, 3.6))): standalone(FOLDER, n, f, s)
        for p, l in (("level", "e"), ("response", "f")):
            for g in GAS: standalone(FOLDER, f"{l}_{g}", panel_e, (3, 2.9), t=g, part=p)
