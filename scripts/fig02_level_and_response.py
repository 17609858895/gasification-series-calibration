"""Fig. 2  What random cross-validation measures.  a 22 learners under both schemes; b super learner against the mean of
the same series; c level and response R2; d share of the squared error; e, f series means and within-series deviations."""
import numpy as np, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from common import GAS, RES, load_syngas
from figstyle_main import *
FOLDER = "Fig02_level_and_response"; d = load_syngas(admissible=True); Y, G = d[GAS].to_numpy(float), d.feed_id.to_numpy(); D = pd.read_csv(RES / "syngas_decomp.csv").groupby(["scheme", "model", "part", "target"]).value.mean(); G5 = GAS + ["mean"]
FAM = {"Tree ensemble": ("LightGBM XGBoost RF GBDT CatBoost ExtraTrees Bagging HistGB AdaBoost".split(), PAL[3], "o"), "Kernel": ("SVR GPR KRR".split(), PAL[4], "D"), "Linear": ("LR ElasticNet Lasso Ridge BayesRidge PLS Huber".split(), PAL[6], "s"), "Other": ("KNN DT MLP".split(), PAL[7], "^")}
BOX = lambda c, l, h=None: Rectangle((0, 0), 1, 1, fc=c, ec=INK, lw=.7, label=l, hatch=h)
def panel_a(ax):
    b = pd.read_csv(RES / "bench_pooled_summary_adm.csv").query("feat == 'raw'").pivot(index="model", columns="scheme", values="meanR2")
    for f, (m, c, k) in FAM.items(): ax.scatter(b.random[m], b.group[m], s=20, color=c, marker=k, edgecolor=INK, lw=.6, label=f, zorder=3)
    ax.scatter([D["random", "Stack", "total"].mean()], [D["group", "Stack", "total"].mean()], s=62, marker="*", color=PAL[0], edgecolor=INK, lw=.6, label="Super learner", zorder=4); ax.axhline(0, color=INK, lw=.6); ax.plot([.42, .95], [.42, .95], color=INK, lw=.7, ls=DASH); ax.text(.60, .70, "1:1", ha="right", va="center")
    ax.set_xlim(.42, .93); ax.set_ylim(-1.4, 1.0); finish(ax, "R$^2$, random cross-validation", "R$^2$, leave-series-out", y=False); ax.set_yticks([-1, -.5, 0, .5, 1]); ax.legend(loc="lower center", bbox_to_anchor=(.46, .02), handletextpad=.1); return len(b)
def panel_b(ax):
    s = [("Super learner, random", D["random", "Stack", "total"], SEM["random"]), ("Mean of the same series, random", D["random", "Series look-up", "total"], GREY), ("Super learner, leave-series-out", D["group", "Stack", "total"], SEM["loso"])]; x = np.arange(5)
    for i, (l, v, c) in enumerate(s): h = list(v[GAS]) + [v[GAS].mean()]; ax.bar(x + (i - 1) * .27, h, .27, color=c, ec=INK, lw=.7, label=l)
    ax.axvline(3.5, color=INK, lw=.6, ls=DOT); gas_axis(ax, G5); ax.set_ylim(0, 1.0); finish(ax, None, "R$^2$", x=False, y=False); ax.set_yticks([0, .25, .5, .75, 1]); return s
def panel_c(ax):
    for i, g in enumerate(G5):
        for p, off, m in (("level", -.17, "o"), ("response", .17, "D")):
            a, b = [D[s, "Stack", p][GAS].mean() if g == "mean" else D[s, "Stack", p, g] for s in ("random", "group")]; ax.plot([i + off] * 2, [a, b], color=GREY, lw=1.8, zorder=1)
            ax.scatter([i + off], [a], s=22, marker=m, color=SEM["random"], edgecolor=INK, lw=.6, zorder=3); ax.scatter([i + off], [b], s=22, marker=m, color=SEM["loso"], edgecolor=INK, lw=.6, zorder=3)
    ax.axhline(0, color=INK, lw=.6); ax.axvline(3.5, color=INK, lw=.6, ls=DOT); gas_axis(ax, G5); ax.set_ylim(-.12, 1.06); finish(ax, None, "Component R$^2$", x=False, y=False); ax.set_yticks([0, .25, .5, .75, 1])
def panel_d(ax):
    for i, g in enumerate(GAS):
        for s, off in (("random", -.2), ("group", .2)):
            e = 1 - D[s, "Stack", "total", g]; l = D[s, "Stack", "level_share_of_error", g] * e; ax.bar(i + off, l, .38, color=SEM["random" if s == "random" else "loso"], ec=INK, lw=.7); ax.bar(i + off, e - l, .38, bottom=l, color="white", ec=INK, lw=.7, hatch="////"); ax.text(i + off, e + .02, f"{l / e:.0%}", ha="center", fontsize=FS)
    gas_axis(ax, GAS); ax.set_ylim(0, 1.06); finish(ax, None, "Error / total variance", x=False, y=False); ax.set_yticks([0, .25, .5, .75, 1])
Z = pd.read_csv(RES / "final_zeroshot_oof_group.csv").groupby("row")[[f"Stack|{t}" for t in GAS]].mean().to_numpy(); gm = lambda a: pd.DataFrame(a).groupby(G).transform("mean").to_numpy()
TK = {"level": {"H2": [0, 20, 40], "CH4": [0, 2, 4], "CO2": [0, 10, 20], "CO": [0, 5, 10, 15]}, "response": {"H2": [-15, 0, 15], "CH4": [-2, 0, 2], "CO2": [-10, 0, 10], "CO": [-5, 0, 5]}}
def panel_e(ax, t, part):
    j = GAS.index(t)
    if part == "level": a, b = pd.Series(Y[:, j]).groupby(G).mean(), pd.Series(Z[:, j]).groupby(G).mean(); n = pd.Series(G).value_counts().sort_index(); hi = max(a.max(), b.max()) * 1.07; lo = -.05 * hi; ax.scatter(a, b, s=(n * 4 + 14) * .32, color=GAS_COL[t], edgecolor=INK, lw=.5, zorder=3)
    else: a, b = (Y - gm(Y))[:, j], (Z - gm(Z))[:, j]; hi = np.abs(a).max() * 1.05; lo = -hi; ax.scatter(a, b, s=6, color=GAS_COL[t], edgecolor=INK, lw=.3, zorder=3)
    ax.plot([lo, hi], [lo, hi], color=INK, lw=.7, ls=DASH, zorder=1); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); finish(ax, x=False, y=False); k = [v for v in TK[part][t] if lo <= v <= hi]; ax.set_xticks(k); ax.set_yticks(k); ax.text(.05, .98, GAS_LABEL[t], transform=ax.transAxes, ha="left", va="top"); return round(hi, 2), round(np.corrcoef(a, b)[0, 1], 2)
def build():
    H = 180; C = Canvas(H); C.letter("a", 0, 0, (0, 0, 60, 51)); panel_a(C.ax(12.5, 2, 45.5, 40)); C.letter("b", 63, 0, (63, 0, W, 51)); ax = C.ax(74, 13, 71.5, 33); s = panel_b(ax); C.legend([BOX(c, l) for l, _, c in s], 76, .8)
    C.letter("c", 0, 55, (0, 55, 73, 104)); panel_c(C.ax(13.5, 64, 57, 34)); C.legend([Line2D([], [], ls="", marker=m, ms=z, mfc=c, mec=INK, mew=.6, label=l) for l, m, z, c in (("Level", "o", 4.6, "white"), ("Response", "D", 4.2, "white"), ("Random", "s", 5.2, SEM["random"]), ("Leave-series-out", "s", 5.2, SEM["loso"]))], 14, 54.5, ncol=2, handletextpad=.1)
    C.letter("d", 76, 55, (76, 55, W, 104)); panel_d(C.ax(88, 67.5, 57.5, 30.5)); C.legend([BOX(SEM["random"], "Level error, random"), BOX(SEM["loso"], "Level error, leave-series-out"), BOX("white", "Response error", "////")], 89.5, 54.5)
    for r, (p, y) in enumerate((("level", 107), ("response", 144.5))):
        C.letter("ef"[r], 0, y - .5, (0, y - .5, W, y + 37))
        for i, g in enumerate(GAS):
            ax = C.ax(12.5 + i * 35.6, y, 26.2, 26.2); print(p, g, panel_e(ax, g, p)); ax.yaxis.set_tick_params(pad=1.5)
            if i == 0: ax.set_ylabel("Predicted mean" if r == 0 else "Predicted deviation", labelpad=1 if r else 5)
            ax.set_xlabel("Measured mean" if r == 0 else "Measured deviation", labelpad=1.5)
    return C
if __name__ == "__main__":
    build().save(FOLDER)
