"""Figs S1-S10, drawn at the printed width of 146 mm (style in figstyle_main.py).  python figs_supplementary.py [S1 S2 ...]"""
import sys
import numpy as np, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import GAS, PHASE, RES, load_syngas
from figstyle_main import *
XL, XR, PW = 12.5, 87.5, 56.5  # left edges and width (mm) of panels placed two per row
PC = {"Char": GREY, "Tar": PAL[0], "Gas": PAL[2]}  # products
KEY = lambda c, m, l, s=4.6: Line2D([], [], ls="", marker=m, ms=s, mfc=c, mec=INK, mew=.6, label=l)
LINE = lambda c, l, m="o", s=4.6, ls="-": Line2D([], [], color=c, lw=1.6, ls=ls, marker=m, ms=s, mec=INK, mew=.6, label=l)
FACE = lambda c, l, **kw: Patch(fc=c, ec=INK, lw=.6, label=l, **kw)
def curve(ax, x, y, c, m="o", ms=4.6, lw=1.6, **kw): ax.plot(x, y, color=c, lw=lw, marker=m, ms=ms, mec=INK, mew=.6, **kw)
def interval(ax, v, lo, hi, y, c, m, s=21, **kw): ax.plot([lo, hi], [y, y], color=INK, lw=.8, zorder=2); ax.scatter([v], [y], s=s, marker=m, color=c, edgecolor=INK, lw=.6, zorder=3, **kw)
def grid4(C, tops, h, letters="abcd"):
    """Four panels in two rows with their letters."""
    A = []
    for i, k in enumerate(letters): x, y = (XL, XR)[i % 2], tops[i // 2]; C.letter(k, x - XL if i % 2 == 0 else x - 13, y - 3.5); A.append(C.ax(x, y, PW, h))
    return A
def s1():
    d = load_syngas(); nC, nH, nO, nS = d.C * 10 / 12.011, d.H * 10 / 1.008 + d.SB * 1000 / 18.015 * 2, d.O * 10 / 15.999, d.S * 10 / 32.06; o2 = (nC + d.H * 10 / 1.008 / 4 + nS - nO / 2).clip(lower=0); nO = nO + d.SB * 1000 / 18.015 + 2 * d.ER * o2
    P = [("Carbon", nC, d.CH4 + d.CO2 + d.CO), ("Hydrogen", nH, 2 * d.H2 + 4 * d.CH4), ("Oxygen", nO, d.CO + 2 * d.CO2)]; ok = d.admissible.to_numpy(); C = Canvas(122.5); A = grid4(C, (8.5, 67.5), 45)
    for a, (n, x, y) in zip(A, P):
        a.scatter(x[ok], y[ok], s=11, color=PAL[3], edgecolor=INK, lw=.35, zorder=2); a.scatter(x[~ok], y[~ok], s=14, marker="^", color=PAL[0], edgecolor=INK, lw=.4, zorder=3); h = min(x.max() * 1.05, y.max() * 1.08); a.plot([0, h], [0, h], color=INK, lw=.7, ls=DASH); a.set_xlim(0, x.max() * 1.05); a.set_ylim(0, y.max() * 1.08); finish(a, f"{n} supplied (mol/kg)", f"{n} in gas (mol/kg)")
    C.legend([KEY(PAL[3], "o", f"Retained runs ({ok.sum()})", 3.6), KEY(PAL[0], "^", f"Excluded runs ({(~ok).sum()})", 4)], XL, .8, ncol=2, handletextpad=.1)
    print("oxygen excess >5% among retained", int(((d.CO + 2 * d.CO2)[ok] > 1.05 * nO[ok]).sum())); s = d[ok].groupby("feed_id").agg(n=("T", "size"), c=("cond_id", "nunique")).sort_values(["n", "c"], ascending=False).reset_index(); a = A[3]; r = range(1, len(s) + 1)
    a.vlines(r, 0, s.n, color=GREY, lw=1.3); a.scatter(r, s.n, s=15, color=PAL[3], edgecolor=INK, lw=.45, label="Runs", zorder=3); a.scatter(r, s.c, s=13, marker="D", color="white", edgecolor=INK, lw=.55, label="Distinct conditions", zorder=4); a.axhline(4, color=INK, lw=.7, ls=DASH); a.set_yscale("log"); a.set_ylim(.8, 55); a.set_yticks([1, 3, 10, 30]); a.set_yticklabels(["1", "3", "10", "30"]); a.set_yticks([], minor=True); a.set_xlim(0, len(s) + 1); a.set_xticks([1, 10, 20, 30]); finish(a, "Retained series (ranked)", "Count", x=False, y=False); a.legend(loc="upper right", handletextpad=.1); return C
def s2():
    r = pd.read_csv(RES / "syngas_calib_series.csv"); v = pd.read_csv(RES / "final_varcomp.csv").query("model == 'Stack'").groupby("target")[["s2_within", "s2_between"]].mean(); g = pd.read_csv(RES / "eb_gain_vs_icc.csv"); C = Canvas(124); C.letter("a", 0, 0); C.letter("b", XR - 13, 0); C.letter("c", 0, 62.5); a, b, c = C.ax(XL, 3.5, PW, 47), C.ax(XR, 3.5, PW, 47), C.ax(XL, 66, 84, 48.5)
    p = pd.concat([r[(r.rule == "stack") & (r.k == 0)], r[(r.rule == "stack EB") & (r.k > 0)]]).pivot(index="series", columns="k", values="mean"); [a.plot(p.columns, q, color=PAL[7], lw=.8, marker="o", ms=2.6, mec=INK, mew=.35) for _, q in p.iterrows()]; curve(a, p.columns, p.median(), PAL[4], ms=5.4, lw=2.2, label="Median of 17 series"); a.set_xticks(range(4)); a.set_ylim(0, None); finish(a, CAL, "Standardised RMSE", x=False); a.legend(loc="upper right")
    k = np.linspace(0, 5, 200)
    for t in GAS: l = v.s2_within[t] / v.s2_between[t]; b.plot(k, k / (k + l), color=GAS_COL[t], lw=1.6, label=GAS_LABEL[t]); b.plot([1], [1 / (1 + l)], marker="o", ms=4.6, color=GAS_COL[t], mec=INK, mew=.6)
    b.set_ylim(0, 1.02); b.set_xlim(0, 5); finish(b, CAL, "Shrinkage weight"); b.legend(loc="lower right", ncol=2, handlelength=1.6)
    g = g[g.set.isin(["final", "phase"])]; col = {**GAS_COL, **PC}; mk = {1: "o", 2: "s", 3: "D"}
    for q in g.itertuples(): c.scatter(q.pred, q.mse_red, s=26, marker=mk[q.k], color=col[q.target], edgecolor=INK, lw=.6, zorder=3)
    h = max(g.pred.max(), g.mse_red.max()) * 1.1; c.plot([0, h], [0, h], color=INK, lw=.7, ls=DASH); c.axhline(0, color=INK, lw=.6); finish(c, "Expected gain from shrinkage", "Observed gain from shrinkage")
    C.legend([FACE(col[t], GAS_LABEL.get(t, t)) for t in col if t in set(g.target)], 104, 68, ncol=2); C.legend([KEY("white", m, f"$\\it{{k}}$ = {n}") for n, m in mk.items()], 104, 88, handletextpad=.1); print("EB gain r", np.corrcoef(g.pred, g.mse_red)[0, 1], len(g)); return C
def s3():
    d = load_syngas(admissible=True); e = pd.read_csv(RES / "eq_syngas_adm_nasa7.csv"); mk = {"Pyrolysis": ("o", PAL[0]), "Steam": ("s", PAL[2]), "Air": ("D", PAL[4]), "Air-steam": ("^", PAL[5])}; C = Canvas(132.5); T = ["0.01", "0.1", "1", "10", "100"]
    for a, t in zip(grid4(C, (8.5, 72.5), 50), GAS):
        for r, (m, c) in mk.items(): k = (d.regime == r).to_numpy(); a.scatter(e[f"eq_{t}"][k].clip(lower=.01), d[t][k].clip(lower=.01), s=10, marker=m, color=c, edgecolor=INK, lw=.35)
        a.plot([.008, 130], [.008, 130], color=INK, lw=.7, ls=DASH); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(.008, 130); a.set_ylim(.008, 130); [f([.01, .1, 1, 10, 100]) for f in (a.set_xticks, a.set_yticks)]; a.set_xticklabels(T); a.set_yticklabels(T); a.minorticks_off(); finish(a, "Equilibrium (mol/kg)", "Measured (mol/kg)", x=False, y=False); r2 = 1 - ((d[t] - e[f"eq_{t}"]) ** 2).sum() / ((d[t] - d[t].mean()) ** 2).sum(); a.text(.03, .98, f"{GAS_LABEL[t]}, R$^2$ = {r2:.1f}".replace("-", "\u2212"), transform=a.transAxes, va="top")
    C.legend([KEY(c, m, r.replace("-", "\u2013"), 4) for r, (m, c) in mk.items()], XL, .8, ncol=4, handletextpad=.1); return C
NM = {"GBDT": "Gradient boosting", "RF": "Random forest", "ExtraTrees": "Extremely randomised trees", "HistGB": "Histogram gradient boosting", "DT": "Decision tree", "LR": "Linear regression", "KNN": "Nearest neighbours", "MLP": "Neural network", "KRR": "Kernel ridge", "SVR": "Support vector", "GPR": "Gaussian process", "PLS": "Partial least squares", "BayesRidge": "Bayesian ridge", "ElasticNet": "Elastic net"}
def s4():
    b = pd.read_csv(RES / "bench_pooled_summary_adm.csv").query("feat == 'raw'"); p = {s: b[b.scheme == s].set_index("model") for s in ("random", "group")}; o = p["random"].sort_values("meanR2", ascending=False).index; C4 = GAS + ["meanR2"]; M = np.hstack([p["random"].loc[o, C4], p["group"].loc[o, C4]]); D = pd.read_csv(RES / "syngas_decomp.csv").query("model == 'Stack' and part == 'total'").groupby(["scheme", "target"]).value.mean(); M = np.vstack([M, [*[D["random", g] for g in GAS], D["random"].mean(), *[D["group", g] for g in GAS], D["group"].mean()]]); nm = list(o) + ["Super learner"]
    C = Canvas(188.5); C.letter("a", 0, 0); a = C.ax(41, 5, 104.5, 103.5); a.imshow(np.clip(M, -1, 1), cmap=div_cmap(), vmin=-1, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): a.text(j, i + .04, (f"{M[i, j]:.2f}" if M[i, j] > -9.95 else f"{M[i, j]:.1f}").replace("-", "\u2212"), ha="center", va="center")
    a.set_yticks(range(len(nm))); a.set_yticklabels([NM.get(n, n) for n in nm]); a.set_xticks(range(10)); a.set_xticklabels([GAS_LABEL[g] for g in GAS + ["mean"]] * 2); a.axvline(4.5, color=INK, lw=1); a.axhline(len(nm) - 1.5, color=INK, lw=.8); finish(a, x=False, y=False); [C.text(41 + 10.45 * x, .8, t) for x, t in ((2.5, "Random cross-validation"), (7.5, "Leave-series-out cross-validation"))]
    w = pd.read_csv(RES / "final_stack_weights_group.csv", index_col=0); B = ["CatBoost", "LightGBM", "XGBoost", "ExtraTrees", "RF", "KRR", "SVR", "GPR"]; C.letter("b", 0, 115.5); C.legend([FACE(c, NM.get(n, n)) for c, n in zip(PAL, B)], XL, 116.3, ncol=4, columnspacing=1.6)
    for i, g in enumerate(GAS):
        x = C.ax((XL, XR)[i % 2], (129.5, 159.5)[i // 2], PW, 19.5); t = w.pivot_table(index="outer", columns=w.index, values=g)[B]; bot = np.zeros(len(t))
        for c, n in zip(PAL, B): x.bar(range(1, len(t) + 1), t[n], bottom=bot, color=c, ec=INK, lw=.4, width=.86); bot += t[n].to_numpy()
        x.set_ylim(0, 1); x.set_yticks([0, .5, 1]); x.set_yticklabels(["0", "0.5", "1"]); x.set_xlim(.3, len(t) + .7); x.set_xticks([1, 5, 10, 15]); finish(x, "Outer fold" if i > 1 else None, "Weight", x=False, y=False); x.set_title(GAS_LABEL[g], pad=5)
    return C
def s5():
    s = pd.read_csv(RES / "li2023_splits.csv"); C = Canvas(78); a = C.ax(XL, 7.5, 131.5, 64.5)
    for i, g in enumerate(GAS):
        v = s[(s.scheme == "random") & (s.target == g)].r2.to_numpy(); q = a.violinplot(v, positions=[i], widths=.6, showextrema=False)
        for b in q["bodies"]: b.set_facecolor(SEM["random"]); b.set_edgecolor(INK); b.set_alpha(1); b.set_linewidth(.7)
        a.plot([i - .13, i + .13], [np.median(v)] * 2, color=INK, lw=1.4); a.scatter([i], s[(s.scheme == "published") & (s.target == g)].r2, marker="*", s=95, color=PAL[6], edgecolor=INK, lw=.6, zorder=4); l = s[(s.scheme == "loso_admissible") & (s.target == g)].r2.to_numpy(); a.scatter(i + np.linspace(-.12, .12, len(l)), l, marker="D", s=22, color=SEM["loso"], edgecolor=INK, lw=.6, zorder=4)
    a.axhline(0, color=INK, lw=.6); gas_axis(a, GAS); a.set_ylim(-.6, 1.0); finish(a, None, "R$^2$, published model", x=False, y=False); a.set_yticks([-.5, 0, .5, 1]); a.yaxis.labelpad = 1; C.legend([KEY(PAL[6], "*", "Published split", 8), KEY(SEM["random"], "s", "50 random splits", 6), KEY(SEM["loso"], "D", "Leave-series-out, three partitions", 4.4)], XL, .8, ncol=3, handletextpad=.2, columnspacing=2.4); return C
def s6():
    S = pd.read_csv(RES / "phase_calib_summary.csv"); D = pd.read_csv(RES / "phase_decomp.csv").groupby(["scheme", "model", "part", "target"]).value.mean(); G2 = pd.read_csv(RES / "syngas_decomp.csv").groupby(["scheme", "model", "part", "target"]).value.mean(); I = pd.read_csv(RES / "phase_interval.csv"); C = Canvas(183); A = grid4(C, (3.5, 65), 46.5); C.letter("e", 0, 123); C.letter("f", XR - 13, 123); A += [C.ax(XL, 126.5, PW, 46.5), C.ax(XR + 8, 126.5, PW - 8, 46.5)]; a, b, c, e, f, g = A
    for r, z, l, col, m in (("stack EB", "stack", "Super learner, shrunk offset", SEM["calibrated"], "o"), ("linear EB", "linear EB", "Linear model, shrunk offset", SEM["linear"], "s"), ("carry-over", None, "Carry-over", SEM["carry"], "D")): x = S[(S.target == "mean") & ((S.rule == r) & (S.k > 0) | (S.rule == z) & (S.k == 0))].sort_values("k"); curve(a, x.k, x.r2, col, m, label=l)
    a.set_xticks(range(4)); a.set_ylim(-.3, 1.0); finish(a, CAL, "Mean R$^2$ of three products", x=False, y=False); a.set_yticks([-.2, 0, .2, .4, .6, .8, 1]); a.yaxis.labelpad = 1; a.legend(loc="lower right", borderaxespad=.4)
    for t in PHASE: x = pd.concat([S[(S.target == t) & (S.rule == "stack") & (S.k == 0)], S[(S.target == t) & (S.rule == "stack EB")]]).sort_values("k"); curve(b, x.k, x.r2, PC[t]); y = S[(S.target == t) & (S.rule == "carry-over")].sort_values("k"); curve(b, y.k, y.r2, PC[t], "D", 3.8, 1.2, ls=(0, (4, 2)))
    b.set_xticks(range(4)); b.set_ylim(.3, 1.0); finish(b, CAL, "R$^2$", x=False, y=False); b.set_yticks([.4, .6, .8, 1]); b.add_artist(b.legend(handles=[LINE(PC[t], t, None) for t in PHASE], loc="lower right", handlelength=1.4, borderaxespad=.4)); b.legend(handles=[LINE(INK, "Super learner", s=3.4), LINE(INK, "Carry-over", "D", 3, (0, (4, 2)))], loc="lower right", bbox_to_anchor=(.74, 0), handlelength=2.6, borderaxespad=.4)
    for i, t in enumerate(PHASE):
        for s, o in (("random", -.2), ("group", .2)): er = 1 - D[s, "Stack", "total", t]; l = D[s, "Stack", "level_share_of_error", t] * er; c.bar(i + o, l, .38, color=SEM["random" if s == "random" else "loso"], ec=INK, lw=.6); c.bar(i + o, er - l, .38, bottom=l, color="white", ec=INK, lw=.6, hatch="////"); c.text(i + o, er + .012, f"{l / er:.0%}", ha="center")
    c.set_xticks(range(3)); c.set_xticklabels(PHASE); c.set_ylim(0, .95); finish(c, None, "Error / total variance", x=False, y=False); c.set_yticks([0, .25, .5, .75]); c.legend(handles=[FACE(SEM["random"], "Level error, random"), FACE(SEM["loso"], "Level error, leave-series-out"), FACE("white", "Response error", hatch="////")], loc="upper left", bbox_to_anchor=(.03, 1))
    for t in PHASE: x = I[I.target == t]; y = x.assign(h=x.coverage * x.n).groupby("k")[["h", "n"]].sum(); curve(e, y.index, y.h / y.n, PC[t], label=t)
    e.axhline(.9, color=INK, lw=.7, ls=DASH); e.set_xticks(range(4)); e.set_ylim(.7, 1.0); finish(e, CAL, "Interval coverage", x=False, y=False); e.set_yticks([.7, .8, .9, 1]); e.legend(loc="lower right", handlelength=2, borderaxespad=.4)
    bs = {**{t: D["observed", "-", "between_share", t] for t in PHASE}, **{t: G2["observed", "-", "between_share", t] for t in GAS}}; dif = pd.concat([pd.read_csv(RES / f"{x}_calib_diff.csv") for x in ("syngas", "phase")]).query("a == 'stack EB' and b == 'carry-over' and k == 1 and target != 'mean'").set_index("target"); col = {**GAS_COL, **PC}
    for t, x in bs.items(): q = dif.loc[t]; f.plot([x, x], [q.lo, q.hi], color=INK, lw=.8, zorder=2); f.scatter([x], [q["diff"]], s=28, marker="o" if t in GAS else "s", color=col[t], edgecolor=INK, lw=.6, zorder=3, label=GAS_LABEL.get(t, t)); print(t, round(x, 3), round(q["diff"], 3), round(q.lo, 3), round(q.hi, 3))
    f.axhline(0, color=INK, lw=.7, ls=DASH); f.set_ylim(-.3, 1.6); finish(f, "Between-series share", "Gain over carry-over, $\\it{k}$ = 1", x=False, y=False); f.set_xticks([.75, .8, .85, .9, .95]); f.set_yticks([0, .5, 1, 1.5]); f.legend(ncol=3, loc="upper right", handletextpad=.1, columnspacing=.8)
    a = pd.read_csv(RES / "phase_calib_diff.csv").query("a == 'stack EB' and target == 'mean'"); R = [("carry-over", "Carry-over"), ("linear EB", "Linear model,\nshrunk offset"), ("stack naive", "Super learner,\nfull offset")]
    for i, (n, l) in enumerate(R):
        for k, m, o, z in ((1, "o", -.22, PAL[4]), (2, "s", 0, PAL[7]), (3, "D", .22, PAL[5])): q = a[(a.b == n) & (a.k == k)].iloc[0]; interval(g, q["diff"], q.lo, q.hi, i + o, z, m, label=f"$\\it{{k}}$ = {k}" if i == 0 else None)
    g.axvline(0, color=INK, lw=.7, ls=DASH); g.set_yticks(range(3)); g.set_yticklabels([l for _, l in R]); g.set_ylim(2.6, -.6); finish(g, "Gain in mean R$^2$", x=False, y=False); g.set_xticks([-.1, 0, .1, .2]); g.legend(loc="lower right", handletextpad=.1, borderaxespad=.4); return C
CASES = [("base", "Main analysis"), ("tol_1.00", "Element balance, no tolerance"), ("tol_1.10", "Element balance, 10% tolerance"), ("all_rows", "No element balance"), ("drop_series", "Series with excluded runs removed"), ("O_balance", "Oxygen balance added"), ("typical_feed", "Unusual compositions removed"), ("cond_mean", "Replicate runs averaged"), ("min_cond_5", "Five or more conditions"), ("steam_air_only", "Pyrolysis runs removed"), ("group_0.5", "Series threshold 0.5 wt%"), ("group_3", "Series threshold 3 wt%"), ("group_5", "Series threshold 5 wt%")]
def s7():
    T = {c: pd.read_csv(RES / f"sens_{c}.csv") for c, _ in CASES if (RES / f"sens_{c}.csv").exists()}; C = Canvas(101); RULE = [("carry-over", SEM["carry"], "D", "Carry-over"), ("linear", SEM["linear"], "s", "Linear model, shrunk offset"), ("learner", SEM["calibrated"], "o", "Extremely randomised trees, shrunk offset")]
    for j, k in enumerate((0, 1, 3)):
        a = C.ax(47.5 + j * 33, 10.5, 31.5, 80.5); [a.axhline(i, color="#E6E8EB", lw=.6, zorder=0) for i in range(len(CASES))]
        for i, (c, _) in enumerate(CASES):
            if c in T:
                for r, col, m, _l in RULE: q = T[c][(T[c].rule == r) & (T[c].k == k)]; a.scatter(q.r2, [i] * len(q), s=23 if m == "o" else 20, marker=m, color=col, edgecolor=INK, lw=.6, zorder=3)
        a.set_yticks(range(len(CASES))); a.set_yticklabels([l for _, l in CASES] if j == 0 else []); a.set_ylim(len(CASES) - .4, -.6); a.set_xlim(-1.1, 1.05); a.axvline(0, color=INK, lw=.7, ls=DASH); finish(a, "Mean R$^2$ of four gases", x=False, y=False); a.set_xticks([-1, -.5, 0, .5, 1]); a.set_xticklabels(["\u22121", "\u22120.5", "0", "0.5", "1"]); a.set_title(f"$\\it{{k}}$ = {k}", pad=3)
    C.legend([KEY(c, m, l, 4.8 if m == "o" else 4.4) for _, c, m, l in RULE], 145.5, .8, loc="upper right", ncol=3, handletextpad=.1, columnspacing=1.6); return C
def s8():
    I = pd.read_csv(RES / "syngas_interval.csv"); E = pd.read_csv(RES / "ext_interval.csv"); w = [c for c in E.columns if "width" in c][0]; C = Canvas(126); A = grid4(C, (11, 72), 44)
    for t in GAS:
        x = I[I.target == t]; y = x.assign(h=x.coverage * x.n).groupby("k").agg(h=("h", "sum"), n=("n", "sum"), w=("width", "mean")); z = E[E.target == t].sort_values("k")
        for a, u, v in ((A[0], y.index, y.h / y.n), (A[1], z.k, z.run_coverage), (A[2], y.index, y.w), (A[3], z.k, z[w])): curve(a, u, v, GAS_COL[t])
    for i, a in enumerate(A): a.set_xticks(range(4)); a.set_xlim(-.15, 3.15); a.set_title((MAIN, IND)[i % 2], pad=3); finish(a, CAL, ("Interval coverage", "Width / mean yield")[i // 2], x=False, y=False); a.set_ylim(*((.8, 1.01), (0, 9.2))[i // 2]); a.set_yticks(([.8, .85, .9, .95, 1], [0, 2, 4, 6, 8])[i // 2])
    for a in A[:2]: a.axhline(.9, color=INK, lw=.7, ls=DASH)
    C.legend([LINE(GAS_COL[t], GAS_LABEL[t]) for t in GAS], XL, .8, ncol=4, handlelength=2, columnspacing=1.8); return C
def s9():
    d = load_syngas(admissible=True); C = Canvas(119.5)
    for a, t in zip(grid4(C, (3.5, 63.5), 46), GAS):
        g = d.groupby("cond_id")[t].agg(["size", "min", "max", "median"]); g = g[g["size"] > 1].sort_values("median").reset_index()
        for i, r in g.iterrows(): a.plot([i + 1] * 2, [r["min"], r["max"]], color=GREY, lw=1.9, zorder=1); h = d[d.cond_id == r.cond_id][t]; a.scatter([i + 1] * len(h), h, s=11, color=GAS_COL[t], edgecolor=INK, lw=.35, zorder=3)
        a.set_xticks([1, 10, 20, 27]); finish(a, "Input set (ranked)", f"{GAS_LABEL[t]} yield (mol/kg)", x=False, y=False); a.set_yticks(dict(H2=[0, 10, 20, 30, 40, 50], CH4=[0, 1, 2, 3, 4, 5], CO2=[0, 5, 10, 15, 20], CO=[0, 5, 10, 15])[t])
    print("input sets", len(g), "runs", int(g["size"].sum())); return C
def s10():
    M = pd.read_csv(RES / "main_response.csv"); d = pd.read_csv(RES / "dml_ate.csv"); C = Canvas(78)
    for j, (l, n, tk) in enumerate((("T", "T, +100 °C", [0, 2, 4, 6]), ("SB", "S/B, +0.5", [-1, 0, 1, 2, 3, 4, 5]), ("ER", "ER, +0.1", [-4, -2, 0, 2]))):
        a = C.ax(10 + j * 47, 12.5, 41, 55.5)
        for i, g in enumerate(GAS): q = M[(M.lever == l) & (M.outcome == g)].iloc[0]; z = d[(d.lever == l) & (d.outcome == g)].iloc[0]; interval(a, q.within, q.lo, q.hi, i - .23, PAL[3], "o", 24); interval(a, z.ATE, z.lo, z.hi, i, PAL[6], "s"); a.scatter([q.pooled], [i + .23], s=19, marker="D", color=PAL[0], edgecolor=INK, lw=.6, zorder=3)
        a.axvline(0, color=INK, lw=.7, ls=DASH); a.set_yticks(range(4)); a.set_yticklabels([GAS_LABEL[g] for g in GAS] if j == 0 else []); a.set_ylim(3.5, -.5); finish(a, "Change in yield (mol/kg)", x=False, y=False); a.set_xticks(tk); a.set_title(n, pad=3)
    C.legend([KEY(PAL[3], "o", "Within series", 4.8), KEY(PAL[6], "s", "Double machine learning"), KEY(PAL[0], "D", "Pooled regression", 4.4)], 10, .8, ncol=3, handletextpad=.1, columnspacing=2.4); return C
NAME = dict(S1="FigS1_element_balance", S2="FigS2_shrinkage", S3="FigS3_equilibrium", S4="FigS4_learners", S5="FigS5_published_model", S6="FigS6_products", S7="FigS7_sensitivity", S8="FigS8_intervals", S9="FigS9_replicates", S10="FigS10_operating_slopes")
if __name__ == "__main__":
    for k in (sys.argv[1:] or NAME): globals()[k.lower()]().save(NAME[k]); print("saved", k)
