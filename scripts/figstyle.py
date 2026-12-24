"""Plotting conventions shared by all figures.

Semantic colours: random cross-validation = blue, leave-series-out / no calibration = pink, super learner after
calibration = purple, linear model = yellow, carry-over = teal, Gibbs equilibrium = green."""
from pathlib import Path
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

PAL = ["#DF9E9B", "#99BADF", "#D8E7CA", "#99CDCE", "#999ACD", "#FFD0E9", "#F6D58B", "#C7A3CC"]
INK, GREY = "#30343B", "#C9CDD3"
plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial", "DejaVu Sans"], "axes.unicode_minus": True, "axes.linewidth": 1.3,
                     "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.8, "mathtext.fontset": "custom", "mathtext.rm": "Arial:bold", "mathtext.it": "Arial:italic:bold", "mathtext.bf": "Arial:bold", "mathtext.default": "rm"})
TICK, LAB, LEG, TXT = 10.5, 12, 10.2, 10.2
GAS_LABEL = {"H2": "H$_2$", "CH4": "CH$_4$", "CO2": "CO$_2$", "CO": "CO", "mean": "Mean"}
GAS_COL = {"H2": PAL[1], "CH4": PAL[3], "CO2": PAL[6], "CO": PAL[7]}
SEM = {"random": PAL[1], "loso": PAL[0], "calibrated": PAL[4], "linear": PAL[6], "carry": PAL[3], "equilibrium": PAL[2]}
REGIMES = ["Pyrolysis", "Steam", "Air", "Air-steam"]
FIGDIR = Path(__file__).resolve().parents[1] / "figures"


def seq_cmap(c0, c1, name="seq"): return LinearSegmentedColormap.from_list(name, [c0, c1])
def div_cmap(neg=PAL[0], pos=PAL[1], name="div"): return LinearSegmentedColormap.from_list(name, [neg, "#FFFFFF", pos])


def finish(ax, xlabel=None, ylabel=None, n=5, x=True, y=True, tick=TICK, lab=LAB):
    if x: ax.xaxis.set_major_locator(MaxNLocator(nbins=n))
    if y: ax.yaxis.set_major_locator(MaxNLocator(nbins=n))
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(INK)
    ax.tick_params(which="major", width=1.2, length=5, colors=INK, labelsize=tick); ax.tick_params(which="minor", width=0.9, length=3, colors=INK)
    for t in ax.get_xticklabels() + ax.get_yticklabels(): t.set_fontweight("bold"); t.set_fontsize(tick)
    if xlabel is not None: ax.set_xlabel(xlabel, fontweight="bold", fontsize=lab, labelpad=4, color=INK)
    if ylabel is not None: ax.set_ylabel(ylabel, fontweight="bold", fontsize=lab, labelpad=4, color=INK)


def style_axis(ax, xlabel=None, ylabel=None, tick_size=TICK, label_size=LAB): finish(ax, xlabel, ylabel, x=False, y=False, tick=tick_size, lab=label_size)


def letters(fig, axes, rows, size=15, dx=0.004, dy=0.004):
    """Lower-case panel letters outside each panel; one letter height per row."""
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    for row in rows:
        bb = {k: axes[k].get_tightbbox(r).transformed(fig.transFigure.inverted()) for k in row}; top = max(b.y1 for b in bb.values())
        for k in row: fig.text(bb[k].x0 - dx, top + dy, k[0], fontsize=size, fontweight="bold", ha="right", va="bottom", color=INK)


def save(fig, folder):
    out = FIGDIR / folder; out.mkdir(parents=True, exist_ok=True); fig.savefig(out / f"{folder}.png", dpi=int(os.environ.get("DPI", "600")), bbox_inches="tight", facecolor="white"); fig.savefig(out / f"{folder}.pdf", bbox_inches="tight", facecolor="white"); plt.close(fig)


def standalone(folder, name, fn, size=(4.2, 3.6), **kw):
    sub = FIGDIR / folder / "subfigures"; sub.mkdir(parents=True, exist_ok=True); f, ax = plt.subplots(figsize=size); fn(ax, **kw); f.tight_layout()
    for e in ("png", "pdf"): f.savefig(sub / f"{folder.split('_')[0]}_{name}.{e}", dpi=600, facecolor="white", bbox_inches="tight")
    plt.close(f)
