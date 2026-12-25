"""Style of all figures (Figs 1-6 and S1-S10): drawn at the printed width of 146 mm with 8 pt regular Arial.

All positions are given in mm from the upper left corner of the canvas, so nothing is rescaled after drawing. The colours
come from figstyle.py."""
import os
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from figstyle import FIGDIR, GAS_COL, GAS_LABEL, GREY, INK, PAL, REGIMES, SEM, div_cmap, seq_cmap  # noqa: F401
from matplotlib.ticker import MaxNLocator

W, FS, LET, LW = 146.0, 8, 10, .75
DASH, DOT = (0, (4, 3)), (0, (1, 2))
plt.rcParams.update({"font.size": FS, "font.weight": "normal", "axes.labelweight": "normal", "axes.titleweight": "normal", "axes.titlesize": FS, "axes.labelsize": FS,
                     "legend.fontsize": FS, "legend.title_fontsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.linewidth": LW, "hatch.linewidth": .5,
                     "legend.handletextpad": .4, "legend.labelspacing": .22, "legend.columnspacing": 1.1, "legend.borderaxespad": 0, "legend.borderpad": 0, "legend.handlelength": 1.3, "legend.handleheight": .8,
                     "text.color": INK, "axes.labelcolor": INK, "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial", "mathtext.default": "rm"})
CAL = "Calibration runs, $\\it{k}$"
MAIN, IND = "Main compilation", "Independent compilation"


class Canvas:
    """Figure of fixed size; ax() and letter() take mm from the upper left corner."""
    def __init__(self, height):
        self.h, self.fig, self.boxes = height, plt.figure(figsize=(W / 25.4, height / 25.4)), {}

    def ax(self, x, y, w, h, **kw): return self.fig.add_axes([x / W, 1 - (y + h) / self.h, w / W, h / self.h], **kw)

    def letter(self, s, x, y, box=None):
        """Panel letter; box = (x0, y0, x1, y1) is the area exported as the single panel."""
        self.fig.text(x / W, 1 - y / self.h, s, fontsize=LET, ha="left", va="top", color=INK)
        if box: self.boxes[s] = box

    def text(self, x, y, s, **kw): return self.fig.text(x / W, 1 - y / self.h, s, **{**dict(fontsize=FS, ha="center", va="top", color=INK), **kw})

    def legend(self, handles, x, y, labels=None, loc="upper left", **kw):
        return self.fig.legend(handles=handles, loc=loc, bbox_to_anchor=(x / W, 1 - y / self.h), **({"labels": labels} if labels else {}), **kw)

    def save(self, folder):
        out, sub = FIGDIR / folder, bool(os.environ.get("SUB") and self.boxes); (out / "subfigures" if sub else out).mkdir(parents=True, exist_ok=True); dpi = int(os.environ.get("DPI", "600"))
        for e in ("png", "pdf"):
            self.fig.savefig(out / f"{folder}.{e}", dpi=dpi, facecolor="white")
            if sub:
                for k, (a, b, c, d) in self.boxes.items(): self.fig.savefig(out / "subfigures" / f"{folder.split('_')[0]}_{k}.{e}", dpi=dpi, facecolor="white", bbox_inches=Bbox([[a / 25.4, (self.h - d) / 25.4], [c / 25.4, (self.h - b) / 25.4]]))
        plt.close(self.fig)


def finish(ax, xlabel=None, ylabel=None, n=5, x=True, y=True):
    if x: ax.xaxis.set_major_locator(MaxNLocator(nbins=n))
    if y: ax.yaxis.set_major_locator(MaxNLocator(nbins=n))
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(INK)
    ax.tick_params(which="major", width=LW, length=2.6, pad=2, colors=INK, labelsize=FS); ax.tick_params(which="minor", length=0)
    if xlabel is not None: ax.set_xlabel(xlabel, labelpad=2)
    if ylabel is not None: ax.set_ylabel(ylabel, labelpad=2)


def gas_axis(ax, gases):
    ax.set_xticks(range(len(gases))); ax.set_xticklabels([GAS_LABEL[g] for g in gases])
