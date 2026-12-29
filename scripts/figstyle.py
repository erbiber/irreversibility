import os, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)


def apply_figure_style(sizes=(9, 8, 7)):
    a, b, c = sizes
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": a,
            "axes.labelsize": a,
            "axes.titlesize": a,
            "axes.titlelocation": "left",
            "axes.linewidth": 0.6,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.fontsize": b,
            "legend.frameon": False,
            "patch.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.dpi": 400,
            "xtick.labelsize": c,
            "ytick.labelsize": c,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(
        dx,
        dy,
        letter,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=plt.rcParams["font.size"] + 1,
        va="bottom",
        ha="left",
    )
