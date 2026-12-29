import json, os, glob as _glob, numpy as np
from figstyle import *
import matplotlib.pyplot as plt

apply_figure_style(sizes=(10, 9, 8))
R = json.load(open("results/RV10.json"))
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.8), layout="constrained", width_ratios=[1, 1.25])
t = np.linspace(0, 2, 500)
w = lambda p, k=1: k * (np.sin(2 * np.pi * t) + 0.28 * np.sin(4 * np.pi * t + p))
a = ax[0]
for i, (y, c, l) in enumerate(
    (
        (w(0), "#333", "As recorded"),
        (w(0)[::-1], "#0F7C86", "Reversed in time"),
        (w(np.pi), "#C8641B", "Harmonic inverted"),
    )
):
    a.plot(t, y - 3.4 * i, color=c, lw=1.6)
    a.text(0, 1.35 - 3.4 * i, l, color=c, fontsize=9)
a.set_ylim(-8.4, 2.4)
a.set_axis_off()
K = np.arange(-7, 11)
for l, f, c, mk in (
    ("Adults, task", lambda x: x.get("g") == "YA", "#1F4E79", "o"),
    ("Rest 1, eyes closed", lambda x: x.get("d") == "R1" and x["t"] == "closed", "#0F7C86", "D"),
    ("Rest 2, eyes closed", lambda x: x.get("d") == "R2" and x["t"] == "closed", "#A0326B", "v"),
):
    S = 100 * np.array(
        [[np.nan if v is None else v for v in x["Oz"]["sw"]] for x in R if f(x) and "Oz" in x],
        float,
    )
    n = np.isfinite(S).sum(0)
    ax[1].errorbar(
        K,
        np.nanmean(S, 0),
        1.96 * np.nanstd(S, 0, ddof=1) / n**0.5,
        color=c,
        marker=mk,
        ms=3.5,
        lw=1.2,
        elinewidth=0.8,
        label=l,
    )
ax[1].axhline(0, color="#999", lw=0.7, zorder=0)
ax[1].axvspan(-2, 2, color="#EEE", zorder=-1)
ax[1].set_xlabel("Inverted band relative to twice alpha (Hz)")
ax[1].set_ylabel("Time asymmetry (points)")
ax[1].set_xticks([-6, -4, -2, 0, 2, 4, 6, 8, 10])
fig.legend(loc="outside lower center", ncols=3)
O = "results/figures/graphical_abstract.png"
fig.savefig(O)
