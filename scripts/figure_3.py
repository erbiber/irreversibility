import json, os, glob as _glob, numpy as np
from figstyle import *
import matplotlib.pyplot as plt

apply_figure_style(sizes=(9, 8, 7))
R = json.load(open("results/RV10.json"))
G = [
    ("Adults, task", lambda x: x.get("g") == "YA", "#1F4E79", "o"),
    ("TD children, task", lambda x: x.get("g") == "TD", "#C8641B", "s"),
    ("Siblings, task", lambda x: x.get("g") == "ASD SIBLING", "#6B4FA0", "^"),
    ("R1, eyes closed", lambda x: x.get("d") == "R1" and x["t"] == "closed", "#0F7C86", "D"),
    ("R2, eyes closed", lambda x: x.get("d") == "R2" and x["t"] == "closed", "#A0326B", "v"),
]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9), layout="constrained", sharey=True)
K = np.arange(-7, 11)
for a, gs in ((ax[0], G[:3]), (ax[1], G[3:])):
    for j, (l, f, c, mk) in enumerate(gs):
        S = 100 * np.array(
            [[np.nan if v is None else v for v in x["Oz"]["sw"]] for x in R if f(x) and "Oz" in x],
            float,
        )
        n = np.isfinite(S).sum(0)
        m = np.nanmean(S, 0)
        e = 1.96 * np.nanstd(S, 0, ddof=1) / n**0.5
        a.errorbar(
            K + (j - 1) * 0.12, m, e, color=c, marker=mk, ms=3.5, lw=1.1, elinewidth=0.8, label=l
        )
        o = 100 * np.mean([x["Oz"]["oa"] for x in R if f(x) and "Oz" in x])
        a.plot([10.5, 12], [o, o], ":", color=c, lw=1.6)
    a.axhline(0, color="#999", lw=0.7, zorder=0)
    a.axvspan(-2, 2, color="#EEE", zorder=-1)
    a.set_xlabel("Centre of the inverted band relative to 2f (Hz)")
    a.set_xticks([-6, -4, -2, 0, 2, 4, 6, 8, 10])
ax[0].set_ylabel("OA at Oz (points)")
fig.legend(loc="outside lower center", ncols=5)
[panel_letter(a, l) for a, l in zip(ax, "ab")]
fig.savefig("results/figures/fig3.png")
