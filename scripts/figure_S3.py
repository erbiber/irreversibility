import json, os, glob as _glob, numpy as np
from figstyle import *
import matplotlib.pyplot as plt

apply_figure_style(sizes=(9, 8, 7))
B = "results/"
J = lambda k: json.load(open(B + k))
A1, A3, A4 = (J("SRC1.json"), J("SRC3.json"), J("SRC4.json"))
RC = {"R1": ("#0F7C86", "D"), "R2": ("#A0326B", "v")}
fig, ax = plt.subplots(
    1, 3, figsize=(7.0, 2.9), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1, 1])
)
ch = ["Fz", "Cz", "Pz", "P3", "P4", "POz", "P7", "P8", "T7", "T8", "PO7", "PO8", "O1", "Oz", "O2"]
for d, (c, mk) in RC.items():
    w = [x for x in A4 if x["d"] == d and x["t"] == "open" and ("Oz" in x)]
    M = [np.array([x["hf"][k] for x in w if k in x["hf"]]) for k in ch]
    ax[0].errorbar(
        range(len(ch)),
        [v.mean() for v in M],
        [1.96 * v.std(ddof=1) / len(v) ** 0.5 for v in M],
        fmt=mk,
        color=c,
        ms=4,
        lw=1,
        label=d,
    )
    o = [x for x in A3 if x["d"] == d and x["t"] == "open"]
    p = [x["P4O2"] for x in A1 if x["d"] == d and x["t"] == "closed" and ("P4O2" in x)]
    for a, X, Y in (
        (ax[1], [x["hf"] for x in o], [100 * x["oa"] for x in o]),
        (ax[2], [x["lr"] / np.log(2) for x in p], [100 * x["oa"] for x in p]),
    ):
        X, Y = (np.array(X), np.array(Y))
        a.plot(X, Y, mk, color=c, ms=3.2, alpha=0.55, mew=0)
        f = np.polyfit(X, Y, 1)
        u = np.array([X.min(), X.max()])
        a.plot(u, np.polyval(f, u), "-" if d == "R1" else "--", color=c, lw=1.4)
ax[0].set_xticks(range(len(ch)), ch, rotation=90)
ax[0].set_ylabel("Log₁₀ power, 55–95 Hz (µV²/Hz)")
ax[0].legend(loc="upper left")
for a in ax[1:]:
    a.axhline(0, color="#999", lw=0.7, zorder=0)
    a.margins(0.05)
ax[1].set_xlabel("Log amplitude at Oz, 55–95 Hz")
ax[1].set_ylabel("OA at Oz, eyes open (points)")
ax[2].set_xlabel("Log₂ alpha ratio, P4/O2")
ax[2].set_ylabel("OA of P4–O2, eyes closed (points)")
[panel_letter(a, l) for a, l in zip(ax, "abc")]
fig.savefig("results/figures/figS3.png")
