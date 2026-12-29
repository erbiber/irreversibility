import sys
import json, numpy as np
from figstyle import *

apply_figure_style(sizes=(9, 8, 7))
RB = "results/"
J = lambda f: json.load(open(f))
A = {
    "R1": J(RB + "V6A.json"),
    "R2": J(RB + "V6A.json"),
    "R3": [dict(x, d="R3") for x in J("results/R3/V6A.json")],
}
CC = {
    "R1": J(RB + "V6C.json"),
    "R2": J(RB + "V6C.json"),
    "R3": [dict(x, d="R3") for x in J("results/R3/V6C.json")],
}
SU = {
    (x["d"], x["s"]): np.mean(x["Oz"][1:])
    for x in J("results/R3/SURR100.json")
    if x["t"] == "eyesclosed" and "Oz" in x
}
col = {"R1": "#0F7C86", "R2": "#A0326B", "R3": "#1F4E79"}
rob = J("results/R3/ROB.json")
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.2), layout="constrained", width_ratios=[1.3, 1.25, 1])
rg = np.random.default_rng(0)
a = ax[0]
tk = []
for i, d in enumerate(("R1", "R2", "R3")):
    w = [x["Oz"] for x in A[d] if x.get("d") == d and x["t"] == "eyesclosed" and ("Oz" in x)]
    u, v = [100 * np.array([x[k] for x in w]) for k in ("oa", "i_2f")]
    x0 = i * 2.4
    for p, q in zip(u, v):
        a.plot([x0 + 0.12, x0 + 0.88], [p, q], color=col[d], lw=0.4, alpha=0.35)
    for x, k, y in ((x0, "oa", u), (x0 + 1, "i_2f", v)):
        a.plot(
            np.full(len(y), x) + (0.1 if k == "oa" else -0.1),
            y,
            ".",
            color=col[d],
            ms=2.5,
            alpha=0.5,
            mew=0,
        )
        r = rob[f"{d}|closed|{k}"]
        xx = x + (-0.18 if k == "oa" else 0.18)
        a.errorbar(
            xx, r["m"], [[r["m"] - r["lo"]], [r["hi"] - r["m"]]], fmt="D", color="k", ms=3.2, lw=1.1
        )
        tk.append(x)
a.axhline(0, color="#999", lw=0.7, zorder=0)
a.set_xticks(tk, ["orig.", "2f\ninv."] * 3)
a.set_ylabel("OA at Oz (points)")
a.set_ylim(-11, 9)
for i, d in enumerate(("R1", "R2", "R3")):
    a.text(i * 2.4 + 0.5, 8.1, d, ha="center", color=col[d])
a = ax[1]
tk = []
cnt = 0
for i, d in enumerate(("R1", "R2", "R3")):
    w = [
        (x["Oz"], SU[d, x["s"]])
        for x in CC[d]
        if x["d"] == d and x["t"] == "eyesclosed" and ("Oz" in x)
    ]
    e = 1000.0 * np.array([x["ep"] - f for x, f in w])
    g = 1000.0 * np.array([x["d_2f"] - f for x, f in w])
    x0 = i * 2.4
    for x, y, s in ((x0, e, -0.18), (x0 + 1, g, 0.18)):
        a.plot(x + rg.uniform(-0.13, 0.13, len(y)), y, ".", color=col[d], ms=3, alpha=0.5, mew=0)
        b = y[rg.integers(0, len(y), (10000, len(y)))].mean(1)
        lo, hi = np.quantile(b, [0.025, 0.975])
        a.errorbar(
            x + 0.27,
            y.mean(),
            [[y.mean() - lo], [hi - y.mean()]],
            fmt="D",
            color="k",
            ms=3.2,
            lw=1.1,
        )
        a.plot(x - 0.27, np.median(y), "_", color="k", ms=7, mew=1.4)
        tk.append(x)
a.set_yscale("symlog", linthresh=1)
a.axhline(0, color="#999", lw=0.7, zorder=0)
a.set_xticks(tk, ["orig.", "2f\ndel."] * 3)
a.set_ylabel("Entropy production above\nreversible copies (10⁻³ nats)")
a.set_yticks([-1, 0, 1, 10], ["−1", "0", "1", "10"])
a = ax[2]
m = np.arange(17) * 0.125
import glob, os, carr

D = [x for x in J("results/R3/DELAY2.json") if x["g"] == "EyesClosed"]
M = 100 * np.array([x["c"][:17] for x in D])
e = 1.96 * M.std(0, ddof=1) / len(M) ** 0.5
a.errorbar(
    m, M.mean(0), e, color=col["R3"], marker="o", ms=3, lw=1.2, elinewidth=0.8, label="R3, observed"
)
B = [complex(*v) for v in J("results/R3/BIS.json")]
q = (np.mean(B) * np.exp(2j * np.pi * m[:9])).imag
k = (M.mean(0)[:9] - M.mean(0)[:9].mean()) @ (q - q.mean()) / ((q - q.mean()) @ (q - q.mean()))
a.plot(
    m[:9],
    k * (q - q.mean()) + M.mean(0)[:9].mean(),
    "--",
    color="#C8641B",
    lw=1.4,
    label="predicted shape",
)
a.axhline(0, color="#999", lw=0.7, zorder=0)
a.set_xlabel("Delay (periods of 2f)")
a.set_ylabel("OA at Oz (points)")
a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0))
a.set_xticks([0, 0.5, 1, 1.5, 2])
print(
    [
        (
            100
            * np.array(
                [
                    x["Oz"][k]
                    for x in A[d]
                    if x.get("d") == d and x["t"] == "eyesclosed" and ("Oz" in x)
                ]
            )
        )
        .round(1)
        .min()
        for d in A
        for k in ("oa", "i_2f")
    ],
    [
        (
            100
            * np.array(
                [
                    x["Oz"][k]
                    for x in A[d]
                    if x.get("d") == d and x["t"] == "eyesclosed" and ("Oz" in x)
                ]
            )
        )
        .round(1)
        .max()
        for d in A
        for k in ("oa", "i_2f")
    ],
)
[panel_letter(x, l) for x, l in zip(ax, "abc")]
fig.savefig("results/figures/fig6.png")
