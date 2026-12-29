import os
import glob as _glob, json, numpy as np
from values_3 import *
from figstyle import *
import matplotlib.pyplot as plt

apply_figure_style(sizes=(9, 8, 7))
L = plt.Line2D
O = "results/figures/"
Bp = "results/"
F = J("FIN_summary.json")
PH = J("FIN_posthoc.json")
W = J("MAN_wave.json")
G = [
    ("ds006018", "YA", "Adults, task", "#1B4F72", "o"),
    ("TD", "TD", "TD children, task", "#C8641B", "s"),
    ("SIB", "ASD SIBLING", "Siblings, task", "#6C5B9E", "^"),
]
RC = {"R1": ("#0F7C86", "D"), "R2": ("#A0326B", "v")}


def save(fig, nm):
    fig.savefig(O + nm + ".png")
    plt.close(fig)


def eb(ax, x, v, mk, col, **k):
    q = C.signflip(np.asarray(v, float) * 100, 2000)
    return ax.errorbar(x, q["mean"], 1.96 * q["se"], fmt=mk, color=col, ms=4.3, lw=1, **k)


zero = lambda a: a.axhline(0, color="#999", lw=0.7, zorder=0)
MM = np.arange(0, 4.01, 0.125)


def curve(ax, A, col, mk, ls="-", lab=None):
    A = np.asarray(A) * 100
    m = A.mean(0)
    s = 1.96 * A.std(0, ddof=1) / len(A) ** 0.5
    k = MM <= 2.01
    ax.fill_between(MM[k], (m - s)[k], (m + s)[k], color=col, alpha=0.16, lw=0)
    ax.plot(MM[k], m[k], ls, color=col, marker=mk, ms=2.8, lw=1.2, label=lab)


rows = [
    ("Markov entropy production", "EP_states"),
    ("Squared lagged asymmetry", "INSIDEOUT"),
    ("Two-sided ordinal test", "ordinal_two_sided"),
    ("Permutation entropy", "perm_ent"),
    ("Spectral entropy", "spec_ent"),
    ("Sample entropy", "SampEn"),
    ("Past–future information", "pf_MI"),
    ("Lempel–Ziv complexity", "LZ76"),
    ("Transfer entropy, Fz to Pz", "TE_Fz_Pz"),
    ("Net flux between two states", "flux"),
    ("Lagged asymmetry, Pz–Fz", "NR_Pz_Fz"),
    ("Skewness of differences", "skew"),
    ("Ordinal asymmetry (OA)", "O2"),
]
raw = [json.load(open(f)) for f in sorted(_glob.glob(Bp + "MAN/sub-*.json"))]
fig, ax = plt.subplots(
    1, 2, figsize=(7.0, 3.5), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.25])
)
t = np.linspace(0, 3, 1200)
wv = lambda t: np.cos(2 * np.pi * t) + 0.28 * np.cos(4 * np.pi * t + np.pi / 2)
wv0 = lambda t: -wv(-t) if False else wv(t)
s = wv(t)
inv = np.cos(2 * np.pi * t) - 0.28 * np.cos(4 * np.pi * t + np.pi / 2)
for i, (y, l, c) in enumerate(
    (
        (s, "As recorded", "#222222"),
        (wv(-t), "Reversed in time", "#0F7C86"),
        (-s, "Polarity inverted", "#A0326B"),
        (inv, "Harmonic inverted", "#C8641B"),
    )
):
    ax[0].plot(t, y - 3.4 * i, color=c, lw=1.5)
    ax[0].text(0, -3.4 * i + 1.45, l, fontsize=8, color=c, va="bottom")
ax[0].set_yticks([])
ax[0].spines["left"].set_visible(False)
ax[0].set_xlabel("Time (cycles)")
ax[0].set_ylim(-12, 3)
ax[0].set_xticks([0, 1, 2, 3])
a1 = ax[1]
for j, (gk, gn, lab, col, mk) in enumerate(G):
    w = [r["parity"] for r in raw if r["group"] == gn and "parity" in r]
    for i, (nm, k) in enumerate(rows):
        a = np.array([x["f"][k] for x in w])
        b = np.array([x["r"][k] for x in w])
        q = b[np.abs(a) > 0] / a[np.abs(a) > 0]
        if len(q) == 0:
            continue
        m, lo, h = np.percentile(q, [50, 10, 90])
        y = len(rows) - 1 - i + (1 - j) * 0.24
        a1.plot([lo, h], [y, y], color=col, lw=1.2)
        a1.plot(m, y, mk, color=col, ms=3.6, label=lab if i == 0 else None)
a1.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
[a1.axvline(v, color="#888", lw=0.7, zorder=0) for v in (1, -1)]
a1.set_xlim(-1.4, 1.8)
a1.set_xticks([-1, -0.5, 0, 0.5, 1, 1.5])
a1.set_xlabel("Reversed value / original value")
a1.set_ylim(-0.6, len(rows) - 0.4)
[a1.axhline(v, color="#bbb", lw=0.7, ls=(0, (3, 3))) for v in (5.5, 3.5)]
a1.text(-0.35, 9, "Even", ha="center", va="center", fontsize=8)
a1.text(0.3, 1.5, "Odd", ha="center", va="center", fontsize=8)
a1.text(-0.35, 4.5, "Approximately even\nor neither", ha="center", va="center", fontsize=8)
panel_letter(ax[0], "a", dx=-0.05)
panel_letter(a1, "b", dx=-0.62)
fig.legend(*a1.get_legend_handles_labels(), loc="outside lower center", ncols=3)
save(fig, "fig1")
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.5), layout="constrained")
ax = ax.ravel()
for j, (gk, gn, lab, col, mk) in enumerate(G):
    for i, c in enumerate(("Fz", "Cz", "Pz", "Oz")):
        v = [o["ch"][c][0] for o in PH if o["g"] == gn and c in o["ch"]]
        if len(v) > 5:
            eb(ax[0], i + (j - 1) * 0.2, v, mk, col, label=lab if i == 2 else None)
    tt = np.arange(-150, 151, 4)
    m = np.mean(W[gn], 0)
    ax[1].plot(tt, m - m.mean() - 3.2 * j, color=col, lw=1.6)
    ax[1].plot(-tt, m - m.mean() - 3.2 * j, color=col, lw=1, ls=":")
    for i, k in enumerate(("oa", "i_2f", "i_up", "i_dn", "d_2f", "d_other", "low")):
        eb(ax[2], i + (j - 1) * 0.2, N[gn][k], mk, col)
    curve(ax[3], [x["Oz"]["c"] for x in DL if x["g"] == gn and "Oz" in x], col, mk)
[zero(ax[i]) for i in (0, 2, 3)]
ax[0].set_xticks(range(4), ["Fz", "Cz", "Pz", "Oz"])
ax[0].set_ylabel("OA (percentage points)")
ax[0].set_xlim(-0.5, 3.5)
ax[1].set_yticks([])
ax[1].spines["left"].set_visible(False)
ax[1].set_xlabel("Time from alpha peak at Oz (ms)")
ax[1].set_xlim(-150, 150)
ax[1].legend(
    [L([], [], color="k", lw=1.6), L([], [], color="k", lw=1, ls=":")],
    ["As recorded", "Reversed"],
    loc="upper center",
    bbox_to_anchor=(0.5, 1.16),
    ncols=2,
)
XT = [
    "Origi-\nnal",
    "2f\ninv.",
    "2f+5\ninv.",
    "2f−5\ninv.",
    "2f\ndel.",
    "Other\n>13\ndel.",
    "<13\nonly",
]
ax[2].set_xticks(range(7), XT)
ax[2].set_xlim(-0.5, 6.5)
ax[2].set_ylabel("OA at Oz (percentage points)")
ax[3].set_xlabel("Delay of activity >13 Hz (periods of 2f)")
ax[3].set_ylabel("OA at Oz (percentage points)")
ax[3].set_xticks([0, 0.5, 1, 1.5, 2])
[panel_letter(a, l, dx=-0.16) for a, l in zip(ax, "abcd")]
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
save(fig, "fig2")
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.6), layout="constrained")
ax = ax.ravel()
for r, off in (("R1", -0.12), ("R2", 0.12)):
    col, mk = RC[r]
    for i, k in enumerate(("oa", "i_2f", "i_up", "i_dn", "d_2f", "d_other", "low")):
        eb(
            ax[0],
            i + off,
            N[r + "|eyesclosed"][k],
            mk,
            col,
            label={"R1": "Dataset R1", "R2": "Dataset R2"}[r] if i == 0 else None,
        )
    for t_, ls in (("eyesclosed", "-"), ("eyesopen", "--")):
        curve(
            ax[1],
            (
                [x["Oz"]["c"] for x in DL if x["g"] == t_]
                if r == "R1"
                else [x["c"] for x in D2 if x["g"].lower() == t_]
            ),
            col,
            mk,
            ls,
        )
    w = [x for x in A5 if x["d"] == r and x["t"] == "eyesclosed" and ("main" in x)]
    for i, k in enumerate(("mastoids", "average", "Cz", "T7T8", "localA", "POz", "localB")):
        eb(ax[2], i + off, [x["ref"][k]["OA"] for x in w if k in x["ref"]], mk, col)
    z = [x["o"] for x in B5 if x["g"] == r + " eyesclosed"]
    for i, h in enumerate(("25", "30", "35", "40", "45")):
        eb(ax[3], i + off - 0.05, [x[h][0] for x in z], mk, col)
        eb(ax[3], i + off + 0.05, [x[h][1] for x in z], mk, col, mfc="white")
[zero(a) for a in ax]
ax[0].set_xticks(range(7), XT)
ax[0].set_xlim(-0.5, 6.5)
ax[0].set_ylabel("OA (percentage points)")
ax[1].set_xlabel("Delay of activity >13 Hz (periods of 2f)")
ax[1].set_xticks([0, 0.5, 1, 1.5, 2])
ax[1].set_ylabel("OA (percentage points)")
ax[1].set_ylim(-2.6, 2.8)
ax[1].legend(
    [L([], [], color="#444", lw=1.4), L([], [], color="#444", lw=1.4, ls="--")],
    ["Eyes closed", "Eyes open"],
    loc="upper center",
    ncols=2,
)
ax[2].set_xticks(
    range(7),
    ["Mastoids", "Average", "Cz", "T7, T8", "POz, O1,\nO2", "POz", "Pz, PO7,\nPO8"],
    rotation=45,
    ha="right",
    rotation_mode="anchor",
)
ax[2].set_ylabel("OA (percentage points)")
ax[2].set_xlabel("Reference of Oz")
ax[2].axvline(3.5, color="#bbb", lw=0.7, ls=(0, (3, 3)))
ax[3].set_xticks(range(5), ["25", "30", "35", "40", "45"])
ax[3].set_xlabel("Upper edge of the analysis filter (Hz)")
ax[3].set_ylabel("Percentage points")
ax[3].set_ylim(-1.8, 1.1)
ax[3].legend(
    [
        L([], [], marker="o", color="#444", ls="", ms=4.3),
        L([], [], marker="o", color="#444", mfc="white", ls="", ms=4.3),
    ],
    ["OA", "Part that follows the 2f band"],
    loc="upper center",
    ncols=2,
    columnspacing=1,
)
[panel_letter(a, l, dx=-0.16) for a, l in zip(ax, "abcd")]
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
save(fig, "fig4")
fig, ax = plt.subplots(
    1, 2, figsize=(7.0, 3.0), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.35])
)


def e3(ax, x, v, mk, col, **k):
    q = C.signflip(np.asarray(v, float) * 1000.0, 2000)
    return ax.errorbar(x, q["mean"], 1.96 * q["se"], fmt=mk, color=col, ms=4.3, lw=1, **k)


for r, off in (("R1", -0.1), ("R2", 0.1)):
    col, mk = RC[r]
    for i, q in enumerate(("eeg", "cop", "dis")):
        for s_, x0 in ((0, 0), (1, 3.4)):
            e3(
                ax[0],
                x0 + i + off,
                EPV[r, "Oz", q][s_],
                mk,
                col,
                label="Dataset " + r if i == 0 and s_ == 0 else None,
            )
    for c, x0 in (("Oz", 0), ("Pz", 4.4)):
        for i, q in enumerate(("eeg", "cop", "dis", "nei")):
            a_, b_ = EPV[r, c, q]
            e3(ax[1], x0 + i + off, np.array(a_) - np.array(b_), mk, col)
ax[0].set_xticks([0, 1, 2, 3.4, 4.4, 5.4], ["EEG", "Copies", "2f\ndel."] * 2)
ax[0].set_ylim(0, 3.4)
ax[0].set_ylabel("Ordinal entropy production\nat Oz (10⁻³ nats)")
ax[0].text(1, 3.15, "Eyes closed", ha="center", fontsize=8)
ax[0].text(4.4, 3.15, "Eyes open", ha="center", fontsize=8)
zero(ax[1])
ax[1].set_xticks([0, 1, 2, 3, 4.4, 5.4, 6.4, 7.4], ["EEG", "Copies", "2f\ndel.", "2f+5\ndel."] * 2)
ax[1].set_ylim(-0.6, 2.05)
ax[1].set_ylabel("Closed − open (10⁻³ nats)")
ax[1].text(1.5, 1.85, "Oz", ha="center", fontsize=8)
ax[1].text(5.9, 1.85, "Pz", ha="center", fontsize=8)
panel_letter(ax[0], "a", dx=-0.2)
panel_letter(ax[1], "b", dx=-0.14)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
save(fig, "fig5")
fig, a = plt.subplots(figsize=(7.0, 3.0), layout="constrained")
for j, (gk, gn, lab, col, mk) in enumerate(G):
    d = F["D|" + gk]
    y = np.array([0.5, d["D2"]["acc"], d["D3"]["acc"], d["D4"]["mean"]])
    lo = np.array([0.5, d["D2"]["lo"], d["D3"]["lo"], d["D4"]["lo"]])
    hi = np.array([0.5, d["D2"]["hi"], d["D3"]["hi"], d["D4"]["hi"]])
    x = np.array([0, 1, 4, 5]) + (j - 1) * 0.2
    a.errorbar(
        x, y * 100, [100 * (y - lo), 100 * (hi - y)], fmt=mk, color=col, ms=4.3, lw=1, label=lab
    )
sg = {
    ("R1", "eyesclosed"): (RE["Oz|eyesclosed|P6"]["k"], 60),
    ("R1", "eyesopen"): (RE["Oz|eyesopen|P6"]["k"], 60),
    ("R2", "eyesclosed"): Q["Oz|EyesClosed|sign"][:2],
    ("R2", "eyesopen"): Q["Oz|EyesOpen|sign"][:2],
}
for (r, t_), (k, m) in sg.items():
    c_ = binomtest(int(k), int(m)).proportion_ci()
    z = k / m
    a.errorbar(
        (2 if t_ == "eyesclosed" else 3) + (-0.12 if r == "R1" else 0.12),
        100 * z,
        [[100 * (z - c_.low)], [100 * (c_.high - z)]],
        fmt=RC[r][1],
        color=RC[r][0],
        ms=4.3,
        lw=1,
        label="Dataset " + r if t_ == "eyesclosed" else None,
    )
a.axhline(50, color="#999", lw=0.7, zorder=0)
a.set_ylabel("Orientation correct (%)")
a.set_ylim(15, 104)
a.set_xticks(
    range(6),
    [
        "Even\nmeasures",
        "OA at Pz, sign\nfrom other\nparticipants",
        "OA at Oz, sign\nfrom task data:\neyes closed",
        "OA at Oz, sign\nfrom task data:\neyes open",
        "Response\nto known\nonsets",
        "Randomly\nshifted\nonsets",
    ],
)
fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=5)
save(fig, "fig6")
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
pre = J("FB_precheck_synthetic.json")
ch = [
    ("none", "No filter", "#777", "o"),
    ("ZP", "Zero-phase", "#1B4F72", "s"),
    ("MP", "Causal", "#B5541C", "^"),
]
for j, (c, l, col, mk) in enumerate(ch):
    v = [pre[f"{k}|{c}"]["O2_A"] for k in ("G", "NG", "IR")]
    ax[0].errorbar(
        np.arange(3) + (j - 1) * 0.2,
        [100 * x["mean"] for x in v],
        [196 * x["se"] for x in v],
        fmt=mk,
        color=col,
        ms=4.3,
        label=l,
        lw=1,
    )
ax[0].set_xticks(range(3), ["Gaussian", "Skewed,\nreversible", "Shot\nnoise"])
ax[0].set_ylabel("OA (percentage points)")
ax[0].legend(loc="lower left", handletextpad=0.3)
ax[0].set_xlim(-0.5, 2.5)
for i, (gk, gn, lab, col, mk) in enumerate(G):
    for j, (k, c2, l2, m2) in enumerate(
        (
            ("resid|zero|O2|A", "#1B4F72", "Zero-phase", "s"),
            ("resid|minimum|O2|Dh", "#5B8DB8", "Causal, D", "D"),
            ("resid|minimum|O2|S", "#B5541C", "Causal, S", "^"),
        )
    ):
        q = F[f"C2|{gk}|Pz|{k}"]
        ax[1].errorbar(
            i + (j - 1) * 0.2,
            100 * q["mean"],
            196 * q["se"],
            fmt=m2,
            color=c2,
            ms=4.3,
            lw=1,
            label=l2 if i == 0 else None,
        )
ax[1].set_xticks(range(3), ["Adults", "TD", "Siblings"])
ax[1].set_ylabel("OA at Pz (percentage points)")
ax[1].set_ylim(-1.7, 1.05)
ax[1].legend(loc="upper left")
ax[1].set_xlim(-0.5, 2.5)
[(zero(a_), panel_letter(a_, l, dx=-0.16)) for a_, l in zip(ax, "ab")]
save(fig, "figS1")
import fin_wave as fw

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
ph, zp, A_, S_, D_ = fw.V.T
ax[0].plot(ph, 100 * zp, color="#1B4F72", lw=2.6, alpha=0.35, label="Zero-phase")
ax[0].plot(ph, 100 * D_, color="#1B4F72", ls="--", lw=1.2, label="D")
ax[0].plot(ph, 100 * S_, color="#B5541C", lw=1.2, ls=":", label="S")
zero(ax[0])
ax[0].set_xticks([0, np.pi, 2 * np.pi], ["0", "π", "2π"])
ax[0].set_xlabel("Phase of the harmonic (rad)")
ax[0].set_ylabel("OA (percentage points)")
ax[0].set_ylim(-38, 68)
ax[0].legend(loc="upper center")
for gk, gn, lab, col, mk in G:
    d = F["D|" + gk]
    k = list(d["curve"])
    ax[1].plot(
        [int(q) for q in k],
        [100 * d["curve"][q] for q in k],
        "-" + mk,
        color=col,
        ms=4.3,
        lw=1.3,
        label=lab,
    )
ax[1].axhline(50, color="#999", lw=0.7, zorder=0)
ax[1].set_ylabel("Orientation correct (%)")
ax[1].set_ylim(42, 104)
ax[1].set_xscale("log")
ax[1].set_xticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
ax[1].minorticks_off()
ax[1].set_xlabel("Number of stimulus onsets used")
ax[1].legend(loc="lower right")
[panel_letter(a_, l, dx=-0.16) for a_, l in zip(ax, "ab")]
save(fig, "figS2")
