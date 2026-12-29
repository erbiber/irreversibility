import sys, re, subprocess, json
from values_2 import *
import values_2 as B5m

O6 = J("V6A.json")
W6 = J("V6B.json")
S6 = J("SIM6.json")
KEY = {
    "YA": lambda x: x.get("g") == "YA",
    "TD": lambda x: x.get("g") == "TD",
    "ASD SIBLING": lambda x: x.get("g") == "ASD SIBLING",
}
for d in ("R1", "R2"):
    for t in e:
        KEY[f"{d}|{t}"] = lambda x, d=d, t=t: x.get("d") == d and x.get("t") == t
N = {}
for k, _ in GR:
    w = [x["Oz"] for x in O6 if KEY[k](x) and "Oz" in x]
    N[k] = {
        q: [x[q] for x in w]
        for q in ("oa", "i_2f", "i_up", "i_dn", "d_2f", "d_up", "d_dn", "d_other")
    }
    assert len(w) == len(T[k]["base"]) and abs(np.mean(N[k]["oa"]) - np.mean(T[k]["base"])) < 5e-05
    N[k]["low"] = T[k]["low"]
    kk = k.replace("ASD SIBLING", "SIB")
    for q in N[k]:
        x = sf(N[k][q])
        V[f"N|{kk}|{q}"] = pc(x["mean"])
        V[f"Np|{kk}|{q}"] = PF(x["p"])
    if "|" in k:
        for nm in ("up", "dn"):
            x = sf([y["pw"][nm] for y in w])
            V[f"eq|{k}|{nm}"] = pc(x["mean"])
            V[f"eqp|{k}|{nm}"] = PF(x["p"])
        x = sf([(y["oa"] - y["i_2f"]) / 2 for y in w])
        V[f"eq|{k}|2f"] = pc(x["mean"])
        for q in ("ac", "topo"):
            for nm in ("2f", "up", "dn"):
                V[f"{q}|{k}|{nm}"] = f"{np.mean([y[q][nm] for y in w]):.2f}"
            for nm in ("up", "dn"):
                V[f"{q}p|{k}|{nm}"] = PF(sf([y[q]["2f"] - y[q][nm] for y in w])["p"])
V["TAB1"] = (
    "| Recordings | *n* | Original | 2*f* inverted | 2*f* + 5 Hz inverted | 2*f* − 5 Hz inverted | 2*f* delayed | All else above 13 Hz delayed | Below 13 Hz only |\n|:---------|:--|:------|:------|:------|:------|:------|:------|:------|\n"
    + "\n".join(
        (
            f"| {b} | {len(N[a]['oa'])} | "
            + " | ".join(
                (ci(N[a][q]) for q in ("oa", "i_2f", "i_up", "i_dn", "d_2f", "d_other", "low"))
            )
            + " |"
            for a, b in GR
        )
    )
)
idn = {
    k: (
        [x["Oz"]["idn"] for x in W6 if x["g"] == k and "Oz" in x]
        if "|" not in k
        else [x["inv 2f-5"][0] for x in ST if x["d"] == k[:2] and x["t"] == k[3:]]
    )
    for k, _ in GR
}
V["TABLE_WIDE"] = (
    "| Recordings | Original | 2*f* inverted | 2*f* + 5 Hz inverted | 2*f* − 5 Hz inverted | 2*f* delayed | 2*f* + 5 Hz delayed |\n|:----------|:------|:------|:------|:------|:------|:------|\n"
    + "\n".join(
        (
            f"| {b} | "
            + " | ".join(
                (
                    pp(v)
                    for v in (T[a]["base"], T[a]["inv"], T[a]["i5"], idn[a], T[a]["d2"], T[a]["d5"])
                )
            )
            + " |"
            for a, b in GR
        )
    )
)
R6 = {(x["d"], x["s"], x["t"]): x for x in O6 if x["k"] == "rest"}


def pairs(d, c):
    ss = sorted({k[1] for k in R6 if k[0] == d})
    return [
        (R6[d, s, "eyesclosed"][c], R6[d, s, "eyesopen"][c])
        for s in ss
        if all(((d, s, t) in R6 and c in R6[d, s, t] for t in e))
    ]


QF = {
    "eeg": lambda q: q["ep"][0],
    "cop": lambda q: q["ep_f"][0],
    "dis": lambda q: q["ep_d"],
    "nei": lambda q: q["ep_u"],
    "net": lambda q: q["ep"][0] - q["ep_f"][0],
    "old": lambda q: q["ep"][1],
    "oldc": lambda q: q["ep_f"][1],
    "chg": lambda q: q["ep_d"] - q["ep_s"],
    "chn": lambda q: q["ep_u"] - q["ep_s"],
    "spec": lambda q: q["ep_d"] - q["ep_u"],
}
m3 = lambda x: n(1000.0 * x, 2, True)
c3 = (
    lambda q: f"{m3(q['mean'])} [{m3(q['mean'] - 1.96 * q['se'])}, {m3(q['mean'] + 1.96 * q['se'])}]"
)
EPV = {}
for d in ("R1", "R2"):
    for c in ("Oz", "Pz"):
        P = pairs(d, c)
        V[f"ep|{d}|{c}|n"] = str(len(P))
        for q, f in QF.items():
            D_ = sf([f(a) - f(b) for a, b in P])
            A_ = sf([f(a) for a, _ in P])
            B_ = sf([f(b) for _, b in P])
            EPV[d, c, q] = ([f(a) for a, _ in P], [f(b) for _, b in P])
            for l, x in (("D", D_), ("C", A_), ("O", B_)):
                V[f"ep|{d}|{c}|{q}|{l}"] = m3(x["mean"])
                V[f"ep|{d}|{c}|{q}|{l}p"] = PF(x["p"])
                V[f"ep|{d}|{c}|{q}|{l}c"] = c3(x)
            EPV[d, c, q, "D"] = D_
        z = np.array([[QF["eeg"](a), QF["cop"](a), QF["chg"](a)] for a, _ in P]).mean(0)
        V[f"ep|{d}|{c}|share"] = f"{-100 * z[2] / (z[0] - z[1]):.0f}"


def er(nm, q):
    return (
        f"| {nm} | "
        + " | ".join(
            (
                f"{V[f'ep|{d}|{c}|{q}|Dc']} ({V[f'ep|{d}|{c}|{q}|Dp']})"
                for d in ("R1", "R2")
                for c in ("Oz", "Pz")
            )
        )
        + " |"
    )


def lv(nm, q, l):
    return (
        f"| {nm} | "
        + " | ".join((V[f"ep|{d}|{c}|{q}|{l}"] for d in ("R1", "R2") for c in ("Oz", "Pz")))
        + " |"
    )


V["TABLE_EP"] = (
    "| 10^−3^ nats | R1, Oz | R1, Pz | R2, Oz | R2, Pz |\n|:------------------|:---------|:---------|:---------|:---------|\n"
    + "\n".join(
        [
            lv("Eyes closed: EEG", "eeg", "C"),
            lv("Eyes closed: reversible copies", "cop", "C"),
            lv("Eyes closed: 2*f* band delayed", "dis", "C"),
            lv("Eyes open: EEG", "eeg", "O"),
            lv("Eyes open: reversible copies", "cop", "O"),
            lv("Eyes open: 2*f* band delayed", "dis", "O"),
            er("Closed − open: EEG", "eeg"),
            er("Closed − open: reversible copies", "cop"),
            er("Closed − open: 2*f* band delayed", "dis"),
            er("Closed − open: 2*f* + 5 Hz band delayed", "nei"),
            er("Uncorrected comparison, closed − open: EEG", "old"),
            er("Uncorrected comparison, closed − open: copies", "oldc"),
        ]
    )
)
s6 = lambda q: np.mean([x["Asymmetric alpha bursts on reversible alpha"] for x in S6], 0)
b6 = np.mean([x["Asymmetric alpha bursts on reversible alpha"] for x in S6], 0)
V["TABLE_S4"] += (
    "\n| Asymmetric 10 Hz bursts on reversible alpha | "
    + " | ".join(
        (
            pc(z, 1)
            for z in (
                b6[0],
                (b6[0] - b6[1]) / 2,
                (b6[0] + b6[1]) / 2,
                b6[2],
                b6[3],
                b6[7],
                b6[8],
                b6[9],
                b6[10],
            )
        )
    )
    + " |"
)
h6 = np.mean([x["Alpha with a harmonic"] for x in S6], 0)
V["sb4"], V["sh4"] = (f"{100 * b6[6] / b6[0]:.0f}", f"{100 * h6[6] / h6[0]:.0f}")
d4 = [
    sf([x["Oz"]["c"][32] for x in DL if x["g"] == g and "Oz" in x])
    for g in ("YA", "TD", "ASD SIBLING", "eyesclosed")
] + [sf([x["c"][32] for x in D2 if x["g"] == "EyesClosed"])]
V["d4min"], V["d4max"], V["d4p"] = (
    pc(max((x["mean"] for x in d4))),
    pc(min((x["mean"] for x in d4))),
    PF(max((x["p"] for x in d4))),
)
V["d4sh"] = (
    f"{min((100 * x['mean'] / np.mean(N[k]['oa']) for x, k in zip(d4, ('YA', 'TD', 'ASD SIBLING', 'R1|eyesclosed', 'R2|eyesclosed')))):.0f}"
)
V["d4shm"] = (
    f"{max((100 * x['mean'] / np.mean(N[k]['oa']) for x, k in zip(d4, ('YA', 'TD', 'ASD SIBLING', 'R1|eyesclosed', 'R2|eyesclosed')))):.0f}"
)
rng = np.random.default_rng(0)
for d in ("R1", "R2"):
    f, a, g_ = pol(d, "eyesclosed", "localA")
    for i, l in enumerate((0, 45, 90, 135)):
        x = sf(a[(g_ >= l) & (g_ < l + 45.001)])
        V[f"bin|{d}|{i}"] = (
            f"{pc(x['mean'])} [{PF(x['p'])}], n = {int(((g_ >= l) & (g_ < l + 45.001)).sum())}"
        )
        V[f"binv|{d}|{i}"] = pc(x["mean"])
    ob = a[f].mean() - a[~f].mean()
    q = [(lambda z: a[z].mean() - a[~z].mean())(rng.permutation(f)) for _ in range(20000)]
    V[f"bindp|{d}"] = PF(np.mean(np.abs(q) >= abs(ob)))
V["TABLE_BIN"] = (
    "| Phase difference of alpha | 0–45° | 45–90° | 90–135° | 135–180° |\n|:---------|:-------|:-------|:-------|:-------|\n"
    + "\n".join(
        (
            f"| {d} | " + " | ".join((V[f"bin|{d}|{i}"] for i in range(4))) + " |"
            for d in ("R1", "R2")
        )
    )
)
for d in ("R1", "R2"):
    x = sf(
        [y["p4o2"]["skew"] for y in A5 if y["d"] == d and y["t"] == "eyesclosed" and ("p4o2" in y)]
    )
    V[f"p4sk|{d}"] = n(x["mean"], 2, True)
    V[f"p4skp|{d}"] = PF(x["p"])
from scipy.stats import wilcoxon

C6 = {(x["d"], x["s"], x["t"]): x for x in J("V6C.json")}
rg = np.random.default_rng(4)
SH = {}
for d in ("R1", "R2"):
    for c in ("Oz", "Pz"):
        ss = sorted(
            {
                k[1]
                for k in R6
                if k[0] == d and all(((d, k[1], t) in R6 and c in R6[d, k[1], t] for t in e))
            }
        )
        for t in e:
            G_ = lambda k: np.array([C6[d, s, t][c][k] for s in ss])
            ep, ex = (G_("ep"), G_("ep") - np.array([R6[d, s, t][c]["ep_f"][0] for s in ss]))
            f = lambda num, i=slice(None): 100 * num[i].mean() / ex[i].mean()
            a_ = ep - G_("d_2f")
            bt = [f(a_, rg.integers(0, len(ss), len(ss))) for _ in range(4000)]
            lo, hi = np.percentile(bt, [2.5, 97.5])
            z = t == "eyesclosed"
            K = f"sh|{d}|{c}|{t}"
            V[K] = f"{f(a_):.0f}"
            V[K + "|ci"] = f"{f(a_):.0f} % [{lo:.0f}, {hi:.0f}]"
            SH[K] = [f(ep - G_(k)) for k in ("d_up", "d_dn", "d_other", "inv")] + [
                f(G_("e0_" + q) - G_("e_" + q)) for q in ("up", "dn")
            ]
            V[K + "|r"] = f"{np.corrcoef(ex, G_('oa') ** 2)[0, 1]:.2f}"
            V[K + "|ro"], V[K + "|rd"] = [
                f"{100 * np.sqrt((G_(k) ** 2).mean()):.2f}" for k in ("oa", "oa_d")
            ]
            V[K + "|med"] = m3(np.median(ex))
            V[K + "|mean"] = m3(ex.mean())
        E_ = np.array(
            [R6[d, s, "eyesclosed"][c]["ep"][0] - R6[d, s, "eyesopen"][c]["ep"][0] for s in ss]
        )
        V[f"st|{d}|{c}|med"] = m3(np.median(E_))
        V[f"st|{d}|{c}|w"] = PF(wilcoxon(E_).pvalue)
        V[f"st|{d}|{c}|pos"] = f"{100 * (E_ > 0).mean():.0f}"
        for k in ("d_2f", "d_up", "d_dn", "d_other"):
            x = sf(
                [
                    C6[d, s, "eyesclosed"][c][k]
                    - C6[d, s, "eyesclosed"][c]["ep"]
                    - (C6[d, s, "eyesopen"][c][k] - C6[d, s, "eyesopen"][c]["ep"])
                    for s in ss
                ]
            )
            V[f"sc|{d}|{c}|{k}"], V[f"scp|{d}|{c}|{k}"] = (m3(x["mean"]), PF(x["p"]))
EC = [SH[f"sh|{d}|{c}|eyesclosed"] for d in ("R1", "R2") for c in ("Oz", "Pz")]
for i, nm in enumerate(("up", "dn", "oth", "inv", "eup", "edn")):
    V[f"rg|{nm}"] = f"{min((x[i] for x in EC)):.0f}–{max((x[i] for x in EC)):.0f}"
V["rg|eq"] = f"{min((min(x[4:]) for x in EC)):.0f}–{max((max(x[4:]) for x in EC)):.0f}"
V["rg|two"] = f"{min((min(x[:2]) for x in EC)):.0f}–{max((max(x[:2]) for x in EC)):.0f}"
shr = (
    lambda i, nm: f"| Excess removed with eyes closed: {nm} | "
    + " | ".join((f"{x[i]:.0f} %" for x in EC))
    + " |"
)
V["TABLE_EP"] += (
    "\n| Excess removed with eyes closed: 2*f* band delayed | "
    + " | ".join((V[f"sh|{d}|{c}|eyesclosed|ci"] for d in ("R1", "R2") for c in ("Oz", "Pz")))
    + " |\n"
    + "\n".join(
        (
            shr(0, "2*f* + 5 Hz delayed"),
            shr(1, "2*f* − 5 Hz delayed"),
            shr(4, "2*f* + 5 Hz delayed, equal power"),
            shr(5, "2*f* − 5 Hz delayed, equal power"),
            shr(2, "all else above 13 Hz delayed"),
            shr(3, "2*f* band inverted"),
        )
    )
    + "\n| Excess removed with eyes open: 2*f* band delayed | "
    + " | ".join(
        (
            V[f"sh|{d}|{c}|eyesopen|ci"] if (d, c) != ("R2", "Pz") else "excess too small"
            for d in ("R1", "R2")
            for c in ("Oz", "Pz")
        )
    )
    + " |\n| Closed − open, median (share positive) | "
    + " | ".join(
        (
            f"{V[f'st|{d}|{c}|med']} ({V[f'st|{d}|{c}|pos']} %)"
            for d in ("R1", "R2")
            for c in ("Oz", "Pz")
        )
    )
    + " |"
)
