import sys, json, re, subprocess, glob, numpy as np
import values_1 as B0
from values_1 import V, n, p, J, C, Q, RE, RF, FU, spearmanr
from scipy.stats import trim_mean, binomtest

A5, B5, C5, SK, TH, ST, S5, DL, D2 = [
    J(f + ".json")
    for f in ("V5A", "V5B", "V5C", "SKEWTASK", "THIRD", "STRESS", "SIM5", "DELAY", "DELAY2")
]
pc = lambda x, d=2, plus=True: n(100 * x, d, plus)
sf = lambda v: C.signflip(np.asarray(v, float))
ci = lambda v, d=2: (
    lambda q: f"{pc(q['mean'], d)} [{pc(q['mean'] - 1.96 * q['se'], d)}, {pc(q['mean'] + 1.96 * q['se'], d)}]"
)(sf(v))
PF = lambda x: "< .0001" if x < 9.5e-05 else p(x)
GR = [
    ("YA", "Adults, task"),
    ("TD", "TD children, task"),
    ("ASD SIBLING", "Siblings, task"),
    ("R1|eyesclosed", "R1, eyes closed"),
    ("R2|eyesclosed", "R2, eyes closed"),
    ("R1|eyesopen", "R1, eyes open"),
    ("R2|eyesopen", "R2, eyes open"),
]
fu = {
    k: [x["Oz"] for x in FU if x["g"] == k.split("|")[-1] and "Oz" in x]
    for k, _ in GR
    if not k.startswith("R2")
}
import os

R2raw = {}
for f in glob.glob("results/R2/*.json"):
    r = json.load(open(f))
    R2raw[r["s"], r["state"]] = r
T = {}
for k, _ in GR:
    if "|" not in k:
        w = [x["Oz"] for x in SK if x["g"] == k and "Oz" in x]
        T[k] = dict(
            base=[x["oa"] for x in w],
            inv=[x["inv2f"][0] for x in w],
            d2=[x["del 2f"][0] for x in w],
            d5=[x["del 2f+5"][0] for x in w],
            sk=[x["sk"] for x in w],
            skew=[x["skew"] for x in w],
        )
    else:
        d, t = k.split("|")
        w = [x for x in ST if x["d"] == d and x["t"] == t]
        T[k] = dict(
            base=[x["base"][0] for x in w],
            inv=[x["inv 2f"][0] for x in w],
            d2=[x["del 2f"][0] for x in w],
            d5=[x["del 2f+5"][0] for x in w],
        )
        z = [x for x in TH if x["d"] == d and x["t"] == t and (x["ch"] == "Oz")]
        T[k]["sk"] = [x["sk"] for x in z]
    if not k.startswith("R2"):
        T[k]["low"] = [x["low"] for x in fu[k]]
    else:
        T[k]["low"] = [
            r["ch"]["Oz"]["low"]
            for (_s, t_), r in R2raw.items()
            if t_.lower() == t and "low" in r["ch"].get("Oz", {})
        ]
E5, DD, F5 = (J("V5E.json"), J("V5D.json"), J("V5F.json"))
for k, _ in GR:
    if "|" not in k:
        w = [x["Oz"] for x in F5 if x and x["g"] == k and ("Oz" in x)]
        T[k]["i5"] = [x["i5"] for x in w]
        assert abs(np.mean([x["i2"] for x in w]) - np.mean(T[k]["inv"])) < 1e-09
    else:
        d, t = k.split("|")
        T[k]["i5"] = [x["inv 2f+5"][0] for x in ST if x["d"] == d and x["t"] == t]


def pol(d, t, r):
    w = [x["r"][r] for x in E5 if x["d"] == d and x["t"] == t and (r in x["r"])]
    f = np.array([abs(x["ang"]) > 90 for x in w])
    a = np.array([x["OA"] for x in w])
    return (f, a, np.array([abs(x["ang"]) for x in w]))


V = {**V}
for d in ("R1", "R2"):
    for r in ("localA", "POz", "localB"):
        f, a, g_ = pol(d, "eyesclosed", r)
        al = sf(np.where(f, -a, a))
        V[f"po|{d}|{r}|f"] = f"{100 * f.mean():.0f}"
        V[f"po|{d}|{r}|al"], V[f"po|{d}|{r}|alp"] = (pc(al["mean"]), PF(al["p"]))
        x = sf(a[~f])
        V[f"po|{d}|{r}|nf"], V[f"po|{d}|{r}|nfp"], V[f"po|{d}|{r}|nn"] = (
            pc(x["mean"]),
            PF(x["p"]),
            str((~f).sum()),
        )
        x = sf(a[f])
        V[f"po|{d}|{r}|fl"], V[f"po|{d}|{r}|flp"] = (pc(x["mean"]), PF(x["p"]))
    f, a, g_ = pol(d, "eyesclosed", "localA")
    x = sf(a[g_ < 45])
    V[f"in|{d}"], V[f"inp|{d}"], V[f"inn|{d}"] = (pc(x["mean"]), PF(x["p"]), str((g_ < 45).sum()))
    w = [
        z["r"]["localA"]
        for z in E5
        if z["d"] == d and z["t"] == "eyesclosed" and ("localA" in z["r"])
    ]
    u = spearmanr([z["m"] for z in w], np.where(f, -a, a))
    V[f"al|{d}"], V[f"alq|{d}"], V[f"un|{d}"] = (
        f"{u[0]:.2f}",
        PF(u[1]),
        n(spearmanr([z["m"] for z in w], a)[0], 2),
    )
for g, v in DD.items():
    V[f"DD|{g}|med"], V[f"DD|{g}|null"], V[f"DD|{g}|dph"] = (
        f"{v['med']:.2f}",
        n(v["null"], 2),
        f"{abs((v['phO'] - v['phB'] + 180) % 360 - 180):.0f}",
    )
    V[f"DD|{g}|p"] = PF(v["p"])
    V[f"DD|{g}|ind"] = f"{v['absdiff']:.0f}"
    V[f"DD|{g}|rho"] = f"{v['rho']:.2f}"
for d, t in (("R1", "eyesopen"), ("R1", "eyesclosed"), ("R2", "eyesclosed")):
    w = [x for x in TH if x["d"] == d and x["t"] == t and (x["ch"] == "Oz")]
    for q in ("f,2f", "f,2f-3", "f,2f+3"):
        x = sf([y["b"][q][1] for y in w])
        V[f"tr|{d}|{t}|{q}"] = n(x["mean"], 3, True)
        V[f"trp|{d}|{t}|{q}"] = PF(x["p"])
for q in ("EyesClosed", "EyesOpen"):
    x = Q["ref|local|" + q]
    V["own|" + q], V["ownp|" + q], V["ownn|" + q] = (pc(x["mean"]), PF(x["p"]), str(x["n"]))
for k, _ in GR:
    kk = k.replace("ASD SIBLING", "SIB")
    for q in ("base", "inv", "i5", "d2", "d5", "low"):
        x = sf(T[k][q])
        V[f"T|{kk}|{q}"] = pc(x["mean"])
        V[f"Tp|{kk}|{q}"] = PF(x["p"])
    m = np.mean(T[k]["sk"], 0)
    V[f"sk|{kk}|sf"] = n(100 * m[1] / m.sum(), 0)
    V[f"sk|{kk}|ff"] = n(100 * m[2] / m.sum(), 0)
    V[f"sk|{kk}|tot"] = n(m.sum(), 3, True)


def A(d, t, path):
    o = []
    for x in A5:
        if x["d"] == d and x["t"] == t and ("main" in x):
            try:
                y = x
                for q in path.split("."):
                    y = y[q]
                o.append(y)
            except KeyError:
                pass
    return np.array(o, float)


def fA(k):
    _, d, t, path, f = k.split(":")
    v = A(d, t, path)
    return {
        "pc": lambda: pc(sf(v)["mean"]),
        "d2": lambda: n(sf(v)["mean"], 2, True),
        "d3": lambda: n(sf(v)["mean"], 3, True),
        "p": lambda: PF(sf(v)["p"]),
        "n": lambda: str(len(v)),
        "med2": lambda: f"{np.median(v):.2f}",
        "ci": lambda: ci(v),
    }[f]()


def BV(g, h, i):
    return np.array([x["o"][h][i] for x in B5 if x["g"] == g])


def fB(k):
    _, g, h, i, f = k.split(":")
    q = sf(BV(g, h, int(i)))
    return pc(q["mean"]) if f == "pc" else PF(q["p"])


g7 = [(a if "|" not in a else a.replace("|", " "), b) for a, b in GR]
V["C|min"] = (
    f"{min((C5[g][1] for g in ('YA', 'TD', 'ASD SIBLING', 'eyesclosed', 'R2EyesClosed', 'R2EyesOpen'))):.2f}"
)
V["C|max"] = ".998"
assert max((v[1] for v in C5.values())) < 0.9985
V["C|R1EO"] = n(C5["eyesopen"][1], 2)
md = [C5[g][2] for g in ("YA", "TD", "ASD SIBLING", "eyesclosed", "R2EyesClosed")]
V["C|imin"], V["C|imax"] = (f"{min(md):.2f}", f"{max(md):.2f}")
P6 = [("R1", "eyesclosed"), ("R2", "eyesclosed")]
for d, t in P6:
    a = np.array(
        [
            [x["ref"]["mastoids"]["OA"], x["ref"]["localA"]["OA"]]
            for x in A5
            if x["d"] == d and x["t"] == t and ("main" in x) and ("localA" in x["ref"])
        ]
    )
    m, l = a.T
    V[f"pr|{d}|n"] = str(len(a))
    V[f"pr|{d}|m"], V[f"pr|{d}|l"] = (pc(m.mean()), pc(l.mean()))
    V[f"pr|{d}|p"] = PF(sf(l - m)["p"])
    assert sf(l - m)["p"] < 6e-05
    V[f"pr|{d}|k"] = str(int(((m < 0) & (l > 0)).sum()))
    V[f"pr|{d}|e"] = f"{(m < 0).mean() * (l > 0).mean() * len(a):.0f}"
    V[f"K|{d}|med"] = n(np.median(A(d, t, "ref.mastoids.K")), 3, True)
bd = lambda d, t: sf(A(d, t, "band.H2f") - A(d, t, "band.Hc_eq"))
for d, t in P6:
    assert bd(d, t)["p"] < 6e-05
S_ = sorted({s for s, t in R2raw})
av = np.array(
    [
        [
            R2raw[s, "EyesClosed"]["ref"]["average"]["OA"],
            R2raw[s, "EyesOpen"]["ref"]["average"]["OA"],
        ]
        for s in S_
        if (s, "EyesClosed") in R2raw
        and (s, "EyesOpen") in R2raw
        and all(("average" in R2raw[s, t]["ref"] for t in ("EyesClosed", "EyesOpen")))
    ]
)
x = sf(av[:, 0] - av[:, 1])
V["avB"], V["avBn"], V["avBp"] = (pc(x["mean"]), str(len(av)), PF(x["p"]))
inc = [
    R2raw[s, "EyesClosed"]["ref"]["average"]["OA"]
    for s in S_
    if (s, "EyesClosed") in R2raw
    and "average" in R2raw[s, "EyesClosed"]["ref"]
    and ("OA" in R2raw[s, "EyesClosed"]["ch"].get("Oz", {}))
]
exc = [
    R2raw[s, "EyesClosed"]["ref"]["average"]["OA"]
    for s in S_
    if (s, "EyesClosed") in R2raw
    and "average" in R2raw[s, "EyesClosed"]["ref"]
    and ("OA" not in R2raw[s, "EyesClosed"]["ch"].get("Oz", {}))
]
V["ex_i"], V["ex_in"], V["ex_e"], V["ex_en"] = (
    pc(np.mean(inc)),
    str(len(inc)),
    pc(np.mean(exc)),
    str(len(exc)),
)
V["avN"] = str(len(inc) + len(exc))
pp = lambda v: (lambda q: f"{pc(q['mean'])} [{PF(q['p'])}]")(sf(v))
V["TAB1"] = (
    "| Recordings | *n* | Original | 2*f* band inverted | 2*f* + 5 Hz band inverted | 2*f* band delayed | 2*f* + 5 Hz band delayed | Below 13 Hz only |\n|:----------|:--|:------|:------|:------|:------|:------|:------|\n"
    + "\n".join(
        (
            f"| {b} | {len(T[a]['base'])} | "
            + " | ".join(
                (
                    ci(T[a][q]).replace(" [", "<br>[")
                    for q in ("base", "inv", "i5", "d2", "d5", "low")
                )
            )
            + " |"
            for a, b in GR
        )
    )
)
hol = lambda i, q: PF(RE["Oz|holm|" + q][i])
e = ("eyesclosed", "eyesopen")
R = lambda t, q: RE[f"Oz|{t}|{q}"]
row = lambda a, f, ver: f"| {a} | " + " | ".join((f"{f(t)}, {v}" for t, v in zip(e, ver))) + " |"
ok, no = ("held", "**failed**")
V["TAB2"] = (
    "| Prediction at Oz | Eyes closed | Eyes open |\n|:--------------------|:--------------|:--------------|\n| *R1 (n = 60; Holm over the two states)* | | |\n"
    + "\n".join(
        [
            row(
                "1. OA < 0",
                lambda t: f"{pc(R(t, 'P1')['mean'])} (p = {hol(e.index(t), 'P1')})",
                (ok, no),
            ),
            row(
                "2. OA above zero-ward shift",
                lambda t: f"{pc(R(t, 'P1')['mean'])} to {pc(R(t, 'swap')['mean'])} (p = {hol(e.index(t), 'P2')})",
                (ok, no),
            ).replace(
                "OA above zero-ward shift",
                "OA becomes less negative when activity above 13 Hz is delayed by 1 s",
            ),
            row(
                "3. Im *b* < 0",
                lambda t: f"{n(R(t, 'P3')['mean'], 3)} (p = {hol(e.index(t), 'P3')})",
                (ok, no),
            ),
            row(
                "4. OA in one half correlates with rise share in the other",
                lambda t: f"ρ = {R(t, 'P4')['mean']:.2f} (p = {hol(e.index(t), 'P4')})",
                (ok, ok),
            ),
            row(
                "5. *K* > 0",
                lambda t: f"{n(R(t, 'P5')['mean'], 3, True)} (p = {hol(e.index(t), 'P5')})",
                (ok, ok),
            ),
            row(
                "6. Sign from the task data orients more than half",
                lambda t: f"{R(t, 'P6')['k']} of 60 (p = {hol(e.index(t), 'P6')})",
                (ok, no),
            ),
            f"| 7. OA more negative with eyes closed, less so after the delay | {pc(RE['Oz|P7a']['mean'])} (p {PF(RE['Oz|P7a']['p'])}), {pc(RE['Oz|P7_swap']['mean'])} after the delay, held | |",
            "| *R2 (Holm over A–C)* | | |",
            f"| A. The part of OA that follows activity above 13 Hz is negative (n = 73) | {pc(Q['Oz|EyesClosed|H']['mean'])} (p = {PF(Q['Oz|holm'][0])}), held | |",
            f"| B. OA more negative with eyes closed (65 pairs) | {pc(Q['Oz|B_ECmEO']['mean'])} (p = {PF(Q['Oz|holm'][1])}), held | |",
            f"| C. OA > 0 (n = 70) | | {pc(Q['Oz|C_OA_EO']['mean'])} (p = {PF(Q['Oz|holm'][2])}), **failed** |",
        ]
    )
)
h3 = "| | Adults | TD children | Siblings |\n|:-------------------------|:-------------|:-------------|:-------------|\n"
cp = lambda q: f"{pc(q['mean'])} ({100 * q['se']:.2f}) [{PF(q['p'])}]"
MA = B0.MA
G_ = B0.G
F_ = B0.F
V["TABLE_S1"] = h3 + "\n".join(
    (
        f"| {a} | " + " | ".join((cp(MA[g + "_var"][k]) for g in G_.values())) + " |"
        for a, k in B0.rows
    )
)
V["TABLE_S2"] = (
    h3
    + "\n".join(
        (
            f"| {a} | " + " | ".join((cp(MA[g + "_var"][k]) for g in G_.values())) + " |"
            for a, k in (
                ("Pz, 0.1–13 Hz", "lp13"),
                ("Pz, 7–13 Hz", "b7_13"),
                ("Pz, 13–30 Hz", "b13_30"),
                ("Pz, 7–30 Hz", "b7_30"),
                ("Oz, 7–13 Hz", "Oz_b7_13"),
                ("Oz, 13–30 Hz", "Oz_b13_30"),
                ("Oz, 7–30 Hz", "Oz_b7_30"),
            )
        )
    )
    + "\n"
    + "\n".join(
        (
            f"| {a} | "
            + " | ".join((cp(F_[f"C2|{g}|Pz|resid|zero|{k}|A"]) for g in G_.values()))
            + " |"
            for a, k in (
                ("Pz, spacing 8 ms", "O2"),
                ("Pz, spacing 16 ms", "O2d2"),
                ("Pz, spacing 32 ms", "O2d4"),
                ("Pz, spacing 64 ms", "O2d8"),
            )
        )
    )
    + "\n| Pz, skewness of differences | "
    + " | ".join(
        (
            (lambda q: f"{n(q['mean'], 3, True)} ({q['se']:.3f}) [{PF(q['p'])}]")(
                F_[f"C2|{g}|Pz|resid|zero|skew|A"]
            )
            for g in G_.values()
        )
    )
    + " |"
)
CO = B0.CO
V["TABLE_S3"] = h3 + "\n".join(
    (
        f"| {c}, {a} | "
        + " | ".join(
            (
                (
                    lambda q: f"{(pc(q['mean']) if k[0] == 'O' else n(q['mean'], 3, True))} [{PF(q['p'])}]"
                )(sf([x[c][k] for x in CO if x["g"] == gn and c in x]))
                for gn in B0.PG.values()
            )
        )
        + " |"
        for c in ("Pz", "Oz")
        for a, k in (
            ("OA", "O2_same"),
            ("OA, >13 Hz delayed 1 s", "O2_swap"),
            ("Re *b*", "b_re"),
            ("Im *b*", "b_im"),
            ("*K*", "b_K"),
        )
    )
)
V["TABLE_S4"] = (
    "| Signal | OA | *H* | *E* | Half period | Full period | 2*f* band displaced | Other >13 Hz displaced | All >13 Hz displaced | Below 13 Hz |\n|:-----------------|:---|:---|:---|:---|:---|:---|:---|:---|:---|\n"
    + "\n".join(
        (
            f"| {q} | "
            + " | ".join((pc(np.mean([x[q][i] for x in S5]), 1) for i in range(9)))
            + " |"
            for q in S5[0]
        )
    )
)
V["TABLE_S5"] = (
    "| Recordings, quantity | 25 Hz | 30 Hz | 35 Hz | 40 Hz | 45 Hz |\n|:-------------------|:---|:---|:---|:---|:---|\n"
    + "\n".join(
        (
            f"| {b}, {nm} | "
            + " | ".join((pp(BV(a, h, i)) for h in ("25", "30", "35", "40", "45")))
            + " |"
            for a, b in g7
            for nm, i in (("OA", 0), ("*H* of the 2*f* band", 1))
        )
    )
)


def sp(a, c):
    w = (
        [x["Oz"]["sp"][c] for x in DL if x["g"] == a.split("|")[-1] and "Oz" in x]
        if not a.startswith("R2")
        else [x["sp"][c] for x in D2 if x["g"].lower() == a.split("|")[1]]
    )
    return pp(w)


V["TABLE_S6"] = (
    "| Recordings | Original | Cut at 11 Hz | 13 Hz | 15 Hz | 16 Hz |\n|:------------|:---|:---|:---|:---|:---|\n"
    + "\n".join(
        (
            f"| {b} | {pc(np.mean(T[a]['base']))} | "
            + " | ".join((sp(a, c) for c in ("11", "13", "15", "16")))
            + " |"
            for a, b in GR
        )
    )
)
rf = [
    ("mastoids", "Mastoids"),
    ("average", "Average"),
    ("Cz", "Cz"),
    ("T7T8", "T7, T8"),
    ("localA", "POz, O1, O2"),
    ("POz", "POz"),
    ("localB", "Pz, PO7, PO8"),
]


def rr(d, t, q):
    f = lambda z: A(d, t, f"ref.{q}.{z}")
    w = f("OA")
    return f"{len(w)} | {pp(w)} | {pp(f('H'))} | {n(f('re').mean(), 2, True)} | {n(f('im').mean(), 2, True)} | {n(f('K').mean(), 3, True)} [{PF(sf(f('K'))['p'])}] | {np.median(f('r')):.2f}"


V["TABLE_S7"] = (
    "| Reference of Oz | *n* | OA | *H* | Re *b* | Im *b* | *K* | *r* |\n|:-------------|:--|:------|:------|:---|:---|:------|:---|\n"
    + "\n".join(
        (
            f"| *{d}, {tn}* | | | | | | | |\n"
            + "\n".join((f"| {nm} | {rr(d, t, q)} |" for q, nm in rf))
            for d in ("R1", "R2")
            for t, tn in (("eyesclosed", "eyes closed"), ("eyesopen", "eyes open"))
        )
    )
)
h5 = "| | R1, closed | R1, open | R2, closed | R2, open |\n|:---------------------|:-----------|:-----------|:-----------|:-----------|\n"
r2 = lambda t, c, q: np.array(
    [r["ch"][c][q] for (s, t_), r in R2raw.items() if t_.lower() == t and q in r["ch"].get(c, {})]
)
r1 = lambda t, c, q: np.array([x[c][q] for x in FU if x["g"] == t and c in x])


def four(f):
    return " | ".join((f(g, t) for g in (r1, r2) for t in e))


body = []
for c in ("Oz", "Pz"):
    for a, q in (
        ("OA", "OA"),
        ("2*f* band delayed", "harm"),
        ("other >13 Hz delayed", "rest"),
        ("below 13 Hz only", "low"),
    ):
        body.append(f"| {c}, {a} | " + four(lambda g, t: pp(g(t, c, q))) + " |")
    body.append(
        f"| {c}, *H* | " + four(lambda g, t: pp((g(t, c, "OA") - g(t, c, "inv")) / 2)) + " |"
    )
    body.append(
        f"| {c}, *E* | " + four(lambda g, t: pp((g(t, c, "OA") + g(t, c, "inv")) / 2)) + " |"
    )
CR = {
    (t, c): [x["ch"][c] for x in B0.RR_.values() if x["state"] == t]
    for t in e
    for c in ("Oz", "Pz")
}
r1c = lambda t, c, q: np.array([x[q] for x in CR[t, c]])
for c in ("Oz", "Pz"):
    n3 = lambda v: (lambda q: f"{n(q['mean'], 3, True)} [{PF(q['p'])}]")(sf(v))
    two = lambda f: " | ".join((f(g, t) for g in (r1c, r2) for t in e))
    body.append(f"| {c}, Im *b* | " + two(lambda g, t: n3(g(t, c, "b_im"))) + " |")
    body.append(f"| {c}, *K* | " + two(lambda g, t: n3(g(t, c, "b_K"))) + " |")
    body.append(
        f"| {c}, rise share, % | "
        + two(
            lambda g, t: (lambda q: f"{50 + 100 * q['mean']:.1f} [{PF(q['p'])}]")(
                sf(g(t, c, "rise"))
            )
        )
        + " |"
    )
    body.append(
        f"| {c}, OA at low / middle / high alpha amplitude | "
        + two(lambda g, t: " / ".join((pc(z) for z in g(t, c, "ter").mean(0))))
        + " |"
    )
V["TABLE_S8"] = h5 + "\n".join(body)
V["TABLE_S10"] = (
    "| Reference of Oz | Recordings with alpha inverted, % | OA, those with alpha inverted | OA, the others | OA after aligning alpha polarity |\n|:---------------|:------|:------|:------|:------|\n"
    + "\n".join(
        (
            f"| {d}, {nm} | "
            + V[f"po|{d}|{r}|f"]
            + " | "
            + V[f"po|{d}|{r}|fl"]
            + " ["
            + V[f"po|{d}|{r}|flp"]
            + "] | "
            + V[f"po|{d}|{r}|nf"]
            + " ["
            + V[f"po|{d}|{r}|nfp"]
            + "] | "
            + V[f"po|{d}|{r}|al"]
            + " ["
            + V[f"po|{d}|{r}|alp"]
            + "] |"
            for d in ("R1", "R2")
            for r, nm in (("localA", "POz, O1, O2"), ("POz", "POz"), ("localB", "Pz, PO7, PO8"))
        )
    )
)
V["dEO|R1"] = V["R|Oz|P7_same"]
V["neg|Oz"] = ""
for t in e:
    V["mK|" + t] = n(np.median(A("R1", t, "ref.mastoids.K")), 3, True)
for c in ("Oz", "Pz"):
    x = EP = B0.EPD[c]["net"]
    V[f"Eci|{c}"] = (
        f"{n(1000.0 * (x['mean'] - 1.96 * x['se']), 2, True)} to {n(1000.0 * (x['mean'] + 1.96 * x['se']), 2, True)}"
    )
    V[f"E3|{c}|dEP"], V[f"E3|{c}|fl"], V[f"E3|{c}|net"] = [
        n(1000.0 * B0.EPD[c][q]["mean"], 2, True) for q in ("dEP", "dEPfloor", "net")
    ]
V["EOm1p"] = ""
V["farOA"] = ""


def sub(m):
    k = m.group(1)
    if k[:2] == "A:":
        return fA(k)
    if k[:2] == "B:":
        return fB(k)
    if k[:2] == "C:":
        _, g, i, f = k.split(":")
        return n(C5[g][int(i)], int(f[1]))
    if k[0] == "%":
        k = k[1:]
        if k in V:
            x = float(V[k].replace("−", "-"))
            return pc(x)
        path, d = k.rsplit(":", 1)
        return pc(F_[path]["mean"], int(d))
    if k in V:
        return V[k]
    path, d = k.rsplit(":", 1)
    return n(F_[path]["mean"], int(d))
