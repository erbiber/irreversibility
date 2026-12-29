from values_3 import *
from scipy.stats import spearmanr

Q = lambda k: json.load(open("results/" + k))
A1, A2, A3, A4, AD = (
    Q("SRC1.json"),
    Q("SRC2.json"),
    Q("SRC3.json"),
    Q("SRC4.json"),
    Q("SRCD.json"),
)
g = lambda S, d, t: [x for x in S if x["d"] == d and x["t"] == t]
P2 = lambda v: f"{pc(np.mean(v))} [{PF(sf(v)['p'])}]"
r2 = lambda x: n(x, 2, True)
AE, AV = (Q("SRCE.json"), Q("SRC3.json"))
rows = {k: [] for k in ("n", "A", "B", "rat", "oa", "0.8", "1.0", "1.25", "rho", "rd")}
hdr = []
for k, nm in (("P4O2", "P4–O2"), ("P3O1", "P3–O1")):
    for d in ("R1", "R2"):
        w = [x for x in g(A1, d, "closed") if k in x]
        z = {x["s"]: x[k] for x in g(AE, d, "closed") if k in x}
        W = [x[k] for x in w]
        oa = [x["oa"] for x in W]
        dd = [x["oaA"] - x["oaO"] for x in W]
        rd_ = spearmanr(dd, oa)
        lr = [x["lr"] for x in W]
        rh = spearmanr(lr, oa)
        K = f"s|{k}|{d}|"
        V[K + "A"], V[K + "B"] = (
            pc(np.mean([x["oaA"] for x in W])),
            pc(np.mean([x["oaO"] for x in W])),
        )
        V[K + "ratio"] = f"{np.exp(np.mean(lr)):.2f}"
        V[K + "rd"] = r2(rd_[0])
        V[K + "ph"] = spearmanr([x["ph"] for x in W], oa)[1]
        V[K + "rho"] = r2(rh[0])
        hdr.append(f"{nm}, {d}")
        rows["n"].append(str(len(w)))
        rows["A"].append(P2([x["oaA"] for x in W]))
        rows["B"].append(P2([x["oaO"] for x in W]))
        rows["rat"].append(V[K + "ratio"])
        rows["oa"].append(P2(oa))
        [rows[c].append(P2([z[x["s"]][c] for x in w])) for c in ("0.8", "1.0", "1.25")]
        rows["rd"].append(f"{r2(rd_[0])} [{PF(rd_[1])}]")
        rows["rho"].append(f"{r2(rh[0])} [{PF(rh[1])}]")
V["TABLE_P4"] = (
    "| | "
    + " | ".join(hdr)
    + " |\n|:------------------|"
    + ":------|" * 4
    + "\n"
    + "\n".join(
        (
            f"| {l} | " + " | ".join(rows[k]) + " |"
            for k, l in (
                ("n", "*n*"),
                ("A", "OA, parietal electrode"),
                ("B", "OA, occipital electrode"),
                ("rat", "Amplitude ratio"),
                ("oa", "OA of the derivation"),
                ("0.8", "OA with ratio 0.8 in every recording"),
                ("1.0", "OA with ratio 1"),
                ("1.25", "OA with ratio 1.25"),
                ("rho", "ρ, log ratio with OA of the derivation"),
                ("rd", "ρ, difference in OA (parietal − occipital) with OA of the derivation"),
            )
        )
    )
)
_g = np.random.default_rng(1)
add = {l: [] for l in ("raw", "0.8", "1.0", "1.25", "sh")}
for k in ("P4O2", "P3O1"):
    M = [
        np.array(
            [[x[k][v] for v in ("raw", "0.8", "1.0", "1.25")] for x in g(AE, d, "closed") if k in x]
        )
        for d in ("R1", "R2")
    ]
    bt = []
    for _ in range(4000):
        bt.append(
            100
            * (
                M[0][_g.integers(0, len(M[0]), len(M[0]))].mean(0)
                - M[1][_g.integers(0, len(M[1]), len(M[1]))].mean(0)
            )
        )
    bt = np.array(bt)
    e_ = 100 * (M[0].mean(0) - M[1].mean(0))
    lo, hi = np.percentile(bt, [2.5, 97.5], 0)
    for i, v in enumerate(("raw", "0.8", "1.0", "1.25")):
        V[f"s|{k}|g|{v}"] = f"{n(e_[i], 2, True)} [{n(lo[i], 2, True)}, {n(hi[i], 2, True)}]"
        add[v].append(V[f"s|{k}|g|{v}"])
    q_ = 100 * (1 - bt[:, 2] / bt[:, 0])
    V[f"s|{k}|sh"] = (
        f"{100 * (1 - e_[2] / e_[0]):.0f} % [{np.percentile(q_, 2.5):.0f}, {np.percentile(q_, 97.5):.0f}]"
    )
    add["sh"].append(V[f"s|{k}|sh"])
V["TABLE_P4"] += "\n" + "\n".join(
    (
        f"| {l} | {add[v][0]} | | {add[v][1]} | |"
        for v, l in (
            ("raw", "R1 − R2, as recorded"),
            ("0.8", "R1 − R2, ratio 0.8"),
            ("1.0", "R1 − R2, ratio 1"),
            ("1.25", "R1 − R2, ratio 1.25"),
            ("sh", "Share of R1 − R2 removed by ratio 1"),
        )
    )
)
V["s|P4O2|php"] = PF(min((V[f"s|P4O2|{d}|ph"] for d in ("R1", "R2"))))
import statsmodels.api as sm
from scipy.stats import rankdata


def par(x, y, Z):
    R = lambda a: (lambda A: rankdata(a) - A @ np.linalg.lstsq(A, rankdata(a), rcond=None)[0])(
        np.column_stack([np.ones(len(a)), rankdata(Z)])
    )
    return np.corrcoef(R(x), R(y))[0, 1]


u = g(A3, "R1", "open")
V["s|F1a"], V["s|F1b"] = [
    r2(par([x["oa"] for x in u], [x["hf"] for x in u], [x[k] for x in u])) for k in ("ap", "bp")
]
u = [x for x in g(A1, "R1", "open") if "emgT" in x]
V["s|tmp"] = r2(spearmanr([x["oa"] for x in u], [x["emgT"] for x in u])[0])
u = g(AE, "R1", "open")
V["s|imb"] = r2(spearmanr([x["oa"] for x in u], [x["b"][1] for x in u])[0])
a, b_ = (g(A3, "R1", "open"), g(A3, "R2", "open"))
y_ = 100 * np.array([x["oa"] for x in a + b_])
f_ = sm.OLS(
    y_, sm.add_constant(np.c_[np.r_[np.ones(len(a)), np.zeros(len(b_))], [x["hf"] for x in a + b_]])
).fit(cov_type="HC3")
V["s|adj0"] = n(y_[: len(a)].mean() - y_[len(a) :].mean(), 2, True)
V["s|adj1"] = (
    f"{n(f_.params[1], 2, True)} [{n(f_.conf_int()[1][0], 2, True)}, {n(f_.conf_int()[1][1], 2, True)}]"
)
from scipy.stats import t as TT

hf = {d: [x["hf"] for x in g(A3, d, "open")] for d in ("R1", "R2")}
oa = {d: [x["oa"] for x in g(A3, d, "open")] for d in ("R1", "R2")}


def pr(d, z):
    u = g(A3, d, "open")
    r_ = par([x["oa"] for x in u], [x["hf"] for x in u], [x[z] for x in u])
    k = len(u) - 3
    return (r_, 2 * TT.sf(abs(r_) * np.sqrt(k / (1 - r_ * r_)), k))


q_ = pr("R2", "bp")
V["s|F2b"], V["s|F2bp"] = (r2(q_[0]), PF(q_[1]))
AG = Q("SRCG.json")
fr = lambda q: f"{r2(q[0])} [{PF(q[1])}]"
HV = {d: np.array([x["half"] for x in g(AD, d, "open")]) for d in ("R1", "R2")}
rw = [
    ("OA with fast amplitude", lambda d: fr(spearmanr(hf[d], oa[d]))),
    ("… first half, OA from the second", lambda d: fr(spearmanr(HV[d][:, 2], HV[d][:, 1]))),
    ("… second half, OA from the first", lambda d: fr(spearmanr(HV[d][:, 3], HV[d][:, 0]))),
    ("… alpha amplitude held constant", lambda d: fr(pr(d, "ap"))),
    ("… 20–30 Hz amplitude held constant", lambda d: fr(pr(d, "bp"))),
    (
        "OA with fast amplitude at T7 and T8",
        lambda d: fr(
            (lambda u: spearmanr([x["oa"] for x in u], [x["emgT"] for x in u]))(
                [x for x in g(A1, d, "open") if "emgT" in x]
            )
        ),
    ),
    (
        "OA with Im *b*",
        lambda d: fr(
            (lambda u: spearmanr([x["oa"] for x in u], [x["b"][1] for x in u]))(g(AE, d, "open"))
        ),
    ),
]
for c in ("Oz", "Pz"):
    for d in ("R1", "R2"):
        a, b_ = [{x["s"]: x[c] for x in g(AG, d, t) if c in x} for t in ("closed", "open")]
        ss = sorted(set(a) & set(b_))
        e_ = 100 * np.array([a[i][0] - b_[i][0] for i in ss])
        da = np.array([a[i][1] - b_[i][1] for i in ss])
        f_ = sm.OLS(e_, sm.add_constant(da)).fit(cov_type="HC3")
        K = f"s|da|{d}|{c}|"
        z = spearmanr(e_, da)
        V[K + "r"], V[K + "rp"] = (r2(z[0]), fr(z))
        V[K + "d"] = n(e_.mean(), 2, True)
        V[K + "c"] = (
            f"{n(f_.params[0], 2, True)} [{n(f_.conf_int()[0][0], 2, True)}, {n(f_.conf_int()[0][1], 2, True)}]"
        )
        V[K + "nf"] = f"{100 * np.mean(da <= 0):.0f} %"
    for l, k in (
        (f"Absolute OA less copies at {c}, closed − open (points)", "d"),
        (f"… correlation with the change in alpha at {c}", "rp"),
        ("… at equal alpha amplitude [95 % CI] (points)", "c"),
        ("… recordings without a fall in alpha", "nf"),
    ):
        rw.append((l, lambda d, c=c, k=k: V[f"s|da|{d}|{c}|{k}"]))
RV = Q("RV10.json")
VA = Q("V6A.json")
CN = [
    ("YA", "Adults, task"),
    ("TD", "TD, task"),
    ("ASD SIBLING", "Siblings, task"),
    (("R1", "closed"), "R1, closed"),
    (("R2", "closed"), "R2, closed"),
    (("R1", "open"), "R1, open"),
    (("R2", "open"), "R2, open"),
]
gv = lambda k: [
    x
    for x in VA
    if (
        x.get("g") == k
        if isinstance(k, str)
        else x.get("d") == k[0] and x.get("t") == "eyes" + k[1]
    )
]
gr = lambda k: [
    x
    for x in RV
    if (x.get("g") == k if isinstance(k, str) else x.get("d") == k[0] and x.get("t") == k[1])
]
nk = lambda k: k if isinstance(k, str) else k[0]
RWS = []
for c in ("Oz", "Pz"):
    w = {k: [x[c] for x in gv(k) if c in x] for k, _ in CN}
    cl = {
        k: {q_: np.array([x[q_] for x in w[k]]) for q_ in ("oa", "i_2f", "i_up", "i_dn")} for k in w
    }
    RWS.append(
        (f"{c}: *n*; with negative OA", [f"{len(w[k])}; {(cl[k]['oa'] < 0).sum()}" for k, _ in CN])
    )
    if c == "Pz":
        RWS.append(("Pz: OA", [P2(cl[k]["oa"]) for k, _ in CN]))
        RWS.extend(
            (
                (f"Pz: {l} inverted", [P2(cl[k][q_]) for k, _ in CN])
                for q_, l in (("i_2f", "2*f*"), ("i_up", "2*f* + 5 Hz"), ("i_dn", "2*f* − 5 Hz"))
            )
        )
    for q_, l in (("i_2f", "2*f*"), ("i_up", "2*f* + 5 Hz"), ("i_dn", "2*f* − 5 Hz")):
        RWS.append(
            (
                f"{c}: turned positive, {l}",
                [f"{100 * np.mean(cl[k][q_][cl[k]['oa'] < 0] > 0):.0f} %" for k, _ in CN],
            )
        )
    for q_, l in (("i_up", "2*f* + 5 Hz"), ("i_dn", "2*f* − 5 Hz")):
        RWS.append(
            (
                f"{c}: 2*f* inverted minus {l} inverted",
                [P2(cl[k]["i_2f"] - cl[k][q_]) for k, _ in CN],
            )
        )
    RWS.append((f"{c}: *H*, 2*f* band", [P2((cl[k]["oa"] - cl[k]["i_2f"]) / 2) for k, _ in CN]))
    RWS.append((f"{c}: *E*, 2*f* band", [P2((cl[k]["oa"] + cl[k]["i_2f"]) / 2) for k, _ in CN]))
    for k, _ in CN:
        if k in (("R1", "open"), ("R2", "open")):
            continue
        V[f"w|{nk(k)}|{c}|2f"] = f"{100 * np.mean(cl[k]['i_2f'][cl[k]['oa'] < 0] > 0):.0f} %"
        V[f"w|{nk(k)}|{c}|H"] = pc(((cl[k]["oa"] - cl[k]["i_2f"]) / 2).mean())
    for q_, l in (("d_up", "2*f* + 5 Hz"), ("d_dn", "2*f* − 5 Hz")):
        RWS.append((f"{c}: {l} delayed by 1 s", [P2([x[q_] for x in w[k]]) for k, _ in CN]))
    if c == "Oz":
        RWS.append(
            (
                "Oz: *f* − 5 Hz inverted",
                ["–"] * 5 + [P2([x[2] for x in Q("W13.json") if x[0] == d]) for d in ("R1", "R2")],
            )
        )
    if c == "Oz":
        z = {k: [x["Oz"] for x in gr(k) if "Oz" in x] for k, _ in CN}
        for q_, l in (
            ("H_up", "*H*, 2*f* + 5 Hz at equal power"),
            ("H_dn", "*H*, 2*f* − 5 Hz at equal power"),
            ("al2", "alpha (*f* ± 2 Hz) inverted"),
            ("al3", "alpha (*f* ± 3 Hz) inverted"),
        ):
            RWS.append((f"Oz: {l}", [P2([x[q_] for x in z[k]]) for k, _ in CN]))
        for k in ("YA", "TD", "ASD SIBLING"):
            V[f"w|{k}|al2"] = pc(np.mean([x["al2"] for x in z[k]]))
        V["w|TD|eqdn"] = pc(np.mean([x["H_dn"] for x in z["TD"]]))
hd = "| | " + " | ".join((l for _, l in CN)) + " |\n|:------------------|" + ":-------|" * 7 + "\n"
V["TABLE_FLIP"] = hd + "\n".join((f"| {l} | " + " | ".join(v) + " |" for l, v in RWS))
LR = []
for n_, l in (("o12", "O1, O2"), ("po", "POz, O1, O2")):
    for i_, l2 in ((0, "OA"), (1, "2*f* inverted")):
        o_ = []
        for k, _ in CN:
            u = [x["loc_" + n_][i_] for x in gr(k) if "loc_" + n_ in x]
            o_.append(f"{P2(u)}, {len(u)}" if u else "–")
            if u and (not (isinstance(k, tuple) and k[1] == "open")):
                V[f"w|{nk(k)}|{n_}|{'oi'[i_]}"] = pc(np.mean(u))
                V.setdefault(f"w|{nk(k)}|{n_}|p", PF(sf(u)["p"]))
        LR.append((f"Reference {l}: {l2}", o_))
V["TABLE_LOC"] = hd + "\n".join((f"| {l} | " + " | ".join(v) + " |" for l, v in LR))
for d in ("R1", "R2"):
    u = [x["p45"] for x in gr((d, "closed")) if "p45" in x]
    V[f"w|{d}|p45|o"], V[f"w|{d}|p45|p"] = (pc(np.mean(u)), PF(sf(u)["p"]))
W12_w = Q("W12.json")
WR_w = []
for k, l, wk_w in (
    ("YA", "Adults, task", "YA"),
    ("TD", "TD children, task", "TD"),
    ("ASD SIBLING", "Siblings, task", "ASD SIBLING"),
    (("R1", "closed"), "R1, eyes closed", "R1closed"),
    (("R2", "closed"), "R2, eyes closed", "R2closed"),
):
    zz_w = z[k]
    o0_w = np.mean([x["oa"] for x in zz_w])
    fr_w = lambda v: f"{np.mean(v) / o0_w:.2f}".replace("-", "−")
    vv_w = [x["Oz"] for x in gv(k) if "Oz" in x]
    WR_w.append(
        f"| {l} | {np.median([x[1] for x in W12_w if x[0] == wk_w]):.1f} | "
        + " | ".join(
            [fr_w([x[q_] for x in vv_w]) for q_ in ("i_2f", "i_dn", "i_up")]
            + [fr_w([x[q_] for x in zz_w]) for q_ in ("al2", "al3")]
        )
        + " |"
    )
V["WIDTH_ROWS"] = "\n".join(WR_w)
V["w|R1o|al2"] = pc(np.mean([x["al2"] for x in z["R1", "open"]]))
for k in ("YA", "TD", "ASD SIBLING"):
    V[f"w|{k}|pz2f"] = pc(np.mean([x["Pz"]["i_2f"] for x in gv(k) if "Pz" in x]))
md = {
    d: n(
        np.median(
            [
                y["p4o2"]["skew"]
                for y in Q("V5A.json")
                if y["d"] == d and y["t"] == "eyesclosed" and ("p4o2" in y)
            ]
        ),
        2,
        True,
    )
    for d in ("R1", "R2")
}
V[
    "TABLE_P4"
] += f"\n| Skewness of differences of the derivation: mean [p]; median | {V['p4sk|R1']} [{V['p4skp|R1']}]; {md['R1']} | {V['p4sk|R2']} [{V['p4skp|R2']}]; {md['R2']} | – | – |"
V["TABLE_P4"] += (
    "\n| OA of the derivation, 45 Hz edge | "
    + " | ".join((P2([x["p45"] for x in gr((d, "closed")) if "p45" in x]) for d in ("R1", "R2")))
    + " | – | – |"
)
V["TABLE_AUX"] = (
    "| | R1 | R2 |\n|:----------------------------------|:------------|:------------|\n"
    + "\n".join((f"| {l} | {f('R1')} | {f('R2')} |" for l, f in rw))
)
o4 = lambda d: np.mean(
    [x["hf"]["Oz"] for x in A4 if x["d"] == d and x["t"] == "open" and ("Oz" in x)]
)
V["s|powa"] = f"{10 ** (o4('R1') - o4('R2')):.1f}"
from scipy.stats import wilcoxon

for d in ("R1", "R2"):
    for c in ("Oz", "Pz"):
        a, b = [
            {x["s"]: abs(x[c][0]) - x[c][1] for x in A4 if x["d"] == d and x["t"] == t and (c in x)}
            for t in ("closed", "open")
        ]
        s_ = sorted(set(a) & set(b))
        K = f"s|x|{d}|{c}|"
        V[K + "C"], V[K + "O"] = [f"{100 * np.mean([y[i] for i in s_]):.2f}" for y in (a, b)]
        V[K + "p"] = PF(wilcoxon([a[i] - b[i] for i in s_]).pvalue)
o = {d: g(A3, d, "open") for d in ("R1", "R2")}
hf = {d: np.array([x["hf"] for x in o[d]]) for d in o}
oa = {d: np.array([x["oa"] for x in o[d]]) for d in o}
V["s|pow"] = f"{np.exp(2 * (hf['R1'].mean() - hf['R2'].mean())):.1f}"
for d in o:
    q_ = spearmanr(hf[d], oa[d])
    V[f"s|rho|{d}"], V[f"s|rhop|{d}"] = (r2(q_[0]), PF(q_[1]))
l = hf["R1"] <= np.median(hf["R1"])
V["s|lo"], V["s|lop"], V["s|hi"] = (
    pc(oa["R1"][l].mean()),
    PF(sf(oa["R1"][l])["p"]),
    pc(oa["R1"][~l].mean()),
)
V["s|dhi"] = pc(np.mean([x["d_hi"] for x in o["R1"]]))
V["s|i3"], V["s|i34"] = [pc(np.mean([x[k] for x in o["R1"]])) for k in ("i_3f", "i_3f-4")]
H = np.array([x["half"] for x in g(AD, "R1", "open")])
V["s|h1"], V["s|h2"] = (r2(spearmanr(H[:, 2], H[:, 1])[0]), r2(spearmanr(H[:, 3], H[:, 0])[0]))
te = {d: np.array([x["t_emg"] for x in g(A1, d, "open")]) for d in o}
V["s|terp"] = PF(sf(te["R1"][:, 2] - te["R1"][:, 0])["p"])
for d in o:
    q_ = spearmanr([x["skf"] for x in g(AD, d, "open")], [x["oa"] for x in g(AD, d, "open")])
    V[f"s|sk|{d}"], V[f"s|skp|{d}"] = (r2(q_[0]), PF(q_[1]))
CC = [("R1", "closed"), ("R1", "open"), ("R2", "closed"), ("R2", "open")]
row = lambda nm, f: f"| {nm} | " + " | ".join((f(d, t) for d, t in CC)) + " |"
P3 = lambda v: f"{n(1000.0 * np.mean(v), 1, True)} [{PF(sf(v)['p'])}]"


def halves(d, t, i):
    w = g(A3, d, t)
    h = np.array([x["hf"] for x in w])
    v = np.array([x["oa"] for x in w])
    m_ = h <= np.median(h)
    return P2(v[m_] if i == 0 else v[~m_])


def cor(d, t):
    w = g(A3, d, t)
    q_ = spearmanr([x["hf"] for x in w], [x["oa"] for x in w])
    return f"{r2(q_[0])} [{PF(q_[1])}]"


def eye(k):

    def f(d, t):
        if t == "closed":
            return "–"
        ok = {x["s"] for x in g(A1, d, "open")}
        return pc(np.mean([x[k] for x in A2 if x["d"] == d and x["s"] in ok]))

    return f


hfc = lambda c: lambda d, t: n(
    np.mean(
        [x["hf"][c] for x in A4 if x["d"] == d and x["t"] == t and ("Oz" in x) and (c in x["hf"])]
    ),
    2,
    True,
)
V["TABLE_FAST"] = (
    "| | R1, closed | R1, open | R2, closed | R2, open |\n|:------------------|"
    + ":------|" * 4
    + "\n"
    + "\n".join(
        [
            row("OA", lambda d, t: P2([x["oa"] for x in g(A3, d, t)])),
            row(
                "OA, activity above 2*f* + 2.5 Hz delayed",
                lambda d, t: P2([x["d_hi"] for x in g(A3, d, t)]),
            ),
            row("OA, 3*f* band inverted", lambda d, t: P2([x["i_3f"] for x in g(A3, d, t)])),
            row(
                "OA, 3*f* − 4 Hz band inverted", lambda d, t: P2([x["i_3f-4"] for x in g(A3, d, t)])
            ),
            row("Log~10~ power 55–95 Hz, Oz (µV²/Hz)", hfc("Oz")),
            row("Log~10~ power 55–95 Hz, Pz", hfc("Pz")),
            row(
                "Log~10~ power 55–95 Hz, mean of T7 and T8",
                lambda d, t: n(
                    np.mean([float(hfc(c)(d, t).replace("−", "-")) for c in ("T7", "T8")]), 2, True
                ),
            ),
            row("ρ between fast amplitude at Oz and OA", cor),
            row("OA, half with less fast activity", lambda d, t: halves(d, t, 0)),
            row("OA, half with more fast activity", lambda d, t: halves(d, t, 1)),
            row(
                "OA at low / middle / high momentary fast activity",
                lambda d, t: " / ".join(
                    (pc(z) for z in np.mean([x["t_emg"] for x in g(A1, d, t)], 0))
                ),
            ),
            row("OA 0–400 ms after eye movements", eye("near")),
            row("OA elsewhere", eye("far")),
            row(
                "Triple alpha + alpha → fast (× 10^−3^)",
                lambda d, t: P3([x["tri"]["aa>b"] for x in g(A1, d, t)]),
            ),
            row(
                "Triple alpha + fast → fast (× 10^−3^)",
                lambda d, t: P3([x["tri"]["ab>b"] for x in g(A1, d, t)]),
            ),
            row(
                "Triple slow + fast → fast (× 10^−3^)",
                lambda d, t: P3([x["tri"]["sb>b"] for x in g(A1, d, t)]),
            ),
            row(
                "Skewness of differences, 20–95 Hz",
                lambda d, t: (lambda v: f"{n(np.mean(v), 3, True)} [{PF(sf(v)['p'])}]")(
                    [x["skf"] for x in g(AD, d, t)]
                ),
            ),
        ]
    )
)
import closure_vals

_cv = closure_vals.values(n, PF)
assert not set(_cv) & set(V)
V.update(_cv)
