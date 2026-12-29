import json, sys, numpy as np
from scipy import stats as st
import fin_core as C

D = "results/CLO_"


def values(n, PF):
    T, PL, RS = [json.load(open(D + k + ".json")) for k in ("task", "plant", "rest")]
    V = {}
    G = [("YA", "Adults"), ("TD", "TD"), ("ASD SIBLING", "Siblings")]
    get = lambda g, c, k: np.array(
        [x[c][k] for x in T if x["g"] == g and x.get(c) and (k in x[c])], float
    )
    R2 = json.load(open("results/CLO2.json"))
    g2 = lambda g, c, k: np.array(
        [x[c][k] for x in R2 if x["g"] == g and c in x and (k in x[c])], float
    )
    pct = lambda v: n(100 * np.mean(v), 1, True).lstrip("+")

    def dci(d):
        h = st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
        return f"{n(100 * d.mean(), 1, True)} [{n(100 * (d.mean() - h), 1, True)}, {n(100 * (d.mean() + h), 1, True)}] ({PF(C.signflip(d)['p'])})"

    one = lambda d, m: st.t.cdf((d.mean() - m) / (d.std(ddof=1) / len(d) ** 0.5), len(d) - 1)
    cols = [(g, c, f"{l}, {c}") for c in ("Pz", "Oz") for g, l in G]
    row = lambda l, f: "| " + l + " | " + " | ".join((f(g, c) for g, c, _ in cols)) + " |"
    df = lambda a, b: lambda g, c: dci(get(g, c, a) - get(g, c, b))
    lv = lambda k: lambda g, c: pct(get(g, c, k)) if len(get(g, c, k)) else "–"
    dn = lambda a, b: lambda g, c: dci(get(g, c, a) - get(g, c, b)) if len(get(g, c, a)) else "–"
    V["TABLE_CLO"] = (
        "| | "
        + " | ".join((l for *_, l in cols))
        + " |\n|:------------------|"
        + ":-------|" * 6
        + "\n"
        + "\n".join(
            [
                row("*n*", lambda g, c: str(len(get(g, c, "n")))),
                row("*0.1–30 Hz*", lambda g, c: ""),
                row("After stimuli", lv("s_01")),
                row("After shifted onsets", lv("d_01")),
                row("Phase-randomised copies", lambda g, c: pct(g2(g, c, "ct"))),
                row("Copies made in blocks of 60 s", lambda g, c: pct(g2(g, c, "cb"))),
                row("Copies as first planned", lv("c_01")),
                row("After stimuli, trials matched to the next row", lv("sb_01")),
                row("Same timing without a stimulus", lv("b_01")),
                row("Stimuli − shifted onsets", df("s_01", "d_01")),
                row("Stimuli − copies", lambda g, c: dci(g2(g, c, "s") - g2(g, c, "ct"))),
                row("Stimuli − copies as first planned", df("s_01", "c_01")),
                row("Stimuli − no stimulus", dn("sb_01", "b_01")),
                row("*After a further high-pass filter*", lambda g, c: ""),
                row("After stimuli, 0.25 Hz", lambda g, c: pct(g2(g, c, "s0.25"))),
                row("After stimuli, 0.5 Hz", lambda g, c: pct(g2(g, c, "s0.5"))),
                row("*After a further 1 Hz high-pass filter*", lambda g, c: ""),
                row("After stimuli", lv("s_1")),
                row("After shifted onsets", lv("d_1")),
                row("Copies as first planned", lv("c_1")),
                row("After stimuli, trials matched to the next row", lv("sb_1")),
                row("Same timing without a stimulus", lv("b_1")),
                row("Stimuli − shifted onsets", df("s_1", "d_1")),
                row("Stimuli − copies as first planned", df("s_1", "c_1")),
                row("Stimuli − no stimulus", dn("sb_1", "b_1")),
            ]
        )
    )
    for g, _ in G:
        for k in ("s_01", "d_01", "c_01", "s_1"):
            V[f"clo|{g}|{k}"] = n(100 * get(g, "Pz", k).mean(), 0, True).lstrip("+")
            V[f"clo1|{g}|{k}"] = pct(get(g, "Pz", k))
    for g, _ in G:
        V[f"clo|{g}|ct"] = n(100 * g2(g, "Pz", "ct").mean(), 0, True).lstrip("+")
        V[f"clo|{g}|q"] = pct(g2(g, "Pz", "s0.25"))
    V["clo|dc"] = n(100 * (g2("YA", "Pz", "ct") - g2("YA", "Pz", "d")).mean(), 1, True).lstrip("+")
    V["clo|nb"] = str(int(np.median(get("TD", "Pz", "nb"))))
    V["clo|nbs"] = str(int(np.median(get("ASD SIBLING", "Pz", "nb"))))
    for ch in ("Pz", "Oz"):
        for k in ("p10", "p20", "q10", "q20"):
            V[f"clo|{ch}|{k}"] = n(100 * g2("YA", ch, k).mean(), 1, True)
    s, d, c, h = [get("YA", "Pz", k) for k in ("s_01", "d_01", "c_01", "s_1")]
    hp = C.holm([one(h - 0.5 * s, 0), one(s - c, 0.05), C.tost(s - d, 0.05)])
    assert max(hp) < 0.0001
    V["clo|sd"] = dci(s - d).split(" (")[0]
    V["clo|hd"] = dci(h - get("YA", "Pz", "d_1")).split(" (")[0]
    for f in ("01", "1"):
        q = np.array([x["Pz"]["s_" + f] - x["Pz"]["d_" + f] for x in PL if x.get("Pz")])
        V["clo|pl" + f] = n(100 * q.mean(), 1, True)
        V["clo|plp" + f] = PF(C.signflip(q)["p"])
    td = get("TD", "Pz", "sb_1") - get("TD", "Pz", "b_1")
    w = dci(td)
    V["clo|tdx"] = w.replace(" (", ", p = ").rstrip(")").replace(" [", " points [", 1)
    for nm, ch in (("pl", "Pz"), ("plo", "Oz")):
        for f in ("01", "1"):
            q = np.array([x[ch]["s_" + f] - x[ch]["d_" + f] for x in PL if x.get(ch)])
            V[f"clo|{nm}{f}c"] = (
                dci(q).replace(" (", ", p = ").rstrip(")").replace(" [", " points [", 1)
            )
    m = lambda k: [
        100 * np.mean([x[c][k] for x in RS if x["d"] == d_ and x["t"] == t and x.get(c)])
        for d_ in ("R1", "R2")
        for t in ("closed", "open")
        for c in ("Pz", "Oz")
    ]
    V["clo|r01"] = f"{min(m('s_01')):.0f}–{max(m('s_01')):.0f}"
    V["clo|r1lo"], V["clo|r1hi"] = (n(min(m("s_1")), 1, True), n(max(m("s_1")), 1, True))
    return V
