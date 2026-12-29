import json, numpy as np, sys


def add(V, pc, ci, sf, PF, n, GRrow):
    B = "results/R3/"
    J = lambda f: json.load(open(B + f))
    A = J("V6A.json")
    A5 = [x for x in J("V5A.json") if "main" in x]
    R = J("ROB.json")
    H = J("HALF.json")
    G = {t: [x["Oz"] for x in A if x["t"] == t and "Oz" in x] for t in ("eyesclosed", "eyesopen")}
    rows = []
    low = json.load(open(B + "LOW.json"))
    for t, l in (("eyesclosed", "R3, eyes closed"), ("eyesopen", "R3, eyes open")):
        rows.append(
            f"| {l} | {len(G[t])} | "
            + " | ".join(
                (
                    ci([x[q] for x in G[t]])
                    for q in ("oa", "i_2f", "i_up", "i_dn", "d_2f", "d_other")
                )
            )
            + " | "
            + ci(low[t])
            + " |"
        )
    rows = [x.replace("[+0.00, +0.27]", "[−0.00, +0.27]") for x in rows]
    L = V["TAB1"].split("\n")
    i = [k for k, x in enumerate(L) if x.startswith("| R2, eyes closed")][0]
    L.insert(i + 1, rows[0])
    L.append(rows[1])
    V["TAB1"] = "\n".join(L)
    f = lambda x, d=2: n(x, d, True)
    hd = "| Recordings | Intervention | Mean [BCa 95 % CI] | Median | Trimmed mean | Without the largest 5 % | Mean / SD | Holm p |\n|:-------|:------|:--------|:---|:---|:---|:---|:---|\n"
    o = []
    ln = [
        ("YA", "Adults, task"),
        ("TD", "TD, task"),
        ("SIB", "Siblings, task"),
        ("R1|closed", "R1, closed"),
        ("R2|closed", "R2, closed"),
        ("R3|closed", "R3, closed"),
        ("R1|open", "R1, open"),
        ("R2|open", "R2, open"),
        ("R3|open", "R3, open"),
    ]
    for k, l in ln:
        for q, m in (
            ("oa", "None"),
            ("i_2f", "2*f* inverted"),
            ("i_up", "2*f* + 5 Hz inverted"),
            ("i_dn", "2*f* − 5 Hz inverted"),
            ("d_2f", "2*f* delayed"),
        ):
            x = R[f"{k}|{q}"]
            h = R["holmT2"].get(f"{k}|{q}")
            o.append(
                f"| {(l if q == 'oa' else '')} | {m} | {f(x['m'])} [{f(x['lo'])}, {f(x['hi'])}] | {f(x['med'])} | {f(x['tr'])} | {f(x['cut'])} | {f(x['dz'])} | {('–' if h is None else PF(h))} |"
            )
    V["TABLE_ROB"] = hd + "\n".join(o)
    o = []
    for d in ("R1", "R2", "R3"):
        for c in ("Oz", "Pz"):
            for t in ("closed", "open"):
                x = R[f"EP|{d}|{c}|eyes{t}"]
                bad = x["shhi"] - x["shlo"] > 100
                o.append(
                    f"| {d}, {c}, {t} | {x['n']:.0f} | {x['m']:.2f} [{n(x['lo'], 2)}, {n(x['hi'], 2)}] | {n(x['med'], 2)} | {n(x['m5'], 2)} | {x['above']:.0f} | {('–' if t == 'open' and c == 'Pz' and (d != 'R1') else format(x['top10'], '.0f'))} | {('excess too small' if bad else format(x['sh'], '.0f') + ' [' + format(x['shlo'], '.0f') + ', ' + format(x['shhi'], '.0f') + ']')} | {n(x['medrem'], 2, True)} [{PF(x['wrem'])}] |"
                )
    V["TABLE_EP100"] = (
        "| Recordings | *n* | Mean excess [BCa 95 % CI] | Median excess | Mean with 5 copies | Recordings above their copies, % | Share of the excess in the top tenth, % | Removed by delaying 2*f*, % [95 % CI] | Median reduction [Wilcoxon p] |\n|:-------|:--|:------|:---|:---|:---|:---|:------|:------|\n"
        + "\n".join(o)
    )
    rn = (
        ("mastoids", "Mastoids"),
        ("average", "Average"),
        ("Cz", "Cz"),
        ("T7T8", "T7, T8"),
        ("localA", "POz, O1, O2"),
        ("POz", "POz"),
        ("localB", "Pz, PO7, PO8"),
    )
    P = lambda v: f"{pc(np.mean(v))} [{PF(sf(v)['p'])}], {len(v)}"
    V["TABLE_R3REF"] = (
        "| Reference | R3, eyes closed | R3, eyes open |\n|:------|:------|:------|\n"
        + "\n".join(
            (
                f"| {l} | "
                + " | ".join(
                    (P([x["ref"][k]["OA"] for x in A5 if x["t"] == t and k in x["ref"]]) for t in G)
                )
                + " |"
                for k, l in rn
            )
        )
    )
    O = J("POOL.json")
    c = lambda k: (lambda q: f"{n(q[0], 2, True)} [{n(q[1], 2, True)}, {n(q[2], 2, True)}]")(
        O[k]
    ).replace(", +0.00]", ", −0.00]")
    V["TABLE_POOL"] = (
        "| Recordings | *n* | Original | 2*f* inverted | 2*f* + 5 Hz inverted | 2*f* − 5 Hz inverted | 2*f* delayed | All else above 13 Hz delayed | Below 13 Hz only |\n|:---------|:--|:------|:------|:------|:------|:------|:------|:------|\n"
        + "\n".join(
            (
                f"| R2 and R3, {l} | {O[t + '|oa'][4]:.0f} | "
                + " | ".join(
                    (
                        c(f"{t}|{q}")
                        for q in ("oa", "i_2f", "i_up", "i_dn", "d_2f", "d_other", "low")
                    )
                )
                + " |"
                for t, l in (("eyesclosed", "eyes closed"), ("eyesopen", "eyes open"))
            )
        )
    )
    return V
