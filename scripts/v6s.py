import json, numpy as np, fin_core as C

O = json.load(open("results/V6A.json"))
S = lambda v: (
    lambda q: "%+.2f [%+.2f %+.2f] p%.2g"
    % (
        100 * q["mean"],
        100 * (q["mean"] - 1.96 * q["se"]),
        100 * (q["mean"] + 1.96 * q["se"]),
        q["p"],
    )
)(C.signflip(np.array(v, float)))
E = lambda v: (
    lambda q: "%+.3f [%+.3f %+.3f] p%.2g n%d"
    % (
        1000.0 * q["mean"],
        1000.0 * (q["mean"] - 1.96 * q["se"]),
        1000.0 * (q["mean"] + 1.96 * q["se"]),
        q["p"],
        len(v),
    )
)(C.signflip(np.array(v, float)))
for n, sel in [
    ("YA", lambda x: x.get("g") == "YA"),
    ("TD", lambda x: x.get("g") == "TD"),
    ("SIB", lambda x: x.get("g") == "ASD SIBLING"),
] + [
    (d + t, lambda x, d=d, t=t: x.get("d") == d and x.get("t") == t)
    for d in ("R1", "R2")
    for t in ("eyesclosed", "eyesopen")
]:
    w = [x["Oz"] for x in O if sel(x) and "Oz" in x]
    print(n, len(w))
    [
        print("   ", k, S([x[k] for x in w]))
        for k in ("oa", "i_2f", "i_up", "i_dn", "d_2f", "d_up", "d_dn", "d_other")
    ]
    if "pw" in w[0]:
        H = [(x["oa"] - x["i_2f"]) / 2 for x in w]
        print(
            "   H2f",
            S(H),
            "eqpow up",
            S([x["pw"]["up"] for x in w]),
            "dn",
            S([x["pw"]["dn"] for x in w]),
        )
        print(
            "   ac",
            {k: round(np.mean([x["ac"][k] for x in w]), 2) for k in ("2f", "up", "dn")},
            [
                C.signflip(np.array([x["ac"]["2f"] - x["ac"][k] for x in w]))["p"]
                for k in ("up", "dn")
            ],
            "topo",
            {k: round(np.mean([x["topo"][k] for x in w]), 2) for k in ("2f", "up", "dn")},
            [
                C.signflip(np.array([x["topo"]["2f"] - x["topo"][k] for x in w]))["p"]
                for k in ("up", "dn")
            ],
        )
R = {(x["d"], x["s"], x["t"]): x for x in O if x["k"] == "rest"}
for d in ("R1", "R2"):
    ss = sorted({k[1] for k in R if k[0] == d})
    for c in ("Oz", "Pz"):
        P = [
            (R[d, s, "eyesclosed"][c], R[d, s, "eyesopen"][c])
            for s in ss
            if all(((d, s, t) in R and c in R[d, s, t] for t in ("eyesclosed", "eyesopen")))
        ]
        f = lambda q: [q(a) - q(b) for a, b in P]
        print(
            d,
            c,
            "closed level",
            E([a["ep"][0] for a, _ in P]),
            "copy",
            E([a["ep_f"][0] for a, _ in P]),
            "open",
            E([b["ep"][0] for _, b in P]),
            "copy",
            E([b["ep_f"][0] for _, b in P]),
        )
        print(
            "   C-O corrected",
            E(f(lambda q: q["ep"][0])),
            "copies",
            E(f(lambda q: q["ep_f"][0])),
            "net",
            E(f(lambda q: q["ep"][0] - q["ep_f"][0])),
        )
        print(
            "   as used",
            E(f(lambda q: q["ep"][1])),
            "copies",
            E(f(lambda q: q["ep_f"][1])),
            "net",
            E(f(lambda q: q["ep"][1] - q["ep_f"][1])),
        )
        print(
            "   2f displaced: C-O",
            E(f(lambda q: q["ep_d"])),
            "change in closed",
            E([a["ep_d"] - a["ep_s"] for a, _ in P]),
            "open",
            E([b["ep_d"] - b["ep_s"] for _, b in P]),
            "| neighbour displaced closed",
            E([a["ep_u"] - a["ep_s"] for a, _ in P]),
            "2f vs neighbour",
            E([a["ep_d"] - a["ep_u"] for a, _ in P]),
        )
        print("   dropped mass", np.mean([a["ep"][2] for a, _ in P]))
