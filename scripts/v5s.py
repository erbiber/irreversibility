import json, numpy as np, fin_core as C
from scipy.stats import binomtest

O = json.load(open("results/V5A.json"))
S = lambda v: C.signflip(np.array(v, float))
F = lambda v, d=5: (
    lambda q: f"%+.{d}f [%+.{d}f %+.{d}f] p%.2g n%d"
    % (q["mean"], q["mean"] - 1.96 * q["se"], q["mean"] + 1.96 * q["se"], q["p"], len(v))
)(S(v))
for d in ("R1", "R2"):
    for t in ("eyesclosed", "eyesopen"):
        w = [x for x in O if x["d"] == d and x["t"] == t and ("main" in x)]
        print("\n==", d, t, len(w))
        print(" LP", {k: F([x["lp"][k] for x in w], 4) for k in w[0]["lp"]})
        print(
            " fast 25-45 displaced",
            F([x["fast"]["orig"] for x in w], 4),
            F([x["fast"]["disp"] for x in w], 4),
        )
        for r in ("mastoids", "average", "Cz", "T7T8", "localA", "POz", "localB"):
            v = [x["ref"][r] for x in w if r in x["ref"]]
            print(
                f"  {r:9s} OA",
                F([x["OA"] for x in v], 4),
                "H",
                F([x["H"] for x in v], 4),
                "Re",
                F([x["re"] for x in v], 3),
                "Im",
                F([x["im"] for x in v], 3),
                "K",
                F([x["K"] for x in v], 3),
                "r %.2f amp %.2f"
                % (np.median([x["r"] for x in v]), np.median([x["amp"] for x in v])),
            )
        v = [x["p4o2"] for x in w if "p4o2" in x]
        print(
            " P4-O2 OA",
            F([x["OA"] for x in v], 4),
            "skew",
            F([x["skew"] for x in v], 3),
            "H",
            F([x["H"] for x in v], 4),
        )
        v = [x["o2"] for x in w if "o2" in x]
        print(" O2-mast OA", F([x["OA"] for x in v], 4), "skew", F([x["skew"] for x in v], 3))
        print(" band", {k: F([x["band"][k] for x in w], 4) for k in ("H2f", "Hc", "Hc_eq")})
        print(
            " amp corr h/c/diff",
            F([x["ac"]["h"] for x in w], 3),
            F([x["ac"]["c"] for x in w], 3),
            F([x["ac"]["h"] - x["ac"]["c"] for x in w], 3),
        )
        print(
            " topo h/c/diff",
            F([x["topo"]["h"] for x in w], 3),
            F([x["topo"]["c"] for x in w], 3),
            F([x["topo"]["h"] - x["topo"]["c"] for x in w], 3),
        )
