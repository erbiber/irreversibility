import json, numpy as np
from scipy import stats as st
import fin_core as C

Q = lambda n: json.load(open(f"results/CLO_{n}.json"))
T, PL, RS = (Q("task"), Q("plant"), Q("rest"))


def ci(d):
    d = np.asarray(d, float)
    m = d.mean()
    h = st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return f"{m:+.3f} [{m - h:+.3f},{m + h:+.3f}] p {C.signflip(d)['p']:.2g}"


def one(d, m):
    d = np.asarray(d, float)
    return st.t.cdf((d.mean() - m) / (d.std(ddof=1) / len(d) ** 0.5), len(d) - 1)


for g in ("YA", "TD", "ASD SIBLING"):
    for c in ("Pz", "Oz"):
        r = [x[c] for x in T if x["g"] == g and x.get(c)]
        K = lambda k: np.array([x[k] for x in r if k in x])
        print("\n##", g, c, "n", len(r), "trials med", np.median(K("n")), "m", np.median(K("m")))
        print(
            {
                k: K(k).mean().round(3)
                for k in ("s_01", "c_01", "cw_01", "d_01", "s_1", "c_1", "d_1")
            },
            "median s_01",
            np.median(K("s_01")).round(3),
        )
        p = [
            one(K("s_1") - 0.5 * K("s_01"), 0),
            one(K("s_01") - K("c_01"), 0.05),
            C.tost(K("s_01") - K("d_01"), 0.05),
        ]
        print(
            "A1",
            ci(K("s_1") - 0.5 * K("s_01")),
            "A2",
            ci(K("s_01") - K("c_01")),
            "A3",
            ci(K("s_01") - K("d_01")),
            "raw p",
            [f"{x:.2g}" for x in p],
            "Holm",
            [f"{x:.2g}" for x in C.holm(p)],
        )
        print(
            "whole copy",
            ci(K("s_01") - K("cw_01")),
            "| 1Hz s-c",
            ci(K("s_1") - K("c_1")),
            "s-d",
            ci(K("s_1") - K("d_1")),
            "d-c",
            ci(K("d_1") - K("c_1")),
        )
        if "b_01" in r[0] or any(("b_01" in x for x in r)):
            print(
                "bg n",
                len(K("b_01")),
                K("sb_01").mean().round(3),
                K("b_01").mean().round(3),
                ci(K("sb_01") - K("b_01")),
                "TOST",
                C.tost(K("sb_01") - K("b_01"), 0.05),
                "1Hz",
                K("sb_1").mean().round(3),
                K("b_1").mean().round(3),
                ci(K("sb_1") - K("b_1")),
            )
for c in ("Pz", "Oz"):
    r = [x[c] for x in PL if x.get(c)]
    print(
        "PLANT",
        c,
        len(r),
        ci([x["s_01"] - x["d_01"] for x in r]),
        "1Hz",
        ci([x["s_1"] - x["d_1"] for x in r]),
    )
for d in ("R1", "R2"):
    for t in ("closed", "open"):
        for c in ("Pz", "Oz"):
            r = [x[c] for x in RS if x["d"] == d and x["t"] == t and x.get(c)]
            print(
                d,
                t,
                c,
                len(r),
                {
                    k: np.mean([x[k] for x in r]).round(3)
                    for k in ("s_01", "c_01", "cw_01", "s_1", "c_1")
                },
                ci([x["s_01"] - x["c_01"] for x in r]),
            )
