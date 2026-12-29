import json, glob, numpy as np, fin_core as C
from scipy.stats import binomtest, spearmanr

R = {}
for f in glob.glob("results/R2/*.json"):
    r = json.load(open(f))
    R[r["s"], r["state"]] = r
import inspect

SF = lambda v: C.signflip(np.asarray(v, float))
OUT = {}


def P(k, v):
    q = SF(v)
    q = {a: float(b) for a, b in q.items() if np.isscalar(b)}
    q["n"] = len(v)
    q["lo"], q["hi"] = (q["mean"] - 1.96 * q["se"], q["mean"] + 1.96 * q["se"])
    OUT[k] = q
    return "%s %+.5f [%+.5f %+.5f] p %.2g n%d" % (k, q["mean"], q["lo"], q["hi"], q["p"], len(v))


S = sorted({k[0] for k in R})
A = [r["amp"] for r in R.values()]
print(
    "amp",
    np.percentile(A, [0, 5, 50, 95, 100]).round(2),
    "mis-scaled",
    sum((not 0.5 <= a <= 50 for a in A)),
)
print("ICA comps", np.percentile([r["nx"] for r in R.values()], [0, 50, 100]))
ok = lambda s, t, c: 0.5 <= R[s, t]["amp"] <= 50 and "OA" in R[s, t]["ch"].get(c, {})
OUT["N"] = {}
for c in ("Oz", "Pz"):
    X = {t: [s for s in S if ok(s, t, c)] for t in ("EyesClosed", "EyesOpen")}
    B = [s for s in X["EyesClosed"] if s in X["EyesOpen"]]
    print(
        "\n==",
        c,
        {t: len(v) for t, v in X.items()},
        "pairs",
        len(B),
        "good s",
        [np.median([R[s, t]["ch"][c]["good"] for s in v]) for t, v in X.items()],
    )
    OUT["N"][c] = [len(X["EyesClosed"]), len(X["EyesOpen"]), len(B)]
    g = lambda t, k, ss=None: np.array([R[s, t]["ch"][c][k] for s in ss or X[t]])
    H = lambda t, ss=None: (g(t, "OA", ss) - g(t, "inv", ss)) / 2
    E = lambda t, ss=None: (g(t, "OA", ss) + g(t, "inv", ss)) / 2
    p = [
        P(c + "|A_H_EC", H("EyesClosed")),
        P(c + "|B_ECmEO", g("EyesClosed", "OA", B) - g("EyesOpen", "OA", B)),
        P(c + "|C_OA_EO", g("EyesOpen", "OA")),
    ]
    q = [OUT[c + "|" + k]["p"] for k in ("A_H_EC", "B_ECmEO", "C_OA_EO")]
    o = np.argsort(q)
    h = np.empty(3)
    m = 0
    for i, j in enumerate(o):
        m = max(m, min(1, (3 - i) * q[j]))
        h[j] = m
    OUT[c + "|holm"] = h.tolist()
    print("\n".join(p), "\nHolm", h)
    for t in ("EyesClosed", "EyesOpen"):
        print(" --", t)
        for k, v in (
            ("OA", g(t, "OA")),
            ("H", H(t)),
            ("E", E(t)),
            ("same", g(t, "O2_same")),
            ("shift", g(t, "O2_swap")),
            ("delay harm band", g(t, "harm")),
            ("delay rest", g(t, "rest")),
            ("low only", g(t, "low")),
            ("Im", g(t, "b_im")),
            ("K", g(t, "b_K")),
            ("rise", g(t, "rise")),
        ):
            print("  ", P(f"{c}|{t}|{k}", v))
        x = g(t, "OA")
        k = int((x < 0).sum())
        kk = int((g(t, "b_K") > 0).sum())
        n = len(x)
        OUT[f"{c}|{t}|sign"] = [k, n, binomtest(k, n).pvalue, *binomtest(k, n).proportion_ci()]
        OUT[f"{c}|{t}|Ksign"] = [kk, n, binomtest(kk, n).pvalue, *binomtest(kk, n).proportion_ci()]
        print("   neg", OUT[f"{c}|{t}|sign"], "K>0", OUT[f"{c}|{t}|Ksign"])
        T = np.array(g(t, "ter"))
        print("   terciles", T.mean(0).round(5), P(f"{c}|{t}|ter", T[:, 2] - T[:, 0]))
        r = lambda a, b: spearmanr(a, b)[0]
        h1 = [R[s, t]["ch"][c]["h1"] for s in X[t]]
        h2 = [R[s, t]["ch"][c]["h2"] for s in X[t]]
        OUT[f"{c}|{t}|half"] = float(
            (
                r([a["O2"] for a in h1], [a["rise"] for a in h2])
                + r([a["O2"] for a in h2], [a["rise"] for a in h1])
            )
            / 2
        )
        print("   cross-half", OUT[f"{c}|{t}|half"])
    a, b = (g("EyesClosed", "OA", B), g("EyesOpen", "OA", B))
    print(" reversal in person", ((a < 0) & (b > 0)).sum(), len(B), "rho", spearmanr(a, b))
    OUT[c + "|flipn"] = [int(((a < 0) & (b > 0)).sum()), len(B), float(spearmanr(a, b)[0])]
    print(
        P(c + "|dH", H("EyesClosed", B) - H("EyesOpen", B)),
        P(c + "|dE", E("EyesClosed", B) - E("EyesOpen", B)),
        P(c + "|dshift", g("EyesClosed", "O2_swap", B) - g("EyesOpen", "O2_swap", B)),
    )
print()
for rn in ("mastoids", "average", "Cz", "T7T8", "local"):
    for t in ("EyesClosed", "EyesOpen"):
        w = [R[s, t]["ref"][rn] for s in S if 0.5 <= R[s, t]["amp"] <= 50 and rn in R[s, t]["ref"]]
        print(
            P(f"ref|{rn}|{t}", [x["OA"] for x in w]),
            P(f"ref|{rn}|{t}|H", [(x["OA"] - x["inv"]) / 2 for x in w]),
            P(f"ref|{rn}|{t}|sh", [x["swap"] for x in w]),
            P(f"ref|{rn}|{t}|K", [x["K"] for x in w]),
        )
json.dump(OUT, open("results/REST2_summary.json", "w"), indent=0)
