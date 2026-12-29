import sys
import json, glob, numpy as np, fin_core as C
from scipy import stats as st

J = lambda f: json.load(open(f))
RB = "results/"
P = {}
A = [x for x in J(RB + "V6A.json") if x.get("d") == "R2"] + J("results/R3/V6A.json")
f = lambda v, k=100: (
    lambda q: [
        k * q["mean"],
        k * (q["mean"] - 1.96 * q["se"]),
        k * (q["mean"] + 1.96 * q["se"]),
        q["p"],
        q["n"],
    ]
)(C.signflip(v))
for t in ("eyesclosed", "eyesopen"):
    w = [x["Oz"] for x in A if x["t"] == t and "Oz" in x]
    for k in ("oa", "i_2f", "i_up", "i_dn", "d_2f", "d_other"):
        P[f"{t}|{k}"] = f([x[k] for x in w])
low = [J(p)["ch"].get("Oz", {}) for p in glob.glob("results/R2/*.json")]
lo = {t: [] for t in ("EyesClosed", "EyesOpen")}
for d in ("results/R2/", "results/R3/R2/"):
    for p in sorted(glob.glob(d + "*.json")):
        r = J(p)
        q = r["ch"].get("Oz", {})
        if "low" in q:
            lo[r["state"]].append(q["low"])
for t in lo:
    P[t.lower() + "|low"] = f(lo[t])
a, b = [
    {x["s"]: x["Oz"]["oa"] for x in A if x["t"] == t and "Oz" in x}
    for t in ("eyesclosed", "eyesopen")
]
P["diff"] = f([a[s] - b[s] for s in sorted(set(a) & set(b))])
L = [x for x in J(RB + "V5A.json") if x["d"] == "R2"] + J("results/R3/V5A.json")
for t in ("eyesclosed", "eyesopen"):
    P[t + "|localA"] = f(
        [
            x["ref"]["localA"]["OA"]
            for x in L
            if x["t"] == t and "main" in x and ("localA" in x["ref"])
        ]
    )
json.dump(P, open("results/R3/POOL.json", "w"), default=float, indent=0)
[print(k, np.round(v, 5)) for k, v in P.items()]
c = [x["Oz"] for x in J("results/R3/V6C.json") if x["t"] == "eyesclosed" and "Oz" in x]
for k in ("d_up", "d_dn"):
    v = 1000.0 * np.array([x["d_2f"] - x[k] for x in c])
    print("median EP diff", k, np.median(v), st.wilcoxon(v).pvalue, (v < 0).mean())
D = [x["c"][32] for x in J("results/R3/DELAY2.json") if x["g"] == "EyesClosed"]
print(
    "4 periods",
    f(D),
    np.mean(D)
    / np.mean(
        [x["Oz"]["oa"] for x in J("results/R3/V6A.json") if x["t"] == "eyesclosed" and "Oz" in x]
    ),
)
for d in ("results/R2/", "results/R3/R2/"):
    m = o = b_ = z = 0
    for p in glob.glob(d + "*Closed.json"):
        r = J(p)
        if "OA" in r["ch"].get("Oz", {}):
            continue
        M = "TP9" in r["bad"] or "TP10" in r["bad"]
        O = "Oz" in r["bad"]
        b_ += M and O
        m += M and (not O)
        o += O and (not M)
        z += not M and (not O)
    print(d, "mastoid only", m, "Oz only", o, "both", b_, "neither", z)
print("sign share d2f", 0.311 / 1.372)
