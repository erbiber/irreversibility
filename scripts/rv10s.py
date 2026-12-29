import json, numpy as np, fin_core as C

V = json.load(open("results/V6A.json"))
R = json.load(open("results/RV10.json"))
f = lambda v: (
    lambda q: "%+.2f [%+.2f,%+.2f] p%.2g n%d"
    % (
        100 * q["mean"],
        100 * (q["mean"] - 1.96 * q["se"]),
        100 * (q["mean"] + 1.96 * q["se"]),
        q["p"],
        q["n"],
    )
)(C.signflip(np.array(v, float)))
gv = lambda k: [
    x
    for x in V
    if (
        x.get("g") == k
        if isinstance(k, str)
        else x.get("d") == k[0] and x.get("t") == "eyes" + k[1]
    )
]
gr = lambda k: [
    x
    for x in R
    if (x.get("g") == k if isinstance(k, str) else x.get("d") == k[0] and x.get("t") == k[1])
]
K = ["YA", "TD", "ASD SIBLING", ("R1", "closed"), ("R2", "closed"), ("R1", "open"), ("R2", "open")]
chk = [x["chk"] for x in R if "chk" in x]
print("length/fs mismatch", [c for c in chk if c != [0, 0]][:5], len(chk))
for k in K:
    print("=====", k)
    for c in ("Oz", "Pz"):
        w = [x[c] for x in gv(k) if c in x]
        oa = np.array([x["oa"] for x in w])
        neg = oa < 0
        I = {n: np.array([x["i_" + n] for x in w]) for n in ("2f", "up", "dn")}
        print(
            c,
            "n",
            len(w),
            "neg",
            neg.sum(),
            "flip",
            {
                n: "%d/%d=%.0f%%" % ((I[n][neg] > 0).sum(), neg.sum(), 100 * np.mean(I[n][neg] > 0))
                for n in I
            },
            "| 2f-up",
            f(I["2f"] - I["up"]),
            "| 2f-dn",
            f(I["2f"] - I["dn"]),
        )
        print(
            "   OA",
            f(oa),
            "inv",
            {n: f(I[n]) for n in I},
            "| H",
            f((oa - I["2f"]) / 2),
            "E",
            f((oa + I["2f"]) / 2),
            "| del2f",
            f([x["d_2f"] for x in w]),
        )
    g = [x["Oz"] for x in gr(k) if "Oz" in x]
    print(
        "alpha inv 2",
        f([x["al2"] for x in g]),
        " 3",
        f([x["al3"] for x in g]),
        "| eq-power H up",
        f([x["H_up"] for x in g]),
        "dn",
        f([x["H_dn"] for x in g]),
    )
    S = np.array([[np.nan if v is None else v for v in x["sw"]] for x in g], float)
    print(
        "sweep -7..10", (100 * np.nanmean(S, 0)).round(2).tolist(), "n", np.isfinite(S).sum(0).min()
    )
    for n in ("o12", "po"):
        q = [x["loc_" + n] for x in gr(k) if "loc_" + n in x]
        if q:
            print("local", n, f([a[0] for a in q]), "| 2f inverted", f([a[1] for a in q]))
    for n in ("oz45", "p45"):
        q = [x[n] for x in gr(k) if n in x]
        if q:
            print(n, f(q))
