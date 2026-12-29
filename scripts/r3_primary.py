import sys
import json, glob, os, numpy as np, fin_core as C, carr


def load(R):
    return [json.load(open(R + f)) for f in ("V5A.json", "V6A.json", "V6C.json", "DELAY2.json")]


def run(R, rd, lab):
    A5, A6, C6, D2 = load(R)
    A5 = [x for x in A5 if x["d"] == "R2"]
    A6 = [x for x in A6 if x.get("d") == "R2"]
    C6 = [x for x in C6 if x["d"] == "R2"]
    ec = [x["Oz"] for x in A6 if x["t"] == "eyesclosed" and "Oz" in x]
    eo = {x["s"]: x["Oz"] for x in A6 if x["t"] == "eyesopen" and "Oz" in x}
    e_c = {x["s"]: x["Oz"] for x in A6 if x["t"] == "eyesclosed" and "Oz" in x}
    g = lambda k, W=ec: np.array([x[k] for x in W])
    S = C.signflip
    P = []

    def out(n, v, sgn):
        q = S(v)
        P.append(q["p"] if np.sign(q["mean"]) == sgn else 1.0)
        print(f"{n:32s} {100 * q['mean']:+.2f} p {q['p']:.5f} n {q['n']}")

    def worst(n, vs, sgn):
        q = [S(v) for v in vs]
        ok = all((np.sign(x["mean"]) == sgn for x in q))
        P.append(max((x["p"] for x in q)) if ok else 1.0)
        print(f"{n:32s}", [f"{100 * x['mean']:+.3f} p {x['p']:.5f}" for x in q])

    print("=====", lab)
    out("1 OA", g("oa"), -1)
    out("2 2f inverted", g("i_2f"), 1)
    worst("3 2f inv - up,dn", [g("i_2f") - g("i_up"), g("i_2f") - g("i_dn")], 1)
    worst("4 2f delayed - up,dn", [g("d_2f") - g("d_up"), g("d_2f") - g("d_dn")], 1)
    c = [x["Oz"] for x in C6 if x["t"] == "eyesclosed" and "Oz" in x]
    h = lambda k: np.array([x[k] for x in c])
    worst("5 EP: d_2f - d_up,d_dn", [h("d_2f") - h("d_up"), h("d_2f") - h("d_dn")], -1)
    B = {}
    for f in sorted(glob.glob(rd + "/*_EyesClosed_Oz.npz")):
        z = np.load(f)
        b = carr.bisp(z["y"].astype(float), z["g"], 125.0)
        B[os.path.basename(f).split("_")[0]] = b["re"] + 1j * b["im"]
    cv = {x["s"]: x["c"][:9] for x in D2 if x["g"] == "EyesClosed"}
    s = sorted(set(B) & set(cv))
    b = np.array([B[i] for i in s])
    A = np.array([cv[i] for i in s])
    m = np.arange(9) * 0.125
    Q = (b[:, None] * np.exp(2j * np.pi * m)).imag
    zs = lambda v: (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True)
    K = zs(A) @ zs(Q).T / 9
    r = np.median(np.diag(K))
    rg = np.random.default_rng(1)
    u = [np.median(K[np.arange(len(s)), rg.permutation(len(s))]) for _ in range(5000)]
    p = (1 + sum((x >= r for x in u))) / 5001
    P.append(p)
    print(
        f"6 delay curve r {r:.3f} others {np.mean(u):.3f} p {p:.4f} n {len(s)}; mean curve r {np.corrcoef(A.mean(0), Q.mean(0))[0, 1]:.3f}"
    )
    out(
        "7 OA local POz-O1-O2",
        [
            x["ref"]["localA"]["OA"]
            for x in A5
            if x["t"] == "eyesclosed" and "main" in x and ("localA" in x["ref"])
        ],
        1,
    )
    pr = sorted(set(e_c) & set(eo))
    out("8 closed - open", np.array([e_c[i]["oa"] - eo[i]["oa"] for i in pr]), -1)
    H = C.holm(P)
    print("Holm", [f"{x:.4f}" for x in H], "HELD", sum((x < 0.05 for x in H)), "of 8")
    print("-- secondary")
    for t, W in (("closed", ec), ("open", list(eo.values()))):
        for k in ("oa", "i_2f", "i_up", "i_dn", "d_2f", "d_up", "d_dn", "d_other"):
            q = S(g(k, W))
            print(
                t,
                k,
                f"{100 * q['mean']:+.2f} [{100 * (q['mean'] - 1.96 * q['se']):+.2f},{100 * (q['mean'] + 1.96 * q['se']):+.2f}] p {q['p']:.5f} n {q['n']}",
            )
    for c in ("Oz", "Pz"):
        x = {y["s"]: y[c] for y in C6 if y["t"] == "eyesclosed" and c in y}
        f = {y["s"]: y[c]["ep_f"][0] for y in A6 if y["t"] == "eyesclosed" and c in y}
        ss = sorted(set(x) & set(f))
        ex = np.array([x[i]["ep"] - f[i] for i in ss])
        print(
            c,
            "excess mean %.3f median %.3f e-3" % (1000.0 * ex.mean(), 1000.0 * np.median(ex)),
            "removed %",
            {
                k: round(100 * np.mean([x[i]["ep"] - x[i][k] for i in ss]) / ex.mean())
                for k in ("d_2f", "d_up", "d_dn", "d_other", "inv")
            },
            "n",
            len(ss),
        )
        a, b_ = [
            {y["s"]: y[c]["ep"][0] for y in A6 if y["t"] == t and c in y}
            for t in ("eyesclosed", "eyesopen")
        ]
        ss = sorted(set(a) & set(b_))
        q = S([a[i] - b_[i] for i in ss])
        print(c, "EP closed-open %.3f p %.4f n %d" % (1000.0 * q["mean"], q["p"], len(ss)))
    for t in ("eyesclosed", "eyesopen"):
        for r_ in ("mastoids", "average", "Cz", "T7T8", "localA", "POz", "localB"):
            q = S(
                [x["ref"][r_]["OA"] for x in A5 if x["t"] == t and "main" in x and (r_ in x["ref"])]
            )
            print(t, r_, f"{100 * q['mean']:+.2f} p {q['p']:.4f} n {q['n']}")
    q = S([x["p4o2"]["OA"] for x in A5 if x["t"] == "eyesclosed" and "p4o2" in x])
    print("P4-O2", f"{100 * q['mean']:+.2f} p {q['p']:.4f} n {q['n']}")


if __name__ == "__main__":
    run("results/R3/", "results/R3/R2", "R3")
    run("results/", "results/R2", "R2 (for comparison)")
