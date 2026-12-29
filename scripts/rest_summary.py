import json, glob, numpy as np, sys
import fin_core as C
from scipy.stats import spearmanr, binomtest, rankdata

R = {}
for f in glob.glob("results/R1/*.json"):
    r = json.load(open(f))
    R[r["s"], r["state"]] = r
S = {}
P = lambda q: "%+.5f se %.5f p %.2g n %d" % (q["mean"], q["se"], q["p"], q["n"])
print(
    "files",
    len(R),
    "bad Oz/TP",
    sum(("Oz" in r["bad"] for r in R.values())),
    sum(("TP9" in r["bad"] or "TP10" in r["bad"] for r in R.values())),
    "ICA removed",
    np.bincount([r["nx"] for r in R.values()]),
)


def get(st, c):
    return {
        s: r["ch"][c]
        for (s, t), r in sorted(R.items())
        if t == st and c in r["ch"] and ("O2_swap" in r["ch"][c])
    }


def pcorr(A, B, A2, B2, n=20000):
    z = lambda x: (lambda r: (r - r.mean()) / r.std())(rankdata(x))
    a, b, a2, b2 = map(z, (A, B, A2, B2))
    o = (np.mean(a * b) + np.mean(a2 * b2)) / 2
    rng = np.random.default_rng(20261228)
    c = 0
    for _ in range(n):
        k = rng.permutation(len(a))
        c += abs((np.mean(a * b[k]) + np.mean(a2 * b2[k])) / 2) >= abs(o) - 1e-12
    return (float(o), (1 + c) / (n + 1))


for c in ("Oz", "Pz"):
    ps = {}
    for st in ("eyesclosed", "eyesopen"):
        w = list(get(st, c).values())
        G = lambda k: np.array([x[k] for x in w])
        h = lambda a, k: np.array([x[a][k] for x in w])
        K = f"{c}|{st}|"
        S[K + "P1"] = C.signflip(G("O2"))
        S[K + "P2"] = C.signflip(G("O2_same") - G("O2_swap"))
        S[K + "swap"] = C.signflip(G("O2_swap"))
        S[K + "same"] = C.signflip(G("O2_same"))
        S[K + "P3"] = C.signflip(G("b_im"))
        S[K + "P5"] = C.signflip(G("b_K"))
        r, p = pcorr(h("h1", "O2"), h("h2", "rise"), h("h2", "O2"), h("h1", "rise"))
        S[K + "P4"] = dict(mean=r, p=p, n=len(w))
        k = int(np.sum(G("O2") < 0))
        b = binomtest(k, len(w), 0.5)
        ci = b.proportion_ci()
        S[K + "P6"] = dict(k=k, n=len(w), acc=k / len(w), lo=ci.low, hi=ci.high, p=b.pvalue)
        S[K + "rise"] = C.signflip(G("rise"))
        S[K + "re"] = C.signflip(G("b_re"))
        t = np.array([x["ter"] for x in w])
        S[K + "ter"] = dict(m=t.mean(0).tolist(), d=C.signflip(t[:, 2] - t[:, 0]))
        S[K + "good"] = float(np.median(G("good")))
        S[K + "full_r"] = float(spearmanr(G("O2"), G("rise"))[0])
        S[K + "EPx"] = C.signflip(G("EP") - G("EP_floor"))
        S[K + "f"] = float(np.median(G("b_f")))
        ps[st] = [S[K + q]["p"] for q in ("P1", "P2", "P3", "P4", "P5", "P6")]
        print("\n", c, st, len(w), "good", S[K + "good"], "alpha f", S[K + "f"])
        [
            print("  ", q, P(S[K + q]))
            for q in ("P1", "rise", "same", "swap", "P2", "P3", "re", "P5", "EPx")
        ]
        print(
            "   P4 cross-half r %.2f p %.2g | full %.2f" % (r, p, S[K + "full_r"]),
            "| P6 %d/%d %.2f [%.2f,%.2f] p %.2g"
            % (k, len(w), k / len(w), ci.low, ci.high, b.pvalue),
            "| share left %.2f" % (S[K + "swap"]["mean"] / S[K + "same"]["mean"]),
            "| terciles",
            np.round(t.mean(0), 4),
            "p %.2g" % S[K + "ter"]["d"]["p"],
        )
    for i, q in enumerate(("P1", "P2", "P3", "P4", "P5", "P6")):
        S[f"{c}|holm|{q}"] = C.holm([ps["eyesclosed"][i], ps["eyesopen"][i]])
    print(
        "Holm EC, EO",
        {q: np.round(S[f"{c}|holm|{q}"], 5).tolist() for q in ("P1", "P2", "P3", "P4", "P5", "P6")},
    )
    a, b = (get("eyesclosed", c), get("eyesopen", c))
    s = sorted(set(a) & set(b))
    d = lambda k: np.array([a[x][k] - b[x][k] for x in s])
    for n, v in (
        ("P7a", d("O2")),
        ("P7_same", d("O2_same")),
        ("P7_swap", d("O2_swap")),
        ("P7b", d("O2_same") - d("O2_swap")),
        ("dEP", d("EP_same")),
        ("dEP_swap", d("EP_swap")),
        ("dEP_change", d("EP_same") - d("EP_swap")),
        ("dEPfloor", d("EP_floor")),
        ("drise", d("rise")),
        ("dpeak", d("b_peak")),
    ):
        S[f"{c}|{n}"] = C.signflip(v)
        print("  EC-EO", n, P(S[f"{c}|{n}"]))
io = {
    k: np.array(
        [
            [R[s, "eyesclosed"][k], R[s, "eyesopen"][k]]
            for s in sorted({x for x, _ in R})
            if all((k in R[s, t] for t in ("eyesclosed", "eyesopen")))
        ]
    )
    for k in ("IO_same", "IO_swap")
}
for k, v in io.items():
    S[k] = dict(
        ec=float(v[:, 0].mean()),
        eo=float(v[:, 1].mean()),
        d=C.signflip(np.log(v[:, 0]) - np.log(v[:, 1])),
    )
    print(k, v.mean(0), "log EC-EO", P(S[k]["d"]))
print("\ntopography")
for st in ("eyesclosed", "eyesopen"):
    for c in ("Fz", "Cz", "CPz", "Pz", "POz", "Oz", "O1", "O2"):
        v = [
            r["ch"][c]["O2"]
            for (s, t), r in R.items()
            if t == st and c in r["ch"] and ("O2" in r["ch"][c])
        ]
        S[f"topo|{st}|{c}"] = C.signflip(v)
        print("  ", st, c, P(S[f"topo|{st}|{c}"]))
json.dump(S, open("results/REST_summary.json", "w"), indent=1, default=float)
