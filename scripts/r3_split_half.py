import sys
import json, glob, os, numpy as np, carr, delay
from multiprocessing import Pool


def ld(p):
    z = np.load(p)
    b = os.path.basename(p)[:-4].split("_")
    if "/sig/" in p:
        import fin_core as C

        y = z["Y"][1]
        return ("R1", b[1], y, C.good_mask(y, 125.0, 100, 150, edge=20.0))
    return ("R3" if p.startswith("results/R3") else "R2", b[1], z["y"].astype(float), z["g"])


def one(p):
    d, t, y, g = ld(p)
    if "losed" not in t:
        return None
    h = carr.halves(g)
    o = []
    for a, b in (h, h[::-1]):
        q = carr.bisp(y, a, 125.0)
        o.append(([q["re"], q["im"]], delay.curve(y, b, 125.0)["c"][:9]))
    return (d, o)


L = (
    sorted(glob.glob("derived/sig/*.npz"))
    + sorted(glob.glob("results/R2/*Closed_Oz.npz"))
    + sorted(glob.glob("results/R3/R2/*Closed_Oz.npz"))
)
if __name__ == "__main__":
    with Pool(2) as P:
        R = [x for x in P.map(one, L) if x]
    m = np.arange(9) * 0.125
    zs = lambda v: (v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-12)
    O = {}
    for d in ("R1", "R2", "R3"):
        W = [x[1] for x in R if x[0] == d]
        n = len(W)
        K = 0
        for i in (0, 1):
            b = np.array([w[i][0][0] + 1j * w[i][0][1] for w in W])
            A = np.array([w[i][1] for w in W])
            K = K + zs(A) @ zs((b[:, None] * np.exp(2j * np.pi * m)).imag).T / 18
        r = np.median(np.diag(K))
        rg = np.random.default_rng(1)
        u = [np.median(K[np.arange(n), rg.permutation(n)]) for _ in range(5000)]
        O[d] = [n, r, np.mean(u), (1 + sum((x >= r for x in u))) / 5001]
        print(d, O[d])
    json.dump(O, open("results/R3/HALF.json", "w"), default=float)
    RE = json.load(open("results/./REST_summary.json"))
    import fin_core as C

    for k in ("P1", "P2", "P3", "P4", "P5", "P6"):
        print(k, RE["Oz|holm|" + k], {t: RE[f"Oz|{t}|{k}"] for t in ("eyesclosed", "eyesopen")})
