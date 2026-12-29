import json, glob, os, numpy as np, fin_core as C, carr
from multiprocessing import Pool

FD = 125.0


def bs(w, g, f):
    n = 250
    s = np.arange(0, len(w) - n, n // 2)
    s = s[[g[a : a + n].all() for a in s]]
    X = w[s[:, None] + np.arange(n)]
    S = np.fft.rfft((X - X.mean(1, keepdims=True)) * np.hanning(n), axis=1)
    i = int(round(f * 2))
    o = {}
    for nm, (a, b) in {
        "f,f": (i, i),
        "f,2f": (i, 2 * i),
        "f,2f-3": (i, 2 * i - 6),
        "f,2f+3": (i, 2 * i + 6),
        "2f+? ctrl f-3,2f": (i - 6, 2 * i),
    }.items():
        T = S[:, a] * S[:, b] * np.conj(S[:, a + b])
        q = T.mean() / np.sqrt(
            np.mean(abs(S[:, a] * S[:, b]) ** 2) * np.mean(abs(S[:, a + b]) ** 2)
        )
        o[nm] = [q.real, q.imag]
    return o


def skewparts(w, g):
    lo = carr.fir(w, FD, None, 13.0)
    hi = w - lo
    m = g[1:] & g[:-1]
    a, b = (np.diff(lo)[m], np.diff(hi)[m])
    s = (a + b).std() ** 3
    return [
        np.mean(a**3) / s,
        3 * np.mean(a * a * b) / s,
        3 * np.mean(a * b * b) / s,
        np.mean(b**3) / s,
    ]


def one(a):
    k, p, c = a
    if k == "R1":
        z = np.load(p)
        y = z["Y"][c]
        g = C.good_mask(y, FD, 100, 150, edge=20.0)
        t = os.path.basename(p)[:-4].split("_")[1]
        ch = ("Pz", "Oz")[c]
    else:
        z = np.load(p)
        y = z["y"].astype(float)
        g = z["g"]
        q = os.path.basename(p)[:-4].split("_")
        t = {"EyesClosed": "eyesclosed", "EyesOpen": "eyesopen"}[q[1]]
        ch = q[2]
    f = carr.bisp(y, g, FD)["f"]
    return dict(
        d=k,
        t=t,
        ch=ch,
        s=os.path.basename(p)[:7],
        oa=C.O2(y, g),
        b=bs(y, g, f),
        sk=skewparts(y, g),
        f=f,
    )


if __name__ == "__main__":
    L = [("R1", p, c) for p in sorted(glob.glob("derived/sig/*.npz")) for c in (0, 1)] + [
        ("R2", p, 0) for p in sorted(glob.glob("results/R2/*z.npz"))
    ]
    with Pool(2) as P:
        o = P.map(one, L, chunksize=4)
    json.dump(o, open("results/THIRD.json", "w"))
    F = lambda v: (lambda q: "%+.4f(p%.2g)" % (q["mean"], q["p"]))(C.signflip(np.array(v)))
    for d in ("R1", "R2"):
        for ch in ("Oz", "Pz"):
            for t in ("eyesclosed", "eyesopen"):
                w = [x for x in o if (x["d"], x["t"], x["ch"]) == (d, t, ch)]
                print("\n", d, ch, t, len(w))
                for k in w[0]["b"]:
                    print(
                        "   b(%s) Re %s Im %s"
                        % (k, F([x["b"][k][0] for x in w]), F([x["b"][k][1] for x in w]))
                    )
                print(
                    "   skew parts lll, llh, lhh, hhh",
                    [F([x["sk"][i] for x in w]) for i in range(4)],
                )
                from scipy.stats import spearmanr

                print(
                    "   rho OA with Im(f,f) %.2f, Im(f,2f) %.2f"
                    % tuple(
                        (
                            spearmanr([x["oa"] for x in w], [x["b"][k][1] for x in w])[0]
                            for k in ("f,f", "f,2f")
                        )
                    )
                )
