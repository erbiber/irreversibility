import os, glob, json, numpy as np, fin_core as C, warnings

warnings.filterwarnings("ignore")
from v5a import fl
from scipy.signal import detrend, welch
from scipy.stats import wilcoxon, spearmanr
from multiprocessing import Pool

FD = 125.0


def one(p):
    d, s, t = os.path.basename(p)[:-4].split("_")
    t = t.lower()[4:]
    z = np.load(p)
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    q = int(fs / FD)
    o = dict(d=d, s=s, t=t, hf={})
    if any((c not in X for c in ("TP9", "TP10"))):
        return None
    m = (X["TP9"] + X["TP10"]) / 2
    D = lambda x: fl(detrend(x), fs, 30.0)[::q]
    rng = np.random.default_rng(7)
    for c in ("Oz", "Pz"):
        if c not in X:
            continue
        y = D(X[c] - m)
        g = C.good_mask(y, FD, 100, 150, edge=20.0)
        if g.sum() < 90 * FD:
            continue
        F = np.fft.rfft(y)
        S = []
        for _ in range(20):
            ph = np.exp(2j * np.pi * rng.random(len(F)))
            ph[0] = 1
            S.append(C.O2(np.fft.irfft(abs(F) * ph, len(y)), g))
        o[c] = [C.O2(y, g), float(np.mean(np.abs(S))), float(np.sqrt(np.mean(np.square(S))))]
    for c in z["ch"]:
        if c in ("TP9", "TP10", "AVG"):
            continue
        fr, P = welch((X[c] - X["AVG"])[int(20 * fs) : -int(20 * fs)], fs, nperseg=int(fs))
        o["hf"][str(c)] = float(np.log10(np.median(P[(fr >= 55) & (fr <= 95)])))
    return o if "Oz" in o or "Pz" in o else None


if __name__ == "__main__":
    with Pool(2) as p:
        o = [x for x in p.map(one, sorted(glob.glob("derived/v5/*.npz")), chunksize=2) if x]
    json.dump(o, open("results/SRC4.json", "w"))
    G = lambda d, t: [r for r in o if r["d"] == d and r["t"] == t and ("Oz" in r)]
    print("C1 mean log10 power 55-95")
    for c in [
        "Fz",
        "F3",
        "F4",
        "C3",
        "Cz",
        "C4",
        "T7",
        "T8",
        "P7",
        "P3",
        "Pz",
        "P4",
        "P8",
        "PO7",
        "POz",
        "PO8",
        "O1",
        "Oz",
        "O2",
    ]:
        a = [
            np.mean([r["hf"][c] for r in G(d, t) if c in r["hf"]])
            for d in ("R1", "R2")
            for t in ("closed", "open")
        ]
        k = [
            spearmanr(*zip(*[(r["Oz"][0], r["hf"][c]) for r in G(d, "open") if c in r["hf"]]))
            for d in ("R1", "R2")
        ]
        print(
            "%4s" % c,
            "%7.2f" * 4 % tuple(a),
            "| OA(Oz,open)~hf R1 %.2f (%.4f) R2 %.2f (%.4f)" % (k[0][0], k[0][1], k[1][0], k[1][1]),
        )
    print("C2")
    for d in ("R1", "R2"):
        for c in ("Oz", "Pz"):
            A, B = [
                {r["s"]: r[c] for r in o if r["d"] == d and r["t"] == t and (c in r)}
                for t in ("closed", "open")
            ]
            s = sorted(set(A) & set(B))
            f = lambda M: 100 * np.array([abs(M[i][0]) - M[i][1] for i in s])
            a, b = (f(A), f(B))
            zf = lambda M: np.array([abs(M[i][0]) / M[i][2] for i in s])
            print(
                d,
                c,
                len(s),
                "surrogate |OA| closed %.2f open %.2f"
                % (100 * np.mean([A[i][1] for i in s]), 100 * np.mean([B[i][1] for i in s])),
                "excess closed %.2f open %.2f med %.2f %.2f wilc p %.4f share %.2f"
                % (
                    a.mean(),
                    b.mean(),
                    np.median(a),
                    np.median(b),
                    wilcoxon(a, b).pvalue,
                    np.mean(a > b),
                ),
                "| z-scaled med %.1f %.1f p %.4f"
                % (np.median(zf(A)), np.median(zf(B)), wilcoxon(zf(A), zf(B)).pvalue),
            )
