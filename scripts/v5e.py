import glob, json, numpy as np, fin_core as C, carr, os
from v5a import fl, H
from scipy.signal import detrend, butter, sosfiltfilt, hilbert
from multiprocessing import Pool

FD = 125.0


def one(p):
    z = np.load(p)
    d, s, t = os.path.basename(p)[:-4].split("_")
    t = t.lower()
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    if any((c not in X for c in ("Oz", "TP9", "TP10"))):
        return None
    m = (X["TP9"] + X["TP10"]) / 2
    D = lambda x: fl(detrend(x), fs, 30.0)[:: int(fs / FD)]
    y = D(X["Oz"] - m)
    g = C.good_mask(y, FD, 100, 150, edge=20.0)
    if g.sum() < 90 * FD:
        return None
    f = carr.bisp(y, g, FD)["f"]
    h = lambda x: hilbert(
        sosfiltfilt(butter(3, [f - 1.5, f + 1.5], "band", fs=FD, output="sos"), x)
    )[g]
    a = h(y)
    o = dict(d=d, s=s, t=t, r={})
    for n, L in (
        ("localA", ["POz", "O1", "O2"]),
        ("POz", ["POz"]),
        ("localB", ["Pz", "PO7", "PO8"]),
        ("average", ["AVG"]),
    ):
        if all((c in X for c in L)):
            w = D(X["Oz"] - np.mean([X[c] for c in L], 0))
            b = h(w)
            c = np.mean(b * np.conj(a)) / np.sqrt(np.mean(abs(a) ** 2) * np.mean(abs(b) ** 2))
            q, hh = H(w, g)
            o["r"][n] = dict(
                OA=q, H=hh, ang=float(np.degrees(np.angle(c))), coh=float(abs(c)), m=C.O2(y, g)
            )
    return o


if __name__ == "__main__":
    with Pool(2) as P:
        o = [x for x in P.map(one, sorted(glob.glob("derived/v5/*.npz")), chunksize=4) if x]
    json.dump(o, open("results/V5E.json", "w"))
    S = lambda v: (lambda q: "%+.2f p%.2g n%d" % (100 * q["mean"], q["p"], len(v)))(
        C.signflip(np.array(v))
    )
    for d in ("R1", "R2"):
        for t in ("eyesclosed", "eyesopen"):
            for n in ("localA", "POz", "localB", "average"):
                w = [x["r"][n] for x in o if x["d"] == d and x["t"] == t and (n in x["r"])]
                f = np.array([abs(x["ang"]) > 90 for x in w])
                a = np.array([x["OA"] for x in w])
                hh = np.array([x["H"] for x in w])
                print(
                    d,
                    t,
                    n,
                    "flip %.0f%% med %.0f coh %.2f"
                    % (
                        100 * f.mean(),
                        np.median([abs(x["ang"]) for x in w]),
                        np.median([x["coh"] for x in w]),
                    ),
                    "| aligned",
                    S(np.where(f, -a, a)),
                    "| flipped",
                    S(a[f]) if f.sum() > 3 else "",
                    "| not",
                    S(a[~f]) if (~f).sum() > 3 else "",
                    "| H not",
                    S(hh[~f]) if (~f).sum() > 3 else "",
                )
