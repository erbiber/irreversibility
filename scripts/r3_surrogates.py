import sys
import glob, json, os, numpy as np, fin_core as C
from v5a import fl
from v6a import epm
from scipy.signal import detrend
from multiprocessing import Pool


def one(p):
    z = np.load(p)
    d, s, t = os.path.basename(p)[:-4].split("_")
    lab = "R3" if p.startswith("r3/") else d
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    o = dict(d=lab, s=s, t=t.lower())
    if any((c not in X for c in ("TP9", "TP10"))):
        return None
    m = (X["TP9"] + X["TP10"]) / 2
    rng = np.random.default_rng(int(s[4:]) * 10 + (t.lower() == "eyesopen") + 7)
    for c in ("Oz", "Pz"):
        if c not in X:
            continue
        y = fl(detrend(X[c] - m), fs, 30.0)[:: int(fs / 125)]
        g = C.good_mask(y, 125.0, 100, 150, edge=20.0)
        if g.sum() < 90 * 125:
            continue
        F = np.abs(np.fft.rfft(y))
        v = []
        for _ in range(100):
            ph = np.exp(2j * np.pi * rng.random(len(F)))
            ph[0] = 1
            v.append(epm(np.fft.irfft(F * ph, len(y)), g)[0])
        o[c] = [epm(y, g)[0]] + v
    return o


if __name__ == "__main__":
    L = sorted(glob.glob("derived/v5/*.npz")) + sorted(glob.glob("r3/derived/v5/*.npz"))
    with Pool(2) as P:
        o = [x for x in P.imap(one, L, chunksize=2) if x]
    json.dump(o, open("results/R3/SURR100.json", "w"), default=float)
    print(len(o))
