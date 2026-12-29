import glob, os, json, numpy as np, fin_core as C, carr
from v5a import fl
from scipy.signal import detrend
from multiprocessing import Pool

S = {(x["d"], x["s"], x["t"]): x for x in json.load(open("results/SRC4.json"))}


def one(p):
    d, s, t = os.path.basename(p)[:-4].split("_")
    t = t.lower()[4:]
    r = S.get((d, s, t))
    if r is None:
        return None
    z = np.load(p)
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    m = (X["TP9"] + X["TP10"]) / 2
    o = dict(d=d, s=s, t=t)
    for c in ("Oz", "Pz"):
        if c in r:
            y = fl(detrend(X[c] - m), fs, 30.0)[:: int(fs / 125)]
            g = C.good_mask(y, 125.0, 100, 150, edge=20.0)
            f = carr.bisp(y, g, 125.0)["f"]
            o[c] = [
                abs(r[c][0]) - r[c][1],
                float(np.log(carr.fir(y, 125.0, f - 1.5, f + 1.5)[g].std())),
            ]
    return o


with Pool(2) as p:
    o = [x for x in p.map(one, sorted(glob.glob("derived/v5/*.npz"))) if x]
json.dump(o, open("results/SRCG.json", "w"))
