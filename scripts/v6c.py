import glob, json, os, numpy as np, fin_core as C, carr
from v5a import fl
from v6a import nb, epm
from scipy.signal import detrend
from multiprocessing import Pool


def rest(p):
    z = np.load(p)
    d, s, t = os.path.basename(p)[:-4].split("_")
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    o = dict(d=d, s=s, t=t.lower())
    if any((c not in X for c in ("TP9", "TP10"))):
        return None
    m = (X["TP9"] + X["TP10"]) / 2
    fd = 125.0
    k = 125
    for c in ("Oz", "Pz"):
        if c not in X:
            continue
        y = fl(detrend(X[c] - m), fs, 30.0)[:: int(fs / 125)]
        g = C.good_mask(y, fd, 100, 150, edge=20.0)
        if g.sum() < 90 * fd:
            continue
        f = carr.bisp(y, g, fd)["f"]
        gs = g & np.roll(g, k)
        hi = y - carr.fir(y, fd, None, 13.0)
        b = nb(y, fd, 2 * f)
        sh = lambda w: y - w + np.roll(w, k)
        q = dict(oa=C.O2(y, gs), oa_d=C.O2(sh(b), gs), ep=epm(y, gs)[0])
        q["d_2f"] = epm(sh(b), gs)[0]
        q["inv"] = epm(y - 2 * b, gs)[0]
        for n, f0 in (("up", 2 * f + 5), ("dn", 2 * f - 5)):
            w = nb(y, fd, f0)
            q["d_" + n] = epm(sh(w), gs)[0]
            sc = b[g].std() / w[g].std()
            y3 = y - w + sc * w
            q["e0_" + n] = epm(y3, gs)[0]
            q["e_" + n] = epm(y3 - sc * w + sc * np.roll(w, k), gs)[0]
        q["d_other"] = epm(sh(hi - b), gs)[0]
        o[c] = q
    return o if "Oz" in o or "Pz" in o else None


if __name__ == "__main__":
    with Pool(2) as P:
        o = [x for x in P.map(rest, sorted(glob.glob("derived/v5/*.npz")), chunksize=2) if x]
    json.dump(o, open("results/V6C.json", "w"))
