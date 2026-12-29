import os, glob, json, numpy as np, fin_core as C, carr
from v5a import fl
from scipy.signal import detrend
from multiprocessing import Pool

LP = (25.0, 30.0, 35.0, 40.0, 45.0)


def run(x, fs, g, f, res=lambda w: w):
    q2 = int(round(fs / 250.0))
    f2 = fs / q2
    o = {}
    y = fl(x, fs, 30.0)[::q2]
    g2 = np.repeat(g, 2)
    for hi in LP:
        w = fl(x, fs, hi)[::q2]
        n = min(len(w), len(g2))
        w, gg = (w[:n], g2[:n])
        b = carr.fir(w, f2, 2 * f - 2.5, 2 * f + 2.5)
        r = w - carr.fir(w, f2, None, 2 * f + 2.5)
        a = C.O2(w, gg, 2)
        o[str(int(hi))] = [a, (a - C.O2(w - 2 * b, gg, 2)) / 2, (a - C.O2(w - 2 * r, gg, 2)) / 2]
    return o


def rest(p):
    z = np.load(p)
    d, s, t = os.path.basename(p)[:-4].split("_")
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    if any((c not in X for c in ("Oz", "TP9", "TP10"))):
        return None
    x = detrend(X["Oz"] - (X["TP9"] + X["TP10"]) / 2)
    y = fl(x, fs, 30.0)[:: int(fs / 125)]
    g = C.good_mask(y, 125.0, 100, 150, edge=20.0)
    if g.sum() < 90 * 125:
        return None
    return dict(g=d + " " + t.lower(), o=run(x, fs, g, carr.bisp(y, g, 125.0)["f"]))


def task(j):
    R = json.load(open(j))
    z = np.load(j.replace(".json", ".npz"), allow_pickle=True)
    ch = list(z["ch"])
    if "Oz" not in ch:
        return None
    fs = float(z["fs"])
    x = detrend(z["X"].astype(float)[ch.index("Oz")])
    y = fl(x, fs, 30.0)[::4]
    g = C.good_mask(y, fs / 4, *((100, 150) if R["ds"] == "18" else (150, 200)))
    if g.sum() < 120 * fs / 4:
        return None
    return dict(g=R["group"], o=run(x, fs, g, carr.bisp(y, g, fs / 4)["f"]))


def go(p):
    return rest(p) if "/v5/" in p else task(p)


if __name__ == "__main__":
    with Pool(2) as p:
        o = [
            x
            for x in p.map(
                go,
                sorted(glob.glob("derived/v5/*.npz")) + sorted(glob.glob("results/FIN/sub-*.json")),
                chunksize=4,
            )
            if x
        ]
    json.dump(o, open("results/V5B.json", "w"))
    for g in (
        "YA",
        "TD",
        "ASD SIBLING",
        "R1 eyesclosed",
        "R2 eyesclosed",
        "R1 eyesopen",
        "R2 eyesopen",
    ):
        w = [x["o"] for x in o if x["g"] == g]
        print(g, len(w))
        for i, n in enumerate(("OA", "H 2f band", "H above 2f+2.5")):
            print(
                "   %-15s" % n,
                [
                    (lambda q: "%+.2f p%.1g" % (100 * q["mean"], q["p"]))(
                        C.signflip(np.array([x[str(int(h))][i] for x in w]))
                    )
                    for h in LP
                ],
            )
