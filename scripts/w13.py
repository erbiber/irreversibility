from rv10 import *


def lowc(p):
    d, s, t = os.path.basename(p)[:-4].split("_")
    z = np.load(p)
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    if "open" not in t.lower() or any((c not in X for c in ("Oz", "TP9", "TP10"))):
        return None
    y = fl(detrend(X["Oz"] - (X["TP9"] + X["TP10"]) / 2), fs, 30.0)[:: int(fs / 125)]
    g = C.good_mask(y, 125.0, 100, 150, edge=20.0)
    if g.sum() < 90 * 125:
        return None
    f = carr.bisp(y, g, 125.0)["f"]
    return (
        d,
        C.O2(y, g),
        C.O2(y - 2 * nb(y, 125.0, f - 5, 2.0), g),
        C.O2(y - 2 * nb(y, 125.0, f, 2.0), g),
    )


if __name__ == "__main__":
    with Pool(2) as P:
        o = [x for x in P.map(lowc, sorted(glob.glob("derived/v5/*.npz"))) if x]
    json.dump(o, open("results/W13.json", "w"), default=float)
    rng = np.random.default_rng(1)
    for d in ("R1", "R2"):
        a = 100 * np.array([x[1:] for x in o if x[0] == d])
        S = rng.choice([-1, 1], (20000, len(a)))
        print(
            d,
            len(a),
            a.mean(0).round(2),
            "p low",
            ((abs((S * a[:, 1]).mean(1)) >= abs(a[:, 1].mean())).sum() + 1) / 20001,
        )
