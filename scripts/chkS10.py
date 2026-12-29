import json, numpy as np
from srcD import flt, slowhp, OA, mask
from scipy.signal import hilbert
from multiprocessing import Pool


def one(k):
    d, s = k
    z = np.load(f"derived/v5/{d}_{s}_{('eyesclosed' if d == 'R1' else 'EyesClosed')}.npz")
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    if any((c not in X for c in ("Oz", "POz", "O1", "O2", "TP9", "TP10"))):
        return None
    P = lambda x: flt(slowhp(x - x.mean(), fs), fs, None, 30.0)[:: int(fs / 125)]
    y = P(X["Oz"] - (X["TP9"] + X["TP10"]) / 2)
    w = P(X["Oz"] - (X["POz"] + X["O1"] + X["O2"]) / 3)
    g = mask(y, 125.0)
    if g.sum() < 90 * 125:
        return None
    from scipy.signal import welch

    fr, Pw = welch(y[2500:-2500], 125, nperseg=500)
    r = (fr >= 7) & (fr <= 13)
    b = (fr >= 3) & (fr <= 30)
    f = fr[r][
        np.argmax(
            (
                np.log(Pw)
                - np.polyval(np.polyfit(np.log(fr[b]), np.log(Pw[b]), 1), np.log(fr.clip(0.1)))
            )[r]
        )
    ]
    a, c = [hilbert(flt(v, 125.0, f - 1.5, f + 1.5))[g] for v in (y, w)]
    return (d, OA(w, g), abs(np.degrees(np.angle(np.mean(c * np.conj(a))))))


K = [(r["d"], r["s"]) for r in json.load(open("results/SRC1.json")) if r["t"] == "closed"]
if __name__ == "__main__":
    with Pool(2) as p:
        o = [x for x in p.map(one, K) if x]
    for d in ("R1", "R2"):
        A = np.array([x[1:] for x in o if x[0] == d])
        print(
            d,
            len(A),
            "mean OA %.2f" % A[:, 0].mean(),
            "inverted %.0f %%" % (100 * np.mean(A[:, 1] > 90)),
            [
                "%.2f (n %d)" % (A[m, 0].mean(), m.sum())
                for l in (0, 45, 90, 135)
                for m in [(A[:, 1] >= l) & (A[:, 1] < l + 45.001)]
            ],
            "inv vs not %.2f %.2f" % (A[A[:, 1] > 90, 0].mean(), A[A[:, 1] <= 90, 0].mean()),
        )
