import numpy as np
from rv10 import *
from scipy.signal import hilbert, welch

rng = np.random.default_rng(11)
T = []
for r in (0.985, 0.98, 0.97, 0.95):
    S = []
    W = []
    for _ in range(20):
        x = lfilter(
            [1], [1, -2 * r * np.cos(2 * np.pi * 10 / 125), r**2], rng.standard_normal(50000)
        )
        x /= x.std()
        h = hilbert(x)
        f, p = welch(x, 125, "hann", 250, 125)
        pk = p.argmax()
        q = np.interp(np.arange(0, 40, 0.02), f, p)
        W.append((q > p[pk] / 2).sum() * 0.02)
        y = fl(
            x - 0.25 * np.imag(h**2) / abs(h).mean() + 0.1 * rng.standard_normal(50000), 125.0, 30.0
        )
        S.append(core(y, np.ones(50000, bool), 125.0))
    m = {k: np.mean([s[k] for s in S]) for k in ("oa", "al2", "al3")}
    sw = np.nanmean(np.array([s["sw"] for s in S], float), 0)
    print(
        r,
        "width %.2f" % np.mean(W),
        "oa %.2f" % (100 * m["oa"]),
        "share al2 %.2f al3 %.2f" % (m["al2"] / m["oa"], m["al3"] / m["oa"]),
        "2f %.2f -5 %.2f +5 %.2f" % (sw[7] / m["oa"], sw[2] / m["oa"], sw[12] / m["oa"]),
    )
    T.append(
        [
            r,
            *[
                float(q)
                for q in (
                    sw[7] / m["oa"],
                    sw[2] / m["oa"],
                    sw[12] / m["oa"],
                    m["al2"] / m["oa"],
                    m["al3"] / m["oa"],
                )
            ],
        ]
    )
json.dump(T, open("results/W11.json", "w"))
