import json, numpy as np, sys
import fb_core as C
from scipy.signal import lfilter

N = int(400 * C.FS)
SEG = (int(50 * C.FS), int(350 * C.FS))
R = 40


def gen(kind, rng):
    if kind in ("G", "NG"):
        r, th = (0.95, 2 * np.pi * 10 / C.FS)
        a = lfilter([1], [1, -2 * r * np.cos(th), r * r], rng.standard_normal(N + 5000))[5000:]
        b = lfilter([1], [1, -0.995], rng.standard_normal(N + 5000))[5000:]
        g = a / a.std() + 0.5 * b / b.std()
        g = (g - g.mean()) / g.std()
        return g if kind == "G" else g + 0.5 * (g**2 - 1)
    k = np.exp(-np.arange(int(0.2 * C.FS)) / (0.02 * C.FS))
    e = rng.gamma(2.0, 1.0, N + len(k)) - 2.0
    return lfilter(k, [1], e)[len(k) :]


out = {}
for kind in ("G", "NG", "IR"):
    for ch in C.CHAINS:
        rows = []
        for i in range(R):
            x = gen(kind, np.random.default_rng(20261228 + i))
            a, b = C.AB(x, ch, SEG)
            rows.append(
                {
                    f"{k}_{q}": v
                    for k in a
                    for q, v in (("A", a[k]), ("S", (a[k] + b[k]) / 2), ("Dh", (a[k] - b[k]) / 2))
                }
            )
        res = {}
        for key in rows[0]:
            v = np.array([r[key] for r in rows])
            se = v.std(ddof=1) / np.sqrt(R)
            res[key] = dict(
                mean=float(v.mean()),
                se=float(se),
                t=float(v.mean() / se) if abs(v.mean()) > 1e-12 else 0.0,
            )
        out[f"{kind}|{ch}"] = res
        print(
            kind,
            ch,
            " ".join(
                (
                    f"{s}: A t={res[s + '_A']['t']:+.1f} S t={res[s + '_S']['t']:+.1f} Dh t={res[s + '_Dh']['t']:+.1f}"
                    for s in ("O2", "skew", "dp")
                )
            ),
            flush=True,
        )
json.dump(out, open("results/FB_precheck_synthetic.json", "w"), indent=1)
