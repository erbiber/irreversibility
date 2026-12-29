import json, glob, numpy as np, fin_core as C
from scipy.signal import detrend
from scipy.stats import binomtest

o = json.load(open("results/CARR_old.json"))
S = {}
for g in ("YA", "TD", "ASD SIBLING"):
    for c in ("Pz", "Oz"):
        w = [x[c] for x in o if x["g"] == g and c in x]
        p = np.array([x["b_peak"] for x in w])
        n = np.array([x["O2"] < 0 for x in w])
        q = np.argsort(np.argsort(p)) * 3 // len(p)
        S[f"{g}|{c}"] = [[int(n[q == i].sum()), int((q == i).sum())] for i in range(3)]
        print(g, c, "correct sign by alpha-peak tertile", S[f"{g}|{c}"])
json.dump(S, open("results/tert.json", "w"))
D = "results/FIN"
bn = lambda y, an, lo, hi, fs, m=5: (
    lambda e: np.stack([y[an[:, None] + np.arange(e[j], e[j + 1])].mean(1) for j in range(m)], 1)
)(np.round(np.linspace(lo, hi, m + 1) * fs).astype(int))
out = []
for jf in sorted(glob.glob(D + "/sub-*.json")):
    R = json.load(open(jf))
    if R["ds"] != "77" or R["status"] != "ok" or "E2_bg" not in R:
        continue
    s = R["subject"]
    z = np.load(f"{D}/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    x = detrend(z["X"].astype(float), axis=1)[list(z["ch"]).index("Pz")]
    y = C.filt(x, fs, "zero")
    g = np.repeat(C.good_mask(y[::4], fs / 4, 150, 200), 4)[: len(y)]
    g = np.pad(g, (0, len(y) - len(g)))
    e = np.flatnonzero(g)
    a, b = (e[0], e[-1] + 1)
    v = y[a:b].copy()
    k = g[a:b]
    v[~k] = np.interp(np.flatnonzero(~k), np.flatnonzero(k), v[k])
    rng = np.random.default_rng(int(s[4:]))
    st = np.sort(z["stim"].astype(int))
    ok = np.array(
        [q >= a and q + int(0.6 * fs) + 1 < b and g[q : q + int(0.6 * fs) + 1].all() for q in st]
    )
    an = st[ok] - a
    ty = z["stype"].astype(int)[np.argsort(z["stim"], kind="stable")][ok]
    F = np.fft.rfft(v - v.mean())
    r = []

    def f(sig):
        E, L = (bn(sig, an, 0, 0.15, fs), bn(sig, an, 0.3, 0.6, fs))
        for u in np.unique(ty):
            E[ty == u] -= E[ty == u].mean(0)
            L[ty == u] -= L[ty == u].mean(0)
        return C.r2cv(E, L, rng.permutation(np.arange(len(E)) % 10))

    real = f(v)
    sur = np.mean(
        [
            f(np.fft.irfft(np.abs(F) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(F))), len(v)))
            for _ in range(10)
        ]
    )
    out.append((R["group"], real, sur))
for g in ("TD", "ASD SIBLING"):
    w = np.array([o[1:] for o in out if o[0] == g])
    q = C.signflip(w[:, 0] - w[:, 1])
    print(
        g,
        len(w),
        "real %.3f clean surrogate %.3f diff %+.3f p %.3g"
        % (w[:, 0].mean(), w[:, 1].mean(), q["mean"], q["p"]),
    )
    S["R2|" + g] = [float(w[:, 0].mean()), float(w[:, 1].mean()), q["p"]]
json.dump(S, open("results/tert.json", "w"))
