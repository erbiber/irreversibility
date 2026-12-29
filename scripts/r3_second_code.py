import numpy as np, os, sys, json, warnings

warnings.filterwarnings("ignore")
from scipy.signal import firwin, fftconvolve, welch
from scipy.ndimage import maximum_filter1d as MX, minimum_filter1d as MN
from multiprocessing import Pool

S = open("scripts/ds005385_r3_subjects.txt").read().split()


def fz(x, h):
    n = len(h) // 2
    return fftconvolve(np.pad(x, n, mode="reflect"), h, "valid")


def bp(a, b, fs=125.0, T=3.3):
    n = int(T * fs) | 1
    return firwin(n, [a, b], fs=fs, pass_zero=False)


def main(x, fs):
    x = x - x.mean()
    lp = firwin(int(0.44 * fs) | 1, 33.75, fs=fs)
    x = fz(x, lp)[:: int(fs // 125)]
    n = int(33 * 125) | 1
    return x - fz(x, firwin(n, 0.05, fs=125.0))


def mask(y):
    w = 125
    r = MX(y, w + 1) - MN(y, w + 1)
    g = (abs(y) < 100) & (r < 150)
    g[:2500] = 0
    g[-2500:] = 0
    return g


def OA(y, g):
    t = g[:-2] & g[1:-1] & g[2:]
    d = np.diff(y)
    u = (d[:-1] > 0) & (d[1:] > 0)
    v = (d[:-1] < 0) & (d[1:] < 0)
    return 100 * (u[t].mean() - v[t].mean())


PM = {}
from itertools import permutations

P = list(permutations(range(3)))
CODE = {p: i for i, p in enumerate(P)}
MIR = [CODE[p[::-1]] for p in P]


def EP(y, g):
    a = np.stack([y[:-2], y[1:-1], y[2:]], 1)
    rk = np.argsort(np.argsort(a, 1, kind="stable"), 1)
    c = np.array([CODE[tuple(q)] for q in P])
    lut = np.zeros(27, int)
    for q in P:
        lut[q[0] * 9 + q[1] * 3 + q[2]] = CODE[q]
    c = lut[rk @ [9, 3, 1]]
    t = g[:-3] & g[1:-2] & g[2:-1] & g[3:]
    N = np.zeros((6, 6))
    np.add.at(N, (c[:-1][t], c[1:][t]), 1)
    p = N / N.sum()
    R = p[np.ix_(MIR, MIR)].T
    ok = (p > 0) & (R > 0)
    return 1000.0 * (p[ok] * np.log(p[ok] / R[ok])).sum()


def segs(y, g):
    X = []
    w = np.hanning(250)
    for i in range(0, len(y) - 250, 125):
        if g[i : i + 250].all():
            s = y[i : i + 250]
            X.append(np.fft.rfft((s - s.mean()) * w))
    return np.array(X)


def falpha(X):
    fr = np.arange(X.shape[1]) * 0.5
    p = np.log(np.mean(abs(X) ** 2, 0)[1:])
    f = fr[1:]
    k = (f >= 3) & (f <= 30)
    c = np.polyfit(np.log(f[k]), p[k], 1)
    r = p - np.polyval(c, np.log(f))
    k = np.where((f >= 7) & (f <= 13))[0]
    return f[k[np.argmax(r[k])]]


def bis(X, f):
    i = int(round(2 * f))
    A = X[:, i]
    B = X[:, 2 * i]
    return (A**2 * B.conj()).mean() / np.sqrt((abs(A) ** 4).mean() * (abs(B) ** 2).mean())


def dl(y, b, g, k):
    return (y - b + np.roll(b, k), g & np.roll(g, k))


def an(y, rg):
    g = mask(y)
    if g.sum() < 90 * 125:
        return dict(short=1)
    X = segs(y, g)
    f = falpha(X)
    o = dict(f=f, oa=OA(y, g))
    b = bis(X, f)
    o["b"] = [b.real, b.imag]
    B = {
        k: fz(y, bp(2 * f + s - 2.5, 2 * f + s + 2.5))
        for k, s in (("2f", 0), ("up", 5), ("dn", -5))
    }
    lo = fz(y, firwin(int(1.02 * 125) | 1, 14.6, fs=125.0))
    hi = y - lo
    B["oth"] = hi - fz(hi, bp(2 * f - 2.5, 2 * f + 2.5))
    o["low"] = OA(lo, g)
    o["ep"] = EP(y, g)
    for k in B:
        o["i_" + k] = OA(y - 2 * B[k], g)
        z, h = dl(y, B[k], g, 125)
        o["d_" + k] = OA(z, h)
        o["e_" + k] = EP(z, h)
    y0 = y[2500:-2500]
    F = np.fft.rfft(y0)
    q = []
    for _ in range(30):
        ph = np.exp(2j * np.pi * rg.random(len(F)))
        ph[0] = 1
        s = np.fft.irfft(abs(F) * ph, len(y0))
        q.append(EP(s, g[2500:-2500]))
    o["fl"] = np.mean(q)
    n = len(y)
    fr = np.fft.rfftfreq(n, 1 / 125.0)
    H = np.fft.rfft(hi)
    c = []
    for m in np.arange(17) / 8:
        c.append(OA(lo + np.fft.irfft(H * np.exp(-2j * np.pi * fr * m / (2 * f)), n), g))
    o["c"] = c
    return o


def one(a):
    src, s, t = a
    rg = np.random.default_rng(5)
    o = dict(src=src, s=s, t=t)
    import mne

    mne.set_log_level("ERROR")
    r = mne.io.read_raw_edf(f"data/ds005385/{s}_ses-1_task-{t}_acq-pre_eeg.edf")
    ch = ["Oz", "Pz", "TP9", "TP10", "POz", "O1", "O2"]
    X = r.get_data(ch) * 1000000.0
    fs = r.info["sfreq"]
    I = {c: i for i, c in enumerate(ch)}
    o["ch"] = ch
    if not all((c in I for c in ("TP9", "TP10"))):
        return o
    M = (X[I["TP9"]] + X[I["TP10"]]) / 2
    for c in ("Oz", "Pz"):
        if c in I:
            o[c] = an(main(X[I[c]] - M, fs), rg)
    if "Oz" in I and "f" in o["Oz"]:
        g = mask(main(X[I["Oz"]] - M, fs))
        R = {
            "avg": ["AVG"],
            "Cz": ["Cz"],
            "T": ["T7", "T8"],
            "loc": ["POz", "O1", "O2"],
            "POz": ["POz"],
            "locB": ["Pz", "PO7", "PO8"],
        }
        o["ref"] = {
            k: OA(main(X[I["Oz"]] - X[[I[c] for c in v]].mean(0), fs), g)
            for k, v in R.items()
            if all((c in I for c in v))
        }
    if "Oz" in I and "AVG" in I:
        y = main(X[I["Oz"]] - X[I["AVG"]], fs)
        g = mask(y)
        if g.sum() >= 90 * 125:
            o["avgown"] = OA(y, g)
    return o


if __name__ == "__main__":
    L = [("raw", s, t) for s in S for t in ("EyesClosed", "EyesOpen")]
    with Pool(2) as p:
        R = p.map(one, L, 4)
    json.dump(R, open("results/R3/RAW.json", "w"), default=float)
    rg = np.random.default_rng(7)
    D = {
        t: {r["s"]: r for r in R if r["t"] == t and "Oz" in r and ("f" in r["Oz"])}
        for t in ("EyesClosed", "EyesOpen")
    }
    W = [r["Oz"] for r in D["EyesClosed"].values()]
    g = lambda k: np.array([w[k] for w in W])

    def f(v):
        v = np.asarray(v, float)
        m = abs(v.mean())
        c = sum(
            (
                (abs((rg.choice([-1, 1], (2000, len(v))) * v).mean(1)) >= m - 1e-15).sum()
                for _ in range(10)
            )
        )
        return f"{v.mean():+.3f} n {len(v)} p {(1 + c) / 20001:.5f}"

    print("1", f(g("oa")))
    print("2", f(g("i_2f")), "controls", f(g("i_up")), f(g("i_dn")))
    for n, k in (("3", "i"), ("4", "d"), ("5", "e")):
        print(n, f(g(k + "_2f") - g(k + "_up")), f(g(k + "_2f") - g(k + "_dn")))
    m = np.arange(9) / 8
    b = np.array([complex(*w["b"]) for w in W])
    Q = (b[:, None] * np.exp(2j * np.pi * m)).imag
    C = np.array([w["c"][:9] for w in W])
    z = lambda v: (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True)
    K = z(C) @ z(Q).T / 9
    r = np.median(np.diag(K))
    n = len(W)
    u = np.array([np.median(K[np.arange(n), rg.permutation(n)]) for _ in range(5000)])
    print("6", r.round(3), u.mean().round(3), (1 + (u >= r).sum()) / 5001)
    print("7", f([x["ref"]["loc"] for x in D["EyesClosed"].values()]))
    s = sorted(set(D["EyesClosed"]) & set(D["EyesOpen"]))
    print("8", f([D["EyesClosed"][i]["Oz"]["oa"] - D["EyesOpen"][i]["Oz"]["oa"] for i in s]))
