import glob, json, os, numpy as np, mne, fin_core as C, carr, delay
from v5a import fl
from scipy.signal import detrend, fftconvolve
from scipy.stats import spearmanr
from multiprocessing import Pool

HH = {}


def nb(w, fs, f0, h=2.0):
    k = (fs, f0, h)
    if k not in HH:
        HH[k] = mne.filter.create_filter(
            np.zeros(int(100 * fs)),
            fs,
            f0 - h,
            f0 + h,
            l_trans_bandwidth=1.0,
            h_trans_bandwidth=1.0,
            fir_design="firwin",
            phase="zero",
            verbose="ERROR",
        )
    b = HH[k]
    return fftconvolve(w, b)[(len(b) - 1) // 2 :][: len(w)]


MIR = None
PAT = np.array([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])


def epm(w, g):
    a = np.stack([w[:-2], w[1:-1], w[2:]], 1)
    rk = np.argsort(np.argsort(a, 1, kind="stable"), 1)
    code = np.array([np.flatnonzero((PAT == r).all(1))[0] for r in PAT])
    lut = {tuple(p): i for i, p in enumerate(PAT)}
    T = np.full((3, 3, 3), -1)
    for p, i in lut.items():
        T[p] = i
    c = T[rk[:, 0], rk[:, 1], rk[:, 2]]
    m = np.array([lut[tuple(p[::-1])] for p in PAT])
    ok = g[:-2] & g[1:-1] & g[2:]
    t = ok[:-1] & ok[1:]
    P = np.bincount(c[:-1][t] * 6 + c[1:][t], minlength=36).reshape(6, 6).astype(float)
    P /= P.sum()
    Q = P[np.ix_(m, m)].T
    z = (P > 0) & (Q > 0)
    old = (P > 0) & (P.T > 0)
    return (
        float(np.sum(P[z] * np.log(P[z] / Q[z]))),
        float(np.sum(P[old] * np.log(P[old] / P.T[old]))),
        float(P[~z].sum()),
        float(P[~old].sum()),
    )


def tests(w, g, fd):
    f = carr.bisp(w, g, fd)["f"]
    k = int(fd)
    gs = g & np.roll(g, k)
    o = dict(f=f, oa=C.O2(w, g))
    lo = carr.fir(w, fd, None, 13.0)
    hi = w - lo
    for n, f0 in (("2f", 2 * f), ("up", 2 * f + 5), ("dn", 2 * f - 5)):
        b = nb(w, fd, f0)
        o["i_" + n] = C.O2(w - 2 * b, g)
        o["d_" + n] = C.O2(w - b + np.roll(b, k), gs)
    b = nb(w, fd, 2 * f)
    r = hi - b
    o["d_other"] = C.O2(w - r + np.roll(r, k), gs)
    return o


def tk(j):
    delay.curve = tests
    r = delay.task(j)
    return dict(k="task", **r) if r else None


def rest(p):
    z = np.load(p)
    d, s, t = os.path.basename(p)[:-4].split("_")
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    o = dict(k="rest", d=d, s=s, t=t.lower())
    if any((c not in X for c in ("TP9", "TP10"))):
        return None
    m = (X["TP9"] + X["TP10"]) / 2
    D = lambda x: fl(detrend(x), fs, 30.0)[:: int(fs / 125)]
    rng = np.random.default_rng(
        abs(hash((d, s, t))) % 2**31
        if 0
        else int("".join((c for c in s if c.isdigit())) or 0) * 10 + (t.lower() == "eyesopen")
    )
    fd = 125.0
    for c in ("Oz", "Pz"):
        if c not in X:
            continue
        y = D(X[c] - m)
        g = C.good_mask(y, fd, 100, 150, edge=20.0)
        if g.sum() < 90 * fd:
            continue
        q = tests(y, g, fd)
        f = q["f"]
        b = nb(y, fd, 2 * f)
        q["ep"] = epm(y, g)
        k = 125
        gs = g & np.roll(g, k)
        q["ep_s"] = epm(y, gs)[0]
        q["ep_d"] = epm(y - b + np.roll(b, k), gs)[0]
        u = nb(y, fd, 2 * f + 5)
        q["ep_u"] = epm(y - u + np.roll(u, k), gs)[0]
        F = np.fft.rfft(y)
        S = []
        for _ in range(5):
            ph = np.exp(2j * np.pi * rng.random(len(F)))
            ph[0] = 1
            S.append(epm(np.fft.irfft(np.abs(F) * ph, len(y)), g)[:2])
        q["ep_f"] = np.mean(S, 0).tolist()
        if c == "Oz":
            v, dn = (nb(y, fd, 2 * f + 5), nb(y, fd, 2 * f - 5))
            q["pw"] = {}
            for n, w in (("up", v), ("dn", dn)):
                sc = b[g].std() / w[g].std()
                y3 = y - w + sc * w
                q["pw"][n] = (C.O2(y3, g) - C.O2(y3 - 2 * sc * w, g)) / 2
            n = 250
            st = np.arange(0, len(y) - n, n)
            st = st[[g[a : a + n].all() for a in st]]
            am = lambda w: np.array([w[a : a + n].std() for a in st])
            A = am(carr.fir(y, fd, f - 1.5, f + 1.5))
            q["ac"] = {
                n_: float(spearmanr(A, am(w))[0]) for n_, w in (("2f", b), ("up", v), ("dn", dn))
            }
            ch = [x for x in z["ch"] if x not in ("TP9", "TP10", "AVG")]
            Y = [D(X[x] - X["AVG"]) for x in ch]
            P = lambda f0: np.log([nb(w, fd, f0)[g].std() for w in Y])
            a = P(f)
            q["topo"] = {
                n_: float(np.corrcoef(a, P(f0))[0, 1])
                for n_, f0 in (("2f", 2 * f), ("up", 2 * f + 5), ("dn", 2 * f - 5))
            }
        o[c] = q
    return o if "Oz" in o or "Pz" in o else None


def go(p):
    return rest(p) if p.endswith(".npz") else tk(p)


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    from scipy.signal import lfilter

    for n in (30000, 300000, 3000000):
        x = lfilter(
            [1], [1, -2 * 0.95 * np.cos(2 * np.pi * 10 / 125), 0.9025], rng.standard_normal(n)
        )
        print("AR reversible", n, "corrected %.6f as used %.6f" % epm(x, np.ones(n, bool))[:2])
    with Pool(2) as P:
        o = [
            x
            for x in P.map(
                go,
                sorted(glob.glob("results/FIN/sub-*.json")) + sorted(glob.glob("derived/v5/*.npz")),
                chunksize=2,
            )
            if x
        ]
    json.dump(o, open("results/V6A.json", "w"))
    print(len(o))
