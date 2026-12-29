import numpy as np, fin_core as C
from scipy.signal import fftconvolve, butter, sosfiltfilt
import mne

H = {}


def fir(x, fs, lo, hi):
    if (fs, lo, hi) not in H:
        H[fs, lo, hi] = mne.filter.create_filter(
            np.zeros(int(100 * fs)), fs, lo, hi, fir_design="firwin", phase="zero"
        )
    h = H[fs, lo, hi]
    return fftconvolve(x, h)[(len(h) - 1) // 2 :][: len(x)]


def rise(w, g, fd):

    def one(w, g):
        nb = sosfiltfilt(butter(3, [7, 13], "band", fs=fd, output="sos"), w)
        w4 = np.interp(np.arange(0, len(w) - 1, 0.25), np.arange(len(w)), w)
        s = nb > 0
        ch = np.flatnonzero(s[1:] != s[:-1]) + 1
        ex = []
        cg = np.r_[0, np.cumsum(~g)]
        for a, b in zip(ch[:-1], ch[1:]):
            if cg[b + 1] - cg[a]:
                ex.append(None)
                continue
            seg = w4[4 * a : 4 * b - 3]
            ex.append((4 * a + (np.argmax(seg) if s[a] else np.argmin(seg)), bool(s[a])))
        R, F = ([], [])
        for x, y in zip(ex[:-1], ex[1:]):
            if x and y and (0 < y[0] - x[0] < 4 * fd / 6):
                (F if x[1] else R).append(y[0] - x[0])
        return np.mean(R) / (np.mean(R) + np.mean(F)) - 0.5

    return (one(w, g) - one(w[::-1], g[::-1])) / 2


def swap(w, fd, sec=1.0):
    lo = fir(w, fd, None, 13.0)
    hi = w - lo
    k = int(round(sec * fd))
    return (lo + np.roll(hi, k), k)


def bisp(w, g, fd):
    n = int(round(2 * fd))
    st = np.arange(0, len(w) - n, n // 2)
    st = st[[g[s : s + n].all() for s in st]]
    S = np.fft.rfft(
        (w[st[:, None] + np.arange(n)] - w[st[:, None] + np.arange(n)].mean(1, keepdims=True))
        * np.hanning(n),
        axis=1,
    )
    f = np.arange(S.shape[1]) * fd / n
    P = np.mean(np.abs(S) ** 2, 0)
    r = np.flatnonzero((f >= 7) & (f <= 13))
    lp = np.log(P)
    fit = np.polyval(
        np.polyfit(np.log(f[(f >= 3) & (f <= 30)]), lp[(f >= 3) & (f <= 30)], 1), np.log(f[r])
    )
    i = r[np.argmax(lp[r] - fit)]
    b = np.mean(S[:, i] ** 2 * np.conj(S[:, 2 * i])) / np.sqrt(
        np.mean(np.abs(S[:, i]) ** 4) * np.mean(np.abs(S[:, 2 * i]) ** 2)
    )
    return dict(
        f=float(f[i]),
        re=float(b.real),
        im=float(b.imag),
        K=float(2 * b.real * b.imag),
        n=len(st),
        peak=float(
            lp[i]
            - np.polyval(
                np.polyfit(np.log(f[(f >= 3) & (f <= 30)]), lp[(f >= 3) & (f <= 30)], 1),
                np.log(f[i]),
            )
        ),
    )


def halves(g):
    n = np.flatnonzero(g)
    h = n[len(n) // 2]
    a, b = (g.copy(), g.copy())
    a[h:] = False
    b[:h] = False
    return (a, b)


def irr(w, g):
    a, b, c = (w[:-2], w[1:-1], w[2:])
    k = np.stack([a, b, c], 1)
    code = np.argsort(k, 1, kind="stable") @ np.array([9, 3, 1])
    ok = g[:-2] & g[1:-1] & g[2:]
    t = ok[:-1] & ok[1:]
    u, inv = np.unique(code, return_inverse=True)
    K = len(u)
    P = np.bincount(inv[:-1][t] * K + inv[1:][t], minlength=K * K).reshape(K, K).astype(float)
    P /= P.sum()
    m = (P > 0) & (P.T > 0)
    return float(np.sum(P[m] * np.log(P[m] / P.T[m])))


def carrier(w, g, fd):
    o = dict(
        O2=C.O2(w, g),
        rise=rise(w, g, fd),
        EP=irr(w, g),
        **{"b_" + k: v for k, v in bisp(w, g, fd).items()}
    )
    a, b = halves(g)
    for n, h in (("h1", a), ("h2", b)):
        o[n] = dict(
            O2=C.O2(w, h), rise=rise(w, h, fd), im=bisp(w, h, fd)["im"], K=bisp(w, h, fd)["K"]
        )
    v, k = swap(w, fd)
    gs = g & np.roll(g, k)
    o["O2_same"] = C.O2(w, gs)
    o["O2_swap"] = C.O2(v, gs)
    o["EP_same"] = irr(w, gs)
    o["EP_swap"] = irr(v, gs)
    o["rise_swap"] = rise(v, gs, fd)
    am = np.abs(sosfiltfilt(butter(3, [7, 13], "band", fs=fd, output="sos"), w))
    n = int(fd)
    am = np.convolve(am, np.ones(n) / n, "same")
    q = np.quantile(am[g], [1 / 3, 2 / 3])
    o["ter"] = [C.O2(w, g & m) for m in (am < q[0], (am >= q[0]) & (am < q[1]), am >= q[1])]
    return o
