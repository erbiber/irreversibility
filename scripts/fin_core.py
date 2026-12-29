import numpy as np, mne, functools
from scipy.signal import fftconvolve, butter, sosfilt, detrend
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy import stats as st

mne.set_log_level("ERROR")


@functools.lru_cache(None)
def coef(fs, phase):
    return mne.filter.create_filter(
        np.zeros(int(100 * fs)), fs, 0.1, 30.0, fir_design="firwin", phase=phase, verbose=False
    )


def filt(x, fs, phase):
    h = coef(fs, phase)
    s = 0 if phase == "minimum" else (len(h) - 1) // 2
    return fftconvolve(x, h)[s : s + len(x)]


def hw5(x, fs, order=5):
    return sosfilt(butter(order, 140.0, fs=fs, output="sos"), x)


def good_mask(y, fs, amp, ptp, edge=40.0):
    h = int(round(0.5 * fs))
    w = 2 * h + 1
    b = (np.abs(y) > amp) | (maximum_filter1d(y, w) - minimum_filter1d(y, w) > ptp)
    g = ~b
    e = int(edge * fs)
    g[:e] = False
    g[-e:] = False
    return g


def O2(y, g, d=1):
    a, b, c = (y[: -2 * d], y[d:-d], y[2 * d :])
    k = (
        g[: -2 * d] & g[d:-d] & g[2 * d :]
        if d == 1
        else np.lib.stride_tricks.sliding_window_view(g, 2 * d + 1).all(1)
    )
    return float((np.sum((a < b) & (b < c) & k) - np.sum((a > b) & (b > c) & k)) / k.sum())


def skd(y, g):
    d = np.diff(y)[g[1:] & g[:-1]]
    d = d - d.mean()
    return float(np.mean(d**3) / np.mean(d**2) ** 1.5)


def AB(x, g, fs, phase, k=4):
    fx = filt(x, fs, phase)[::k]
    fr = filt(x[::-1], fs, phase)[::-1][::k]
    o = {}
    for nm, f in (
        ("O2", lambda y: O2(y, g)),
        ("O2d2", lambda y: O2(y, g, 2)),
        ("O2d4", lambda y: O2(y, g, 4)),
        ("O2d8", lambda y: O2(y, g, 8)),
        ("skew", lambda y: skd(y, g)),
    ):
        A, B = (f(fx), -f(fr))
        o[nm] = dict(A=A, S=(A + B) / 2, Dh=(A - B) / 2)
    return o


def fir_fit(y, g, events, lams, ridge=0.1):
    from scipy import sparse

    n = len(y)
    R, C, col = ([], [], 0)
    for on, L in events:
        for j, l in enumerate(L):
            r = on + l
            r = r[(r >= 0) & (r < n)]
            R.append(r)
            C.append(np.full(len(r), col + j))
        col += len(L)
    A = sparse.csr_matrix(
        (np.ones(sum(map(len, R))), (np.concatenate(R), np.concatenate(C))), shape=(n, col)
    )
    Ag = A[g]
    yg = y[g] - y[g].mean()
    mu = np.asarray(Ag.mean(0)).ravel()
    M = (Ag.T @ Ag).toarray() - g.sum() * np.outer(mu, mu)
    M[np.diag_indices(col)] += ridge * sum((len(e[0]) for e in events))
    beta = np.linalg.solve(M, Ag.T @ yg)
    return A @ beta


def quad_feats(L):
    i, j = np.triu_indices(L.shape[1])
    return np.hstack([L, L[:, i] * L[:, j]])


def _cvmse(X, y, nf=5):
    e = np.linspace(0, len(y), nf + 1).astype(int)
    s = 0.0
    for q in range(nf):
        tr = np.ones(len(y), bool)
        tr[max(0, e[q] - 20) : e[q + 1] + 20] = False
        A = X[tr]
        m = A.mean(0)
        ym = y[tr].mean()
        A = A - m
        b = np.linalg.solve(A.T @ A + 0.001 * tr.sum() * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
        s += np.sum((y[e[q] : e[q + 1]] - ym - (X[e[q] : e[q + 1]] - m) @ b) ** 2)
    return s / len(y)


def dirpred(Y, g, target, p=8):
    ok = np.lib.stride_tricks.sliding_window_view(g, p + 1).all(1)
    Z = np.clip((Y - Y[:, g].mean(1, keepdims=True)) / Y[:, g].std(1, keepdims=True), -5, 5)
    W = np.lib.stride_tricks.sliding_window_view(Z, p + 1, axis=1)[:, ok]
    t = W[target]
    pf, yf, pb, yb = (t[:, :p], t[:, p], t[:, 1:][:, ::-1], t[:, 0])
    af = np.hstack([w[:, :p] for w in W])
    ab = np.hstack([w[:, 1:][:, ::-1] for w in W])
    f = lambda a, ya, b, yb_: float(np.log(_cvmse(a, ya)) - np.log(_cvmse(b, yb_)))
    return dict(
        Dq=f(quad_feats(pf), yf, quad_feats(pb), yb), Dlin=f(pf, yf, pb, yb), Dch=f(af, yf, ab, yb)
    )


def r2cv(X, Y, folds):
    s = 0.0
    P = np.empty_like(Y)
    for q in np.unique(folds):
        tr = folds != q
        mx, my = (X[tr].mean(0), Y[tr].mean(0))
        A = X[tr] - mx
        lam = 0.001 * np.trace(A.T @ A) / A.shape[1]
        b = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Y[tr] - my))
        P[~tr] = my + (X[~tr] - mx) @ b
    return float(np.mean(1 - ((Y - P) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)))


def gmi(E, L):
    S = np.cov(np.hstack([E, L]).T)
    k = E.shape[1]
    l = lambda M: np.linalg.slogdet(M)[1]
    return float(0.5 * (l(S[:k, :k]) + l(S[k:, k:]) - l(S)))


def trial(E, L, rng, nsh=200):
    n = len(E)
    f = rng.permutation(np.arange(n) % 10)
    sh = np.mean([gmi(E, L[rng.permutation(n)]) for _ in range(nsh)]) if nsh else 0.0
    a, b = (r2cv(E, L, f), r2cv(L, E, f))
    return dict(MI=gmi(E, L) - sh, R2f=a, R2b=b, Dt=a - b)


def survival(y, g, stim, stype, fs, plant=None):
    r, v, tt, lagb, iv = ([], [], [], [], [])
    n0 = 0
    b0, b1 = (int(round(0.47 * fs)), int(round(0.67 * fs)))
    for a, b, ty in zip(stim[:-1], stim[1:], stype[:-1]):
        if b - a > 3.3 * fs or b > len(y) or (not g[a:b].all()):
            continue
        s = np.arange(b1, b - a)
        ys = y[a + s].astype(float).copy()
        l = (s - (b - a)) / fs
        base = y[a + b0 : a + b1].astype(float).copy()
        if plant is not None:
            ys = ys + plant(l)
            base = base + plant((np.arange(b0, b1) - (b - a)) / fs)
        r.append(ys - base.mean())
        tt.append(s - b1 + 1000 * ty)
        q = np.floor((l + 0.5) / 0.1 + 1e-09).astype(int)
        lagb.append(np.where(l >= -0.5 - 1e-09, np.clip(q, 0, 4), -1))
        n0 += 1
    Y = np.concatenate(r)
    T = np.unique(np.concatenate(tt), return_inverse=True)[1]
    Lb = np.concatenate(lagb)
    D = np.stack([(Lb == j).astype(float) for j in range(5)], 1)
    c = np.bincount(T).astype(float)
    dm = lambda x: x - (np.bincount(T, x) / c)[T]
    X = np.stack([dm(D[:, j]) for j in range(5)], 1)
    return (np.linalg.solve(X.T @ X, X.T @ dm(Y)), n0)


def signflip(d, n=20000, seed=20261228):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    s = rng.choice([-1, 1], size=(n, len(d)))
    m = d.mean()
    return dict(
        mean=float(m),
        se=float(d.std(ddof=1) / np.sqrt(len(d))),
        p=float((1 + np.sum(np.abs((s * d).mean(1)) >= abs(m) - 1e-15)) / (n + 1)),
        n=len(d),
    )


def tost(d, m):
    d = np.asarray(d, float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return float(
        max(st.t.sf((d.mean() + m) / se, len(d) - 1), st.t.cdf((d.mean() - m) / se, len(d) - 1))
    )


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    r = np.empty(len(p))
    q = 0
    for i, k in enumerate(o):
        q = max(q, (len(p) - i) * p[k])
        r[k] = min(1, q)
    return r.tolist()
