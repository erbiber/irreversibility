import glob, json, numpy as np, pandas as pd
from scipy.signal import welch
from scipy.stats import binomtest
from sklearn.cluster import KMeans


def var(x):
    return float(np.var(x))


def spec_ent(x, fs):
    f, p = welch(x, fs, nperseg=int(2 * fs))
    p = p[1:] / p[1:].sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(p)))


def _codes(x, tiefree):
    a, b, c = (x[:-2], x[1:-1], x[2:])
    if tiefree:
        k = (a != b) & (b != c) & (a != c)
        a, b, c = (a[k], b[k], c[k])
    return np.argsort(np.stack([a, b, c], 1), 1, kind="stable") @ np.array([9, 3, 1])


def pe(x, tiefree):
    _, n = np.unique(_codes(x, tiefree), return_counts=True)
    p = n / n.sum()
    return float(-(p * np.log(p)).sum() / np.log(6))


def lz(x):
    s = (x > np.median(x)).astype(np.uint8)
    n = len(s)
    i, k, l, c, km = (0, 1, 1, 1, 1)
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            km = max(k, km)
            i += 1
            if i == l:
                c += 1
                l += km
                if l + 1 > n:
                    break
                i, k, km = (0, 1, 1)
            else:
                k = 1
    return float(c * np.log2(n) / n)


def sampen(x, m=2):
    x = (x - x.mean()) / x.std()
    r = 0.2
    N = len(x)

    def cnt(mm):
        T = np.lib.stride_tricks.sliding_window_view(x, mm)[: N - m]
        c = 0
        for i in range(len(T) - 1):
            c += int(np.sum(np.max(np.abs(T[i + 1 :] - T[i]), 1) <= r))
        return c

    B = cnt(m)
    A = cnt(m + 1)
    return float(-np.log(A / B))


def mse(x, s):
    n = len(x) // s
    return sampen(x[: n * s].reshape(n, s).mean(1))


def ep_markov(states):
    u, inv = np.unique(states, return_inverse=True)
    K = len(u)
    P = np.zeros((K, K))
    np.add.at(P, (inv[:-1], inv[1:]), 1)
    P /= P.sum()
    m = (P > 0) & (P.T > 0)
    return float(np.sum(P[m] * np.log(P[m] / P.T[m])))


def zanin(x, fs):
    W = int(10 * fs)
    fr = []
    for s in range(0, len(x) - W + 1, W):
        c = _codes(x[s : s + W], True)
        n = np.bincount(c, minlength=27)
        pairs = [(5, 21), (7, 19), (11, 15)]
        sig = [
            binomtest(int(n[a]), int(n[a] + n[b]), 0.5).pvalue < 0.01 if n[a] + n[b] > 0 else False
            for a, b in pairs
        ]
        fr.append(np.mean(sig))
    return float(np.mean(fr))


def o2(x):
    a, b, c = (x[:-2], x[1:-1], x[2:])
    return float(np.mean((a < b) & (b < c)) - np.mean((a > b) & (b > c)))


def skew_d(x):
    d = np.diff(x)
    d = d - d.mean()
    return float((d**3).mean() / (d**2).mean() ** 1.5)


def _ar_mse(x, p=10):
    X = np.lib.stride_tricks.sliding_window_view(x, p + 1)
    A = X[:, :p]
    y = X[:, p]
    A1 = np.column_stack([A, np.ones(len(A))])
    b = np.linalg.lstsq(A1, y, rcond=None)[0]
    return float(np.mean((y - A1 @ b) ** 2))


def dirpred(x):
    return float(np.log(_ar_mse(x)) - np.log(_ar_mse(x[::-1])))


def pastfut_mi(x, fs):
    L = int(0.25 * fs)
    B = np.lib.stride_tricks.sliding_window_view(x, 2 * L)[::L]
    S = np.cov(B.T)
    ld = lambda M: np.linalg.slogdet(M)[1]
    return float(0.5 * (ld(S[:L, :L]) + ld(S[L:, L:]) - ld(S)))


def biv(X, fs):
    Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    lab = KMeans(8, n_init=4, random_state=0).fit_predict(Z.T)
    ep = ep_markov(lab)
    c = np.bincount(lab)
    i, j = np.argsort(c)[-2:]
    flux = float(
        np.sum((lab[:-1] == i) & (lab[1:] == j)) - np.sum((lab[:-1] == j) & (lab[1:] == i))
    ) / len(lab)
    T = 4
    Ct = Z[:, :-T] @ Z[:, T:].T / Z.shape[1]
    io = float(np.sum((Ct - Ct.T) ** 2))
    nr = float(Ct[0, 1] - Ct[1, 0])
    p = 10
    Y = np.lib.stride_tricks.sliding_window_view(Z[1], p + 1)
    Xp = np.lib.stride_tricks.sliding_window_view(Z[0], p + 1)
    yv = Y[:, p]
    own = np.column_stack([Y[:, :p], np.ones(len(yv))])
    full = np.column_stack([Y[:, :p], Xp[:, :p], np.ones(len(yv))])
    r1 = yv - own @ np.linalg.lstsq(own, yv, rcond=None)[0]
    r2 = yv - full @ np.linalg.lstsq(full, yv, rcond=None)[0]
    te = float(0.5 * np.log(np.mean(r1**2) / np.mean(r2**2)))
    return dict(EP_kmeans=ep, flux=flux, INSIDEOUT=io, NR12=nr, TE=te)


def uni(x, fs, rev=False):
    n60 = int(60 * fs)
    s60 = x[-n60:] if rev else x[:n60]
    return dict(
        variance=var(x),
        spec_ent=spec_ent(x, fs),
        PE_tiefree=pe(x, True),
        PE_ties=pe(x, False),
        LZ=lz(s60),
        SampEn=sampen(s60),
        MSE2=mse(s60, 2),
        MSE3=mse(s60, 3),
        EP_ordinal=ep_markov(_codes(x, False)),
        Zanin=zanin(x, fs),
        O2=o2(x),
        skew_diff=skew_d(x),
        dir_pred=dirpred(x),
        pastfut_MI=pastfut_mi(x, fs),
    )
