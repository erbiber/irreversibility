import json, glob, numpy as np, mne
from multiprocessing import Pool


def cvr2(X, Y, k, rng):
    n = len(X)
    idx = rng.permutation(n)
    P = np.zeros_like(Y)
    for f in range(k):
        te = idx[f::k]
        tr = np.setdiff1d(idx, te)
        D = np.c_[np.ones(len(tr)), X[tr]]
        P[te] = np.c_[np.ones(len(te)), X[te]] @ np.linalg.lstsq(D, Y[tr], rcond=None)[0]
    return np.mean(
        [
            1 - np.sum((Y[:, j] - P[:, j]) ** 2) / np.sum((Y[:, j] - Y[:, j].mean()) ** 2)
            for j in range(Y.shape[1])
        ]
    )


def go(s):
    z = np.load(f"results/FIN/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    x = z["X"][list(z["ch"]).index("Pz")].astype(float)
    t = np.arange(len(x))
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    y = mne.filter.filter_data(x, fs, 0.1, 30.0, verbose="ERROR")
    st = z["stim"].astype(int)
    ty = z["stype"].astype(int)
    rs = z["resp"].astype(int)
    n = len(y)
    rng = np.random.default_rng(int(s[4:]) + 7)
    h = int(0.5 * fs)
    from scipy.ndimage import maximum_filter1d as M, minimum_filter1d as m

    g = (abs(y) <= 100) & (M(y, 2 * h + 1) - m(y, 2 * h + 1) <= 150)
    g[: int(40 * fs)] = False
    g[-int(40 * fs) :] = False
    ev = [(st[ty == u], 0, int(1.2 * fs)) for u in np.unique(ty)] + (
        [(rs, int(-0.3 * fs), int(0.8 * fs))] if len(rs) > 10 else []
    )
    K = [np.zeros(b - a) for _, a, b in ev]
    fit = lambda: sum_(ev, K, n)
    r = y - y[g].mean()
    for it in range(25):
        for q, (on, a, b) in enumerate(ev):
            o = on[(on + a >= 0) & (on + b <= n)]
            ix = o[:, None] + np.arange(a, b)[None]
            G = g[ix]
            r_ = r[ix]
            d = (r_ * G).sum(0) / np.maximum(G.sum(0), 1)
            K[q] += d
            np.subtract.at(r, ix, np.broadcast_to(d, ix.shape))
    w2 = mne.filter.filter_data(r, fs, 1.0, None, verbose="ERROR")
    L = int(0.6 * fs) + 1
    e = np.round(np.linspace(0, 0.15, 6) * fs).astype(int)
    l = np.round(np.linspace(0.3, 0.6, 6) * fs).astype(int)

    def R(w, on, t_):
        k = np.array([o >= 0 and o + L < n and g[o : o + L].all() for o in on])
        on, t_ = (on[k], t_[k])
        if len(on) < 60:
            return None
        X = np.array([[w[o + e[i] : o + e[i + 1]].mean() for i in range(5)] for o in on])
        Y = np.array([[w[o + l[i] : o + l[i + 1]].mean() for i in range(5)] for o in on])
        for u in np.unique(t_):
            X[t_ == u] -= X[t_ == u].mean(0)
            Y[t_ == u] -= Y[t_ == u].mean(0)
        return np.mean([cvr2(X, Y, 10, rng) for _ in range(5)])

    sh = [R(r, (st + int(rng.uniform(5 * fs, n - 5 * fs))) % n, ty) for _ in range(12)]
    sh = [v for v in sh if v is not None]
    i = np.arange(n)
    wi = np.interp(i, i[g], r[g])
    C = []
    for _ in range(6):
        F = np.fft.rfft(wi - wi.mean())
        C.append(R(np.fft.irfft(abs(F) * np.exp(2j * np.pi * rng.random(len(F))), n), st, ty))
    return (s, R(r, st, ty), R(w2, st, ty), np.mean(sh), np.mean(C))


if __name__ == "__main__":
    S = [
        json.load(open(f))["subject"]
        for f in sorted(glob.glob("results/FIN/sub-*.json"))
        if json.load(open(f))["group"] == "YA"
    ]
    with Pool(2) as P:
        o = P.map(go, S, chunksize=2)
    a = np.array([v[1:] for v in o], float)
    T = {x["s"]: x["Pz"] for x in json.load(open("results/CLO_task.json")) if x["g"] == "YA"}
    b = np.array([[T[v[0]][k] for k in ("s_01", "s_1", "d_01", "c_01")] for v in o])
    print("second code", a.mean(0).round(3))
    print("main code", b.mean(0).round(3))
    print("r", [np.corrcoef(a[:, j], b[:, j])[0, 1].round(3) for j in range(4)])
    print("s-d", (a[:, 0] - a[:, 2]).mean().round(4), "s-c", (a[:, 0] - a[:, 3]).mean().round(4))
