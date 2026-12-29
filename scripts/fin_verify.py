import glob, json, numpy as np, mne, pandas as pd
from scipy.signal import oaconvolve
from scipy.interpolate import CubicSpline
import statsmodels.api as sm

mne.set_log_level("ERROR")
D = "results/FIN"
H = {}


def F(x, fs, ph):
    if (fs, ph) not in H:
        H[fs, ph] = mne.filter.create_filter(
            np.zeros(60000), fs, 0.1, 30.0, fir_design="firwin", phase=ph
        )
    h = H[fs, ph]
    y = oaconvolve(x, h, "full")
    s = 0 if ph == "minimum" else len(h) // 2
    return y[s : s + len(x)]


def mask(y, fd, amp, ptp):
    h = round(0.5 * fd)
    s = pd.Series(np.pad(y, h, mode="symmetric"))
    r = (s.rolling(2 * h + 1, center=True).max() - s.rolling(2 * h + 1, center=True).min()).values[
        h : h + len(y)
    ]
    g = (np.abs(y) <= amp) & (r <= ptp)
    g[: int(40 * fd)] = False
    g[-int(40 * fd) :] = False
    return g


def rise(y, g):
    u = d = n = 0
    for a, b, c in zip(np.flatnonzero(g[:-2] & g[1:-1] & g[2:]), range(10**9), range(10**9)):
        pass
    i = np.flatnonzero(g[:-2] & g[1:-1] & g[2:])
    s1, s2 = (np.sign(y[i + 1] - y[i]), np.sign(y[i + 2] - y[i + 1]))
    return (np.count_nonzero(s1 + s2 == 2) - np.count_nonzero(s1 + s2 == -2)) / len(i)


rows = []
fs_ = sorted(glob.glob(D + "/sub-*.json"))
R = {f[-12:-5].strip("/"): json.load(open(f)) for f in fs_}
R = {r["subject"]: r for r in R.values()}
A = [s for s in R if R[s]["status"] == "ok" and R[s]["ds"] == "18"][:6] + [
    s for s in R if R[s]["status"] == "ok" and R[s]["group"] == "TD"
][:6]
for s in A:
    r = R[s]
    z = np.load(f"{D}/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    i = list(z["ch"]).index("Pz")
    x = z["X"][i].astype(float)
    t = np.arange(len(x))
    x = x - np.polyval(np.polyfit(t - t.mean(), x, 1), t - t.mean())
    ds = r["ds"]
    fd = fs / 4
    y = F(x, fs, "zero")[::4]
    g = mask(y, fd, *((100, 150) if ds == "18" else (150, 200)))
    n = len(y)
    st, ty, rs = (
        np.round(z["stim"] / 4).astype(int),
        z["stype"].astype(int),
        np.round(z["resp"] / 4).astype(int),
    )
    o = np.argsort(st, kind="stable")
    st, ty = (st[o], ty[o])
    ev = [(st[ty == q], range(int((1.2 if ds == "18" else 1.5) * fd))) for q in sorted(set(ty))] + [
        (rs, range(int(-0.3 * fd), int(0.8 * fd)))
    ]
    cols = []
    for on, L in ev:
        e = np.zeros(n)
        np.add.at(e, on[on < n], 1)
        for l in L:
            c = np.zeros(n)
            (
                c.__setitem__(slice(l, None), e[: n - l])
                if l > 0
                else (
                    c.__setitem__(slice(0, n + l), e[-l:])
                    if l < 0
                    else c.__setitem__(slice(None), e)
                )
            )
            cols.append(c)
    M = np.stack(cols, 1)
    K = M[g]
    mu = K.mean(0)
    lam = 0.1 * sum((len(e[0]) for e in ev))
    Kc = K - mu
    beta = np.linalg.solve(Kc.T @ Kc + lam * np.eye(len(mu)), Kc.T @ (y[g] - y[g].mean()))
    p = M @ beta
    tt = np.arange(n) * 4
    pp = CubicSpline(tt, p, bc_type="not-a-knot")(np.arange(len(x)))
    pp[np.arange(len(x)) > tt[-1]] = 0
    res = x - pp
    a = rise(F(res, fs, "minimum")[::4], g)
    b = -rise(F(res[::-1].copy(), fs, "minimum")[::-1][::4], g)
    q = r["C2_Pz"]["resid|minimum"]["O2"]
    L = round(0.5 * fd)
    J = []
    for k in st:
        if k - L >= 0 and k + L < n and g[k - L : k + L + 1].all():
            J.append(y[k - L : k + L + 1])
    m = np.mean(J, 0)
    m = m - m.mean()
    j = np.mean(m[L + 1 :] ** 2) - np.mean(m[:L] ** 2)
    row = dict(
        s=s, dA=abs(a - q["A"]), dDh=abs((a - b) / 2 - q["Dh"]), dJ=abs(j - r["D"]["J"]) / abs(j)
    )
    if ds == "77" and "F_Cz" in r and r["F_Cz"]["n_iv"]:
        i = list(z["ch"]).index("Cz")
        xc = z["X"][i].astype(float)
        xc = xc - np.polyval(np.polyfit(t - t.mean(), xc, 1), t - t.mean())
        gc = mask(F(xc, fs, "zero")[::4], fd, 150, 200)[::2]
        yc = F(xc, fs, "minimum")[::8]
        f8 = fs / 8
        s8 = np.round(np.sort(z["stim"]) / 8).astype(int)
        rec = []
        for e in range(len(s8) - 1):
            a0, b0 = (s8[e], s8[e + 1])
            if b0 - a0 > 3.3 * f8 or b0 > len(yc) or (not gc[a0:b0].all()):
                continue
            ba = yc[a0 + round(0.47 * f8) : a0 + round(0.67 * f8)].mean()
            for u in range(round(0.67 * f8), b0 - a0):
                tl = (u - (b0 - a0)) / f8
                rec.append(
                    (
                        yc[a0 + u] - ba,
                        f"{ty[e]}_{u}",
                        int(np.floor((tl + 0.5) * 10 + 1e-08)) if tl >= -0.5 - 1e-09 else -1,
                    )
                )
        d = pd.DataFrame(rec, columns=["y", "c", "l"])
        X = pd.concat(
            [pd.get_dummies(d.c, dtype=float)]
            + [(d.l == q).astype(float).rename(f"b{q}") for q in range(5)],
            axis=1,
        )
        fit = sm.OLS(d.y, X).fit()
        row["dF"] = float(
            np.max(
                np.abs(fit.params[[f"b{q}" for q in range(5)]].values - np.array(r["F_Cz"]["b"]))
            )
        )
    rows.append(row)
    print({k: v if isinstance(v, str) else "%.1e" % v for k, v in row.items()}, flush=True)
d = pd.DataFrame(rows)
print("MAX", d.drop(columns="s").max().to_dict())
