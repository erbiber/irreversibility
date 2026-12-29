import glob, json, os, sys, numpy as np, mne, fin_core as C
from scipy.signal import detrend
from multiprocessing import Pool

E = np.linspace(0, 0.15, 6)
L = np.linspace(0.3, 0.6, 6)


def ends(e, fd):
    return np.round(e * fd).astype(int)


def bins(cs, on, e, fd):
    k = ends(e, fd)
    return np.stack([(cs[on + k[i + 1]] - cs[on + k[i]]) / (k[i + 1] - k[i]) for i in range(5)], 1)


def valid(on, g, fd):
    m = int(np.ceil(0.6 * fd)) + 1
    cb = np.r_[0, np.cumsum(~g)]
    ok = (on >= 0) & (on + m < len(g))
    o = np.where(ok, on, 0)
    return ok & (cb[np.minimum(o + m, len(g))] - cb[o] == 0)


def r2(w, on, ty, fd, rng):
    cs = np.r_[0, np.cumsum(w - w.mean())]
    a, b = (bins(cs, on, E, fd), bins(cs, on, L, fd))
    for u in np.unique(ty):
        k = ty == u
        a[k] -= a[k].mean(0)
        b[k] -= b[k].mean(0)
    return C.r2cv(a, b, rng.permutation(np.arange(len(on)) % 10))


def copy(w, rng):
    F = np.fft.rfft(w - w.mean())
    p = np.exp(1j * rng.uniform(0, 2 * np.pi, len(F)))
    p[0] = 1
    return np.fft.irfft(np.abs(F) * p, len(w))


def hp1(w, fd):
    return mne.filter.filter_data(
        w.astype(float), fd, 1.0, None, fir_design="firwin", phase="zero", verbose="ERROR"
    )


def pick(on, ty, m, rng):
    if len(on) <= m:
        return (on, ty)
    j = np.sort(rng.choice(len(on), m, False))
    return (on[j], ty[j])


def analyse(w, g, on, ty, fd, rng, bg=None, nd=20, shift=True):
    k = valid(on, g, fd)
    on0, ty0 = (on, ty)
    on, ty = (on[k], ty[k])
    if len(on) < 60:
        return None
    h = hp1(w, fd)
    S = {"01": w, "1": h}
    o = dict(n=len(on))
    sh = []
    n = len(w)
    if shift:
        for _ in range(200):
            s = (on0 + int(rng.uniform(5 * fd, n - 5 * fd))) % n
            q = valid(s, g, fd)
            if q.sum() >= 60:
                sh.append((s[q], ty0[q]))
            if len(sh) == nd:
                break
        if len(sh) < nd:
            return None
        m = min(len(on), min((len(s[0]) for s in sh)))
    else:
        m = len(on)
    if bg is not None:
        q = valid(bg[0], g, fd)
        B = (bg[0][q], bg[1][q])
        mb = min(len(B[0]), len(on))
    o["m"] = m
    ix = np.arange(n)
    wi = np.interp(ix, ix[g], w[g])
    CP = [copy(wi, rng) for _ in range(nd)]
    CH = [hp1(c, fd) for c in CP]
    CW = [copy(w, rng) for _ in range(nd)]
    for f in ("01", "1"):
        T = S[f]
        W = CP if f == "01" else CH
        o["s_" + f] = float(np.mean([r2(T, *pick(on, ty, m, rng), fd, rng) for _ in range(nd)]))
        o["c_" + f] = float(np.mean([r2(c, *pick(on, ty, m, rng), fd, rng) for c in W]))
        if f == "01":
            o["cw_01"] = float(np.mean([r2(c, *pick(on, ty, m, rng), fd, rng) for c in CW]))
        if shift:
            o["d_" + f] = float(np.mean([r2(T, *pick(*s, m, rng), fd, rng) for s in sh]))
        if bg is not None and mb >= 60:
            o["nb"] = mb
            o["b_" + f] = float(np.mean([r2(T, *pick(*B, mb, rng), fd, rng) for _ in range(nd)]))
            o["sb_" + f] = float(
                np.mean([r2(T, *pick(on, ty, mb, rng), fd, rng) for _ in range(nd)])
            )
    return o


def plant(w, on, fd, rng, sd=5e-06 * 1000000.0):
    t = np.arange(int(0.6 * fd) + 1) / fd
    k = np.sin(np.pi * t / 0.6)
    v = w.copy()
    for q, a in zip(on, rng.standard_normal(len(on)) * sd):
        e = min(len(v), q + len(k))
        if q >= 0:
            v[q:e] += a * k[: e - q]
    return v


def task(j, pl=False):
    J = json.load(open(j))
    s = J["subject"]
    if J["group"] not in ("YA", "TD", "ASD SIBLING") or not os.path.exists(f"results/FIN/{s}.npz"):
        return None
    z = np.load(f"results/FIN/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    fd = fs / 4
    ch = list(z["ch"])
    amp = (100, 150) if J["ds"] == "18" else (150, 200)
    st = np.round(z["stim"] / 4).astype(int)
    rs = np.round(z["resp"] / 4).astype(int)
    ty = z["stype"]
    O = dict(k="task", g=J["group"], s=s)
    for ci, c in enumerate(("Pz", "Oz")):
        if c not in ch:
            continue
        rng = np.random.default_rng([20261229, int(s[4:]), ci])
        y = C.filt(detrend(z["X"][ch.index(c)].astype(float)), fs, "zero")[::4]
        g = C.good_mask(y, fd, *amp)
        if g.sum() < 120 * fd:
            continue
        lg = np.arange(0, int((1.2 if J["ds"] == "18" else 1.5) * fd))
        ev = [(st[ty == q], lg) for q in np.unique(ty)]
        if len(rs) > 10:
            ev.append((rs, np.arange(int(-0.3 * fd), int(0.8 * fd))))
        w = y - C.fir_fit(y, g, ev, None)
        bg = None
        if J["ds"] == "77":
            iv = np.diff(st) / fd
            q = np.flatnonzero((iv >= 1.82) & (iv < 3.3))
            bg = (np.array([int(st[i] + fd * rng.uniform(1.2, iv[i] - 0.61)) for i in q]), ty[q])
        if pl:
            w = plant(w, st, fd, rng)
        O[c] = analyse(w, g, st, ty, fd, rng, bg)
    return O


def rest(p):
    z = np.load(p)
    d, s, t = os.path.basename(p)[:-4].split("_")
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    O = dict(k="rest", d=d, s=s, t="open" if "open" in t.lower() else "closed")
    fd = 125.0
    if any((c not in X for c in ("TP9", "TP10"))):
        return None
    from v5a import fl

    for ci, c in enumerate(("Pz", "Oz")):
        if c not in X:
            continue
        rng = np.random.default_rng(
            [20261229, int("".join((q for q in s if q.isdigit()))), ci, O["t"] == "open", d == "R2"]
        )
        y = fl(detrend(X[c] - (X["TP9"] + X["TP10"]) / 2), fs, 30.0)[:: int(fs / 125)]
        g = C.good_mask(y, fd, 100, 150, edge=20.0)
        if g.sum() < 90 * fd:
            continue
        on = np.arange(int(rng.uniform(0, 1.53 * fd)), len(y), int(round(1.53 * fd)))
        O[c] = analyse(y, g, on, np.zeros(len(on)), fd, rng, shift=False)
    return O


def plt(j):
    return task(j, True)


if __name__ == "__main__":
    T = sorted(glob.glob("results/FIN/sub-*.json"))
    A = [t for t in T if json.load(open(t))["group"] == "YA"]
    with Pool(2) as P:
        r = [x for x in P.imap(task, T, chunksize=2) if x]
        json.dump(r, open("results/CLO_task.json", "w"), default=float)
        print("task", len(r), flush=True)
        q = [x for x in P.imap(plt, A, chunksize=2) if x]
        json.dump(q, open("results/CLO_plant.json", "w"), default=float)
        print("plant", len(q), flush=True)
        e = [x for x in P.imap(rest, sorted(glob.glob("derived/v5/*.npz")), chunksize=2) if x]
        json.dump(e, open("results/CLO_rest.json", "w"), default=float)
        print("rest", len(e), flush=True)
