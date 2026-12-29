import sys, glob, json, numpy as np
import fin_core as C, mne
from scipy.signal import detrend, fftconvolve, butter, sosfiltfilt
from scipy.stats import spearmanr, binomtest

D = "results/FIN"
S = {}
fs = 500.0
t = np.arange(int(200 * fs)) / fs
g = np.ones(len(t) // 4, bool)
g[:5000] = 0
g[-5000:] = 0
v = []
for ph in np.linspace(0, 2 * np.pi, 24, endpoint=False):
    x = np.sin(2 * np.pi * 10.03 * t) + 0.4 * np.sin(2 * np.pi * 20.06 * t + ph)
    q = C.AB(x, g, fs, "minimum")["O2"]
    v.append((ph, C.O2(C.filt(x, fs, "zero")[::4], g), q["A"], q["S"], q["Dh"]))
v = np.array(v)
r = v[:, 3] / v[:, 2]
print("R2 phase | zero-phase A S Dh S/A")
[print("  %.2f %+.3f %+.3f %+.3f %+.3f %+.2f" % (*a, b)) for a, b in list(zip(v, r))[::3]]
print(
    "  S/A range",
    r.min().round(2),
    r.max().round(2),
    "| Dh same sign as zero-phase in",
    int(np.sum(np.sign(v[:, 4]) == np.sign(v[:, 1]))),
    "/24; corr %.3f" % np.corrcoef(v[:, 1], v[:, 4])[0, 1],
)
S["R2"] = v.tolist()


def bn(y, an, lo, hi, fs, m=5):
    e = np.round(np.linspace(lo, hi, m + 1) * fs).astype(int)
    return np.stack([y[an[:, None] + np.arange(e[j], e[j + 1])].mean(1) for j in range(m)], 1)


def shape(y, fs):
    nb = sosfiltfilt(butter(3, [7, 13], "band", fs=fs, output="sos"), y)
    up = np.flatnonzero((nb[:-1] < 0) & (nb[1:] >= 0))
    return (nb, up)


out = []
for jf in sorted(glob.glob(D + "/sub-*.json")):
    R = json.load(open(jf))
    s = R["subject"]
    z = np.load(f"{D}/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    X = detrend(z["X"].astype(float), axis=1)
    ch = list(z["ch"])
    fd = fs / 4
    ds = R["ds"]
    amp = (100, 150) if ds == "18" else (150, 200)
    o = np.argsort(z["stim"], kind="stable")
    st = z["stim"].astype(int)[o]
    ty = z["stype"].astype(int)[o]
    rs = z["resp"].astype(int)
    sd = np.round(st / 4).astype(int)
    rd = np.round(rs / 4).astype(int)
    O = dict(g=R["group"], s=s)
    ev = [
        (sd[ty == q], np.arange(int((1.2 if ds == "18" else 1.5) * fd))) for q in np.unique(ty)
    ] + ([(rd, np.arange(int(-0.3 * fd), int(0.8 * fd)))] if len(rd) > 10 else [])
    for c in ("Pz", "Oz"):
        if c not in ch:
            continue
        yn = C.filt(X[ch.index(c)], fs, "zero")
        y = yn[::4]
        g = C.good_mask(y, fd, *amp)
        if g.sum() < 120 * fd:
            continue
        w = y - C.fir_fit(y, g, ev, None)
        u = np.clip((w - w[g].mean()) / w[g].std(), -5, 5)
        q = {}
        for ms in (16, 32, 64):
            k = int(round(ms / 1000 * fd))
            a, b = (u[:-k], u[k:])
            m = g[:-k] & g[k:]
            q[f"Q{ms}"] = float(np.mean((a**3 * b - a * b**3)[m]))
        q["O2"] = C.O2(w, g)
        q["O2neg"] = C.O2(-w, g)
        nb, up = shape(w, fd)
        f = []
        w4 = np.interp(np.arange(0, len(w) - 1, 0.25), np.arange(len(w)), w)
        dn = np.flatnonzero((nb[:-1] >= 0) & (nb[1:] < 0))
        tr = []
        pk = []
        for i in up:
            j = dn[np.searchsorted(dn, i)] if np.searchsorted(dn, i) < len(dn) else None
            if j is None:
                break
            nx = up[np.searchsorted(up, j)] if np.searchsorted(up, j) < len(up) else None
            if nx is None or not g[i : nx + 1].all() or nx - i > fd / 6 or (nx - i < fd / 15):
                continue
            p = 4 * i + int(np.argmax(w4[4 * i : 4 * j + 4]))
            q2 = 4 * j + int(np.argmin(w4[4 * j : 4 * nx + 4]))
            pk.append(p)
            tr.append(q2)
        pk, tr = (np.array(pk), np.array(tr))
        nxt = pk[1:]
        k = (nxt - pk[:-1] < 4 * fd / 6) & (nxt > tr[:-1])
        dec = (tr - pk)[:-1][k]
        ris = (nxt - tr[:-1])[k]
        q["rise"] = float(np.mean(ris / (ris + dec)) - 0.5)
        q["ncyc"] = int(k.sum())
        O[c] = q
        if c == "Pz" and ds == "77":
            iv = np.diff(st) / fs
            jq = np.flatnonzero((iv >= 1.82) & (iv < 3.3))
            rng = np.random.default_rng(20261228 + int(s[4:]))
            bg = np.array([int(st[j] + fs * rng.uniform(1.2, iv[j] - 0.61)) for j in jq])
            gn = np.repeat(g, 4)[: len(yn)]
            gn = np.pad(gn, (0, len(yn) - len(gn)))
            hp = mne.filter.filter_data(yn, fs, 1.0, None, fir_design="firwin")
            F = np.fft.rfft(yn - yn.mean())
            a = rng.uniform(0, 2 * np.pi, len(F))
            sur = np.fft.irfft(np.abs(F) * np.exp(1j * a), len(yn))

            def run(sig, A, T, m=None):
                k = np.array(
                    [
                        gn[q_ : q_ + int(0.6 * fs) + 1].all()
                        and q_ > 0
                        and (q_ + 0.6 * fs + 1 < len(yn))
                        for q_ in A
                    ]
                )
                A, T = (A[k], T[k])
                if m:
                    j = rng.choice(len(A), min(m, len(A)), False)
                    A, T = (A[j], T[j])
                if len(A) < 60:
                    return (None, len(A))
                e, l = (bn(sig, A, 0, 0.15, fs), bn(sig, A, 0.3, 0.6, fs))
                for u_ in np.unique(T):
                    e[T == u_] -= e[T == u_].mean(0)
                    l[T == u_] -= l[T == u_].mean(0)
                return (C.r2cv(e, l, rng.permutation(np.arange(len(A)) % 10)), len(A))

            for nm, sig in (("01", yn), ("1", hp), ("sur", sur)):
                b, m = run(sig, bg, ty[jq])
                if b is None:
                    break
                O[f"R2bg_{nm}"] = b
                O[f"R2st_{nm}"] = float(np.mean([run(sig, st, ty, m)[0] for _ in range(10)]))
        if c == "Pz" and ds == "77" and ("Cz" in ch):
            yc = C.filt(X[ch.index("Cz")], fs, "minimum")[::8]
            gc = C.good_mask(C.filt(X[ch.index("Cz")], fs, "zero")[::4], fd, *amp)[::2][: len(yc)]
            s8 = np.round(st / 8).astype(int)
            try:
                b0, n = C.survival(yc[: len(gc)], gc, s8, ty, fs / 8)
                if n >= 150:
                    O["gain"] = [
                        float(
                            (
                                C.survival(
                                    yc[: len(gc)],
                                    gc,
                                    s8,
                                    ty,
                                    fs / 8,
                                    plant=lambda l, T=T: np.where(
                                        (l >= -T) & (l < 0), 2 * (l + T) / T, 0.0
                                    ),
                                )[0]
                                - b0
                            ).mean()
                        )
                        for T in (0.5, 1, 1.5, 2)
                    ]
            except Exception as ex:
                pass
    out.append(O)
json.dump(out, open("results/FIN_rescue.json", "w"))
p = lambda v: "%+.5f se %.5f p %.3g n %d" % (lambda q: (q["mean"], q["se"], q["p"], q["n"]))(
    C.signflip(v)
)
for g in ("YA", "TD", "ASD SIBLING"):
    print("\n", g)
    for c in ("Pz", "Oz"):
        w = [o[c] for o in out if o["g"] == g and c in o]
        ps = []
        print(" R1 O2+O2(-x) max", max((abs(x["O2"] + x["O2neg"]) for x in w)))
        for k in ("Q16", "Q32", "Q64"):
            q = C.signflip([x[k] for x in w])
            ps.append(q["p"])
            print(" ", c, k, p([x[k] for x in w]))
        a = np.array([x["Q32"] for x in w])
        h = [np.sign(a[i]) == np.sign(np.mean(np.delete(a, i))) for i in range(len(a))]
        b = binomtest(int(sum(h)), len(h), 0.5)
        ci = b.proportion_ci()
        print(
            "  Holm",
            np.round(C.holm(ps), 5),
            "decode Q32 %.2f [%.2f, %.2f] p %.3g" % (np.mean(h), ci.low, ci.high, b.pvalue),
        )
        sr = spearmanr([x["O2"] for x in w], [x["rise"] for x in w])
        print(
            "  R5 rise share - 0.5",
            p([x["rise"] for x in w]),
            "| Spearman with O2 %.2f p %.2g" % sr,
            "| cycles median",
            np.median([x["ncyc"] for x in w]),
        )
    w = [o for o in out if o["g"] == g and "R2bg_sur" in o]
    if w:
        for nm in ("01", "1", "sur"):
            a = np.array([o["R2st_" + nm] for o in w])
            b = np.array([o["R2bg_" + nm] for o in w])
            print(" R3", nm, "stim %.3f bg %.3f diff" % (a.mean(), b.mean()), p(a - b))
        a = np.array([o["R2st_01"] for o in w])
        b = np.array([o["R2st_sur"] for o in w])
        print(" R3 real minus surrogate (stim)", p(a - b))
        print(
            " R4 gain ramps .5 1 1.5 2 s",
            np.mean([o["gain"] for o in out if o["g"] == g and "gain" in o], 0).round(2),
        )
