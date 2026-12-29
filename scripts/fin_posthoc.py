import sys, glob, json, numpy as np
import fin_core as C, mne
from scipy.signal import lfilter, detrend, fftconvolve

D = "results/FIN"
fs = 500.0


def bn(y, an, lo, hi, fs, m=5):
    e = np.round(np.linspace(lo, hi, m + 1) * fs).astype(int)
    return np.stack([y[an[:, None] + np.arange(e[j], e[j + 1])].mean(1) for j in range(m)], 1)


print("synthetic Gaussian (reversible): Dt mean (t) for unequal | equal windows")
for ph in (0.97, 0.995, 0.999):
    U, Q = ([], [])
    for i in range(20):
        r = np.random.default_rng(i)
        y = lfilter([1], [1, -ph], r.standard_normal(200000))
        an = r.integers(3000, 190000, 300)
        U.append(C.trial(bn(y, an, 0, 0.15, fs), bn(y, an, 0.3, 0.6, fs), r, 0)["Dt"])
        Q.append(C.trial(bn(y, an, 0, 0.15, fs), bn(y, an, 0.45, 0.6, fs), r, 0)["Dt"])
    f = lambda v: "%+.4f (t %+.1f)" % (np.mean(v), np.mean(v) / (np.std(v, ddof=1) / 20**0.5))
    print(ph, f(U), "|", f(Q))
out = []
H = {}
for jf in sorted(glob.glob(D + "/sub-*.json")):
    R = json.load(open(jf))
    s = R["subject"]
    z = np.load(f"{D}/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    X = detrend(z["X"].astype(float), axis=1)
    ch = list(z["ch"])
    fd = fs / 4
    o = dict(s=s, g=R["group"], ch={})
    amp = (100, 150) if R["ds"] == "18" else (150, 200)
    if fs not in H:
        H[fs] = mne.filter.create_filter(
            np.zeros(100000), fs, 0.1, 13.0, fir_design="firwin", phase="zero"
        )
    for i, c in enumerate(ch):
        yn = C.filt(X[i], fs, "zero")
        g = C.good_mask(yn[::4], fd, *amp)
        if g.sum() < 120 * fd:
            continue
        h = H[fs]
        lp = fftconvolve(X[i], h)[(len(h) - 1) // 2 :][: len(yn)]
        o["ch"][c] = [C.O2(yn[::4], g), C.O2(lp[::4], g)]
        if c == "Pz" and R["status"] == "ok":
            gn = np.repeat(g, 4)[: len(yn)]
            gn = np.pad(gn, (0, len(yn) - len(gn)))
            st = np.sort(z["stim"].astype(int))
            ty = z["stype"].astype(int)[np.argsort(z["stim"], kind="stable")]
            r = np.random.default_rng(20261228 + int(s[4:]))
            W = int(0.6 * fs)

            def run(a, t):
                k = np.array([q > 0 and q + W + 1 < len(yn) and gn[q : q + W + 1].all() for q in a])
                a, t = (a[k], t[k])
                if len(a) < 60:
                    return None
                e, l = (bn(yn, a, 0, 0.15, fs), bn(yn, a, 0.45, 0.6, fs))
                for u in np.unique(t):
                    e[t == u] -= e[t == u].mean(0)
                    l[t == u] -= l[t == u].mean(0)
                return C.trial(e, l, r, 50)

            o["stim"] = run(st, ty)
            if R["ds"] == "77":
                iv = np.diff(st) / fs
                q = np.flatnonzero((iv >= 1.82) & (iv < 3.3))
                o["bg"] = run(
                    np.array([int(st[j] + fs * r.uniform(1.2, iv[j] - 0.61)) for j in q]), ty[q]
                )
    out.append(o)
json.dump(out, open("results/FIN_posthoc.json", "w"), default=float)
p = lambda v: "%+.5f se %.5f p %.3g n %d" % (lambda q: (q["mean"], q["se"], q["p"], q["n"]))(
    C.signflip(v)
)
for g in ("YA", "TD", "ASD SIBLING"):
    w = [o for o in out if o["g"] == g]
    print("\n", g)
    for a in ("stim", "bg"):
        v = [o[a] for o in w if o.get(a)]
        if v:
            print(
                " equal windows",
                a,
                "Dt",
                p([x["Dt"] for x in v]),
                "R2f %.3f" % np.mean([x["R2f"] for x in v]),
            )
    for c in ("Fz", "Cz", "Pz", "Oz"):
        v = np.array([o["ch"][c] for o in w if c in o["ch"]])
        if len(v):
            print(" ", c, "O2 30 Hz", p(v[:, 0]), "| 13 Hz", p(v[:, 1]))
J = {
    g: [
        json.load(open(f"{D}/{o['s']}.json"))["D"]["O2_resid_zero"]
        for o in out
        if o["g"] == g and o.get("stim") is not None or (o["g"] == g and "Pz" in o["ch"])
    ]
    for g in ("YA", "TD", "ASD SIBLING")
}
print(
    "cross-dataset sign:",
    {
        g: (
            np.sign(np.mean(J["TD" if g == "YA" else "YA"])),
            "%d/%d"
            % (
                np.sum(np.sign(J[g]) == np.sign(np.mean(J["TD" if g == "YA" else "YA"]))),
                len(J[g]),
            ),
        )
        for g in J
    },
)
