import json, glob, os, numpy as np, fin_core as C, carr, delay, rest2_run as r2
from scipy.signal import butter, sosfilt, sosfiltfilt, tf2zpk, minimum_phase, fftconvolve, lfilter
from multiprocessing import Pool


def T(a):
    import mne

    mne.set_log_level("ERROR")
    k, x = a
    o = {}
    if k == "task":
        w = [None]
        import types

        cap = {}
        old = delay.curve
        delay.curve = lambda w, g, fd: r2.full(w, g, fd)
        try:
            return delay.task(x)
        finally:
            delay.curve = old
    z = np.load(f"derived/sig/{x[0]}_{x[1]}.npz")
    fd = float(z["fd"])
    O = dict(g=x[1], s=x[0])
    for c, y in zip(("Pz", "Oz"), z["Y"]):
        O[c] = r2.full(y, C.good_mask(y, fd, 100, 150, edge=20.0), fd)
    return O


def sims(seed):
    rng = np.random.default_rng(seed)
    fd = 125.0
    n = int(400 * fd)
    t = np.arange(n) / fd
    o = {}
    pn = lambda: np.fft.irfft(
        np.fft.rfft(rng.standard_normal(n)) / np.maximum(np.fft.rfftfreq(n, 1 / fd), 0.5) ** 0.75, n
    )
    st = lambda x: x / x.std()
    ph = 2 * np.pi * 10 * t + np.cumsum(rng.standard_normal(n)) * 0.12
    env = 1 + 0.6 * st(sosfiltfilt(butter(2, 1, fs=fd, output="sos"), rng.standard_normal(n)))
    env = np.maximum(env, 0.05)
    S = {}
    bg = 0.6 * st(C.filt(pn(), fd, "zero"))
    S["Alpha with harmonic"] = env * (np.cos(ph) + 0.25 * np.cos(2 * ph + np.pi / 2)) + bg
    S["Alpha, reversible"] = env * np.cos(ph) + bg
    shot = np.zeros(n)
    k = rng.random(n) < 0.03
    shot[k] = rng.exponential(1, k.sum())
    sn = lfilter([1], [1, -np.exp(-1 / (fd * 0.04))], shot)
    S["Shot noise"] = C.filt(st(sn), fd, "zero")
    S["Alpha + shot noise"] = env * np.cos(ph) + 0.8 * st(S["Shot noise"])
    be = sosfiltfilt(butter(3, [15, 28], "band", fs=fd, output="sos"), rng.standard_normal(n))
    S["Beta amplitude tied to alpha phase"] = (
        env * np.cos(ph) + 0.35 * st(be) * (1 + 0.9 * np.cos(ph + np.pi / 2)) + bg
    )
    g = np.ones(n, bool)
    g[: int(20 * fd)] = g[-int(20 * fd) :] = False
    for q, w in S.items():
        lo = carr.fir(w, fd, None, 13.0)
        v, k = carr.swap(w, fd)
        gs = g & np.roll(g, k)
        a, b = (C.O2(w, g), C.O2(2 * lo - w, g))
        o[q] = [a, b, (a - b) / 2, (a + b) / 2, C.O2(v, gs), C.O2(lo, g)]
    return o


def butt(seed):
    rng = np.random.default_rng(seed)
    fs = 500.0
    n = int(400 * fs)
    o = {}
    x = np.zeros(n)
    from numpy.fft import rfft, irfft, rfftfreq

    e = rng.standard_normal(n)
    f = rfftfreq(n, 1 / fs)
    nb = irfft(rfft(e) * np.exp(-0.5 * ((f - 10) / 1.5) ** 2), n)
    nb /= nb.std()
    br = irfft(rfft(rng.standard_normal(n)) / np.maximum(f, 0.5), n)
    br /= br.std()
    for nm, y in (("skewed 10 Hz", nb + 0.5 * nb**2), ("skewed 1/f", br + 0.5 * br**2)):
        y = y - y.mean()
        g = np.ones(n // 4, bool)
        g[:2500] = g[-2500:] = False
        F = {
            "minimum-phase FIR 0.1-30": lambda z: C.filt(z, fs, "minimum"),
            "Butterworth order 2 (sosfilt 0.1-30)": lambda z: sosfilt(
                butter(2, [0.1, 30], "band", fs=fs, output="sos"), z
            ),
            "Butterworth order 4 (sosfilt 0.1-30)": lambda z: sosfilt(
                butter(4, [0.1, 30], "band", fs=fs, output="sos"), z
            ),
            "Butterworth order 4, 7-25": lambda z: sosfilt(
                butter(4, [7, 25], "band", fs=fs, output="sos"), z
            ),
        }
        for q, h in F.items():
            A = C.O2(h(y)[::4], g)
            B = C.O2(h(y[::-1].copy())[::4], g)
            o[nm + " | " + q] = [(A + B) / 2, (A - B) / 2]
    return o


if __name__ == "__main__":
    z, p, k = butter(4, [0.1, 30], "band", fs=500, output="zpk")
    print(
        "Butterworth |poles| max %.5f, |zeros| max %.5f (<=1 = minimum phase)"
        % (abs(p).max(), abs(z).max())
    )
    L = [("task", j) for j in sorted(glob.glob("results/FIN/sub-*.json"))] + [
        ("rest", (f"sub-{i:02d}", t)) for i in range(1, 61) for t in ("eyesopen", "eyesclosed")
    ]
    with Pool(2) as P:
        b = P.map(butt, range(20))
        s = P.map(sims, range(20))
        o = P.map(T, L, chunksize=2)
    json.dump(o, open("results/FULL.json", "w"))
    json.dump(s, open("results/SIM_flip.json", "w"))
    json.dump(b, open("results/BUTT.json", "w"))
    for q in b[0]:
        v = np.array([x[q] for x in b])
        print(
            q,
            "S %+.4f t %.0f" % (v[:, 0].mean(), v[:, 0].mean() / (v[:, 0].std(ddof=1) / 20**0.5)),
            "D %+.4f t %.1f" % (v[:, 1].mean(), v[:, 1].mean() / (v[:, 1].std(ddof=1) / 20**0.5)),
        )
    print("\nSIM: OA, flipped, H, E, shifted, low-only")
    for q in s[0]:
        v = np.array([x[q] for x in s])
        print(q, v.mean(0).round(4), "sd", v.std(0).round(4))
