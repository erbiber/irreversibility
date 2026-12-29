import json, numpy as np, fin_core as C, carr
from scipy.signal import butter, sosfiltfilt, lfilter
from multiprocessing import Pool

fd = 125.0
n = int(400 * fd)
t = np.arange(n) / fd
K = 125


def one(seed):
    rng = np.random.default_rng(seed)
    st = lambda x: x / x.std()
    pn = lambda: np.fft.irfft(
        np.fft.rfft(rng.standard_normal(n)) / np.maximum(np.fft.rfftfreq(n, 1 / fd), 0.5) ** 0.75, n
    )
    ev = lambda: np.maximum(
        1 + 0.6 * st(sosfiltfilt(butter(2, 1, fs=fd, output="sos"), rng.standard_normal(n))), 0.05
    )
    ph = 2 * np.pi * 10 * t + np.cumsum(rng.standard_normal(n)) * 0.12
    env = ev()
    bg = 0.6 * st(C.filt(pn(), fd, "zero"))
    S = {}
    S["Alpha with a harmonic"] = env * (np.cos(ph) + 0.25 * np.cos(2 * ph + np.pi / 2)) + bg
    d = np.zeros(n)
    e = rng.standard_normal(n) * 0.12
    for i in range(1, n):
        d[i] = d[i - 1] - 0.08 * np.sin(d[i - 1]) + e[i]
    S["Alpha and a separate 1:2-locked beta"] = (
        env * np.cos(ph) + 0.35 * ev() * np.cos(2 * ph + np.pi / 2 + d) + bg
    )
    k = (rng.random(n) < 0.04) * rng.exponential(1, n)

    def res(f0, tau):
        r = np.exp(-1 / (fd * tau))
        w = 2 * np.pi * f0 / fd
        return st(lfilter([1], [1, -2 * r * np.cos(w), r * r], k))

    S["Two resonators, common input"] = res(10, 0.15) + 0.45 * res(20, 0.1) + bg
    S["Alpha, reversible"] = env * np.cos(ph) + bg
    ph2 = 2 * np.pi * 21.3 * t + np.cumsum(rng.standard_normal(n)) * 0.12
    S["Alpha and independent beta"] = env * np.cos(ph) + 0.35 * ev() * np.cos(ph2) + bg
    q = (rng.random(n) < 0.03) * rng.exponential(1, n)
    sn = st(C.filt(st(lfilter([1], [1, -np.exp(-1 / (fd * 0.04))], q)), fd, "zero"))
    S["Shot noise"] = sn
    S["Alpha and shot noise"] = env * np.cos(ph) + 0.8 * sn
    be = sosfiltfilt(butter(3, [15, 28], "band", fs=fd, output="sos"), rng.standard_normal(n))
    S["Beta amplitude tied to alpha phase"] = (
        env * np.cos(ph) + 0.35 * st(be) * (1 + 0.9 * np.cos(ph + np.pi / 2)) + bg
    )
    g = np.ones(n, bool)
    g[:2500] = g[-2500:] = False
    o = {}
    for nm, w in S.items():
        lo = carr.fir(w, fd, None, 13.0)
        hi = w - lo
        a = C.O2(w, g)
        b = C.O2(lo - hi, g)
        h2 = carr.fir(hi, fd, 17.5, 22.5)
        r = hi - h2
        ro = lambda x, k: np.roll(x, k)
        N = n + 250
        HF = np.fft.rfft(hi, N)
        fr = np.fft.rfftfreq(N, 1 / fd)
        dl = lambda m: np.fft.irfft(HF * np.exp(-2j * np.pi * fr * m / 20), N)[:n]
        o[nm] = [
            a,
            (a - b) / 2,
            (a + b) / 2,
            C.O2(lo + dl(0.5), g),
            C.O2(lo + dl(1.0), g),
            C.O2(w - h2 + ro(h2, K), g),
            C.O2(w - r + ro(r, K), g),
            C.O2(lo + ro(hi, K), g),
            C.O2(lo, g),
        ]
    return o


if __name__ == "__main__":
    with Pool(2) as p:
        s = p.map(one, range(20))
    json.dump(s, open("results/SIM5.json", "w"))
    print("OA H E half full harm rest all low")
    for q in s[0]:
        print("%-40s" % q, (100 * np.mean([x[q] for x in s], 0)).round(1))
