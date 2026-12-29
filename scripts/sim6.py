import json, numpy as np, fin_core as C, carr
from v6a import nb
from scipy.signal import butter, sosfiltfilt
from multiprocessing import Pool

fd = 125.0
n = int(400 * fd)
t = np.arange(n) / fd


def one(seed):
    rng = np.random.default_rng(seed)
    st = lambda x: x / x.std()
    pn = np.fft.irfft(
        np.fft.rfft(rng.standard_normal(n)) / np.maximum(np.fft.rfftfreq(n, 1 / fd), 0.5) ** 0.75, n
    )
    bg = 0.6 * st(C.filt(pn, fd, "zero"))
    env = np.maximum(
        1 + 0.6 * st(sosfiltfilt(butter(2, 1, fs=fd, output="sos"), rng.standard_normal(n))), 0.05
    )
    ph = 2 * np.pi * 10 * t + np.cumsum(rng.standard_normal(n)) * 0.12
    tau = np.arange(-20, 21) / fd
    ker = np.exp(-((tau / 0.06) ** 2) / 2) * (
        np.cos(2 * np.pi * 10 * tau) + 0.35 * np.cos(4 * np.pi * 10 * tau + np.pi / 2)
    )
    tr = np.convolve((rng.random(n) < 0.01) * rng.exponential(1, n), ker, "same")
    S = {
        "Alpha with a harmonic": env * (np.cos(ph) + 0.25 * np.cos(2 * ph + np.pi / 2)) + bg,
        "Asymmetric alpha bursts on reversible alpha": env * np.cos(ph) + st(tr) + bg,
    }
    g = np.ones(n, bool)
    g[:2500] = g[-2500:] = False
    o = {}
    for nm, w in S.items():
        lo = carr.fir(w, fd, None, 13.0)
        hi = w - lo
        N = n + 250
        HF = np.fft.rfft(hi, N)
        fr = np.fft.rfftfreq(N, 1 / fd)
        dl = lambda m: np.fft.irfft(HF * np.exp(-2j * np.pi * fr * m / 20), N)[:n]
        b = nb(w, fd, 20.0)
        r = hi - b
        o[nm] = (
            [C.O2(w, g), C.O2(lo - hi, g)]
            + [C.O2(lo + dl(m), g) for m in (0.5, 1, 2, 3, 4)]
            + [
                C.O2(w - b + np.roll(b, 125), g),
                C.O2(w - r + np.roll(r, 125), g),
                C.O2(lo + np.roll(hi, 125), g),
                C.O2(lo, g),
            ]
        )
        u = nb(w, fd, 25.0)
        e = nb(w, fd, 15.0)
        o[nm] += [C.O2(w - 2 * b, g), C.O2(w - 2 * u, g), C.O2(w - 2 * e, g)]
    return o


if __name__ == "__main__":
    s = [one(i) for i in range(20)]
    json.dump(s, open("results/SIM6.json", "w"))
    print("OA inv .5 1 2 3 4 d2f dother dall low | i2f iup idn")
    for q in s[0]:
        print(q, (100 * np.mean([x[q] for x in s], 0)).round(1))
