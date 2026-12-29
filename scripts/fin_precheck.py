import sys, json, numpy as np
import fin_core as C
from scipy.signal import lfilter

fs = 500.0
out = {}


def T(v):
    v = np.asarray(v, float)
    return dict(
        mean=float(v.mean()),
        t=float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))) if v.std() > 1e-13 else 0.0,
    )


def G(n, rng):
    r, th = (0.95, 2 * np.pi * 10 / fs)
    a = lfilter([1], [1, -2 * r * np.cos(th), r * r], rng.standard_normal(n + 5000))[5000:]
    b = lfilter([1], [1, -0.995], rng.standard_normal(n + 5000))[5000:]
    g = a / a.std() + 0.5 * b / b.std()
    return (g - g.mean()) / g.std()


def shot(n, rng):
    k = np.exp(-np.arange(100) / 10.0)
    return lfilter(k, [1], rng.gamma(2.0, 1.0, n + 100) - 2.0)[100:]


N = int(380 * fs)
for o in (2, 5):
    for ph in ("minimum", "zero"):
        v = []
        for i in range(20):
            g = G(N, np.random.default_rng(i))
            x = C.hw5(g + 0.5 * (g * g - 1), fs, o)
            v.append(C.AB(x, C.good_mask(x[::4], 125.0, 1000000000.0, 1000000000.0), fs, ph)["O2"])
        out[f"hw{o}_before|{ph}"] = {q: T([z[q] for z in v]) for q in ("A", "S", "Dh")}
        print(
            f"hw{o} before recording",
            ph,
            {
                q: "%+.5f (t %+.1f)" % tuple(out[f"hw{o}_before|{ph}"][q].values())
                for q in ("A", "S", "Dh")
            },
            flush=True,
        )


def var2(n, rng):
    e = rng.standard_normal((2, n))
    a = lfilter([1], [1, -0.9], e[0])
    d = np.r_[np.zeros(3), a[:-3]]
    b = lfilter([1], [1, -0.6], 0.5 * d + e[1])
    return np.stack([a, b, rng.standard_normal(n)])


for nm in ("Gaussian", "NG_reversible", "shot", "VAR_driven"):
    v = []
    for i in range(20):
        rng = np.random.default_rng(100 + i)
        if nm == "VAR_driven":
            Y = var2(23000, rng)
            tg = 1
        else:
            f = {
                "Gaussian": lambda: G(N, rng),
                "NG_reversible": lambda: (lambda g: g + 0.5 * (g * g - 1))(G(N, rng)),
                "shot": lambda: shot(N, rng),
            }[nm]
            Y = np.stack(
                [C.filt(f(), fs, "zero")[::8] for _ in range(1)]
                + [C.filt(G(N, rng), fs, "zero")[::8]]
            )
            tg = 0
        g = np.ones(Y.shape[1], bool)
        g[:2600] = 0
        g[-2600:] = 0
        v.append(C.dirpred(Y, g, tg))
    out["dirpred|" + nm] = {q: T([z[q] for z in v]) for q in v[0]}
    print(
        "dirpred",
        nm,
        {q: "%+.2e (t %+.1f)" % tuple(out["dirpred|" + nm][q].values()) for q in v[0]},
        flush=True,
    )
ramp = lambda l: np.where((l >= -0.5) & (l < 0), 2 * (l + 0.5) / 0.5, 0.0)
for nm in ("evoked_only", "past_ramp_reset", "true_next_ramp"):
    B = []
    for i in range(20):
        rng = np.random.default_rng(300 + i)
        f = 64.0
        iv = np.round(rng.uniform(1.17, 3.15, 400) * f).astype(int)
        on = np.cumsum(np.r_[300, iv])
        n = on[-1] + 400
        y = 12 * lfilter([1], [1, -0.97], rng.standard_normal(n)) * np.sqrt(1 - 0.97**2)
        t = np.arange(int(1.2 * f)) / f
        er = 10 * np.exp(-(((t - 0.35) / 0.12) ** 2))
        for a, b in zip(on[:-1], on[1:]):
            y[a : a + len(er)] += er
            if nm == "past_ramp_reset":
                s = np.arange(int(0.6 * f), b - a)
                y[a + s] += 3 * (s / f - 0.6)
            if nm == "true_next_ramp":
                s = np.arange(b - a)
                y[a + s] += ramp((s - (b - a)) / f)
        b_, k = C.survival(y, np.ones(n, bool), on, np.zeros(len(on), int), f)
        B.append(b_.mean())
    out["survival|" + nm] = T(B)
    print(
        "survival",
        nm,
        "%+.3f uV (t %+.1f)" % tuple(out["survival|" + nm].values()),
        "per-subject sd %.2f" % np.std(B),
        flush=True,
    )
v = []
for i in range(20):
    rng = np.random.default_rng(500 + i)
    y = G(N, rng)
    an = rng.integers(3000, N - 3000, 300)
    bins = lambda a, b, k: np.stack(
        [
            y[
                an[:, None]
                + np.arange(
                    int(a * fs + j * (b - a) * fs / k), int(a * fs + (j + 1) * (b - a) * fs / k)
                )
            ].mean(1)
            for j in range(k)
        ],
        1,
    )
    v.append(C.trial(bins(0, 0.15, 5), bins(0.3, 0.6, 5), rng, 20))
out["trial|stationary_unequal_windows"] = {q: T([z[q] for z in v]) for q in v[0]}
print(
    "trial, stationary Gaussian",
    {
        q: "%+.4f (t %+.1f)" % tuple(out["trial|stationary_unequal_windows"][q].values())
        for q in v[0]
    },
)
json.dump(out, open("results/FIN_precheck.json", "w"), indent=1)
