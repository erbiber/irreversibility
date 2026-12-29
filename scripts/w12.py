import sys
from rv10 import *
from v6a import epm
from scipy.signal import hilbert


def width(w, g, fd, f0):
    n = int(2 * fd)
    h = np.hanning(n)
    st = [i for i in range(0, len(w) - n, n // 2) if g[i : i + n].all()]
    nf = n * 16
    P = np.mean(
        [abs(np.fft.rfft((w[i : i + n] - w[i : i + n].mean()) * h, nf)) ** 2 for i in st], 0
    )
    f = np.fft.rfftfreq(nf, 1 / fd)
    k = (f >= 3) & (f <= 30)
    c = np.polyfit(np.log(f[k]), np.log(P[k]), 1)
    R = P - np.exp(np.polyval(c, np.log(np.maximum(f, 0.1))))
    i0 = np.argmin(abs(f - f0))
    s = int(1 / f[1])
    i0 = i0 - s + np.argmax(R[i0 - s : i0 + s])
    a = b = i0
    while R[a] > R[i0] / 2 and a > 0:
        a -= 1
    while R[b] > R[i0] / 2:
        b += 1
    return (b - a) * f[1]


def go2(p):
    if p.endswith(".npz"):
        d, s, t = os.path.basename(p)[:-4].split("_")
        z = np.load(p)
        X = dict(zip(z["ch"], z["X"].astype(float)))
        fs = float(z["fs"])
        if any((c not in X for c in ("Oz", "TP9", "TP10"))):
            return None
        y = fl(detrend(X["Oz"] - (X["TP9"] + X["TP10"]) / 2), fs, 30.0)[:: int(fs / 125)]
        g = C.good_mask(y, 125.0, 100, 150, edge=20.0)
        fd = 125.0
        k = d + t.lower()[4:]
        if g.sum() < 90 * 125:
            return None
    else:
        J = json.load(open(p))
        s = J["subject"]
        z = np.load(f"results/FIN/{s}.npz", allow_pickle=True)
        fs = float(z["fs"])
        fd = fs / 4
        ch = list(z["ch"])
        k = J["group"]
        if "Oz" not in ch:
            return None
        y = C.filt(detrend(z["X"][ch.index("Oz")].astype(float)), fs, "zero")[::4]
        g = C.good_mask(y, fd, *((100, 150) if J["ds"] == "18" else (150, 200)))
        if g.sum() < 120 * fd:
            return None
    f = carr.bisp(y, g, fd)["f"]
    return (
        k,
        width(y, g, fd, f),
        (C.O2(y, g), C.O2(y - 2 * nb(y, fd, 2 * f), g), C.O2(y - 2 * nb(y, fd, f, 2.0), g)),
    )


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    for r in (0.985, 0.98, 0.97, 0.95):
        W = []
        for _ in range(10):
            x = lfilter(
                [1], [1, -2 * r * np.cos(2 * np.pi * 10 / 125), r**2], rng.standard_normal(50000)
            )
            x /= x.std()
            h = hilbert(x)
            y = fl(
                x - 0.25 * np.imag(h**2) / abs(h).mean() + 0.1 * rng.standard_normal(50000),
                125.0,
                30.0,
            )
            W.append(width(y, np.ones(50000, bool), 125.0, 10.0))
        print("sim", r, round(np.mean(W), 2))
        json.dump(
            {
                **(
                    json.load(open("results/W12_sim.json"))
                    if os.path.exists("results/W12_sim.json")
                    else {}
                ),
                str(r): float(np.mean(W)),
            },
            open("results/W12_sim.json", "w"),
        )
    for n in (30000, 300000, 3000000):
        v = []
        for _ in range(100 if n < 1000000.0 else 20):
            x = lfilter(
                [1], [1, -2 * 0.95 * np.cos(2 * np.pi * 10 / 125), 0.9025], rng.standard_normal(n)
            )
            v.append(epm(x, np.ones(n, bool))[:2])
        v = np.array(v) * 1000.0
        print(
            "EP",
            n,
            "corr",
            v[:, 0].mean().round(4),
            v[:, 0].std().round(4),
            "uncorr",
            v[:, 1].mean().round(2),
            v[:, 1].std().round(2),
        )
    L = sorted(glob.glob("results/FIN/sub-*.json")) + sorted(glob.glob("derived/v5/*.npz"))
    with Pool(2) as P:
        o = [x for x in P.imap(go2, L, chunksize=4) if x]
    json.dump(o, open("results/W12.json", "w"), default=float)
    from scipy.stats import spearmanr

    for k in sorted({x[0] for x in o}):
        q = [x for x in o if x[0] == k]
        w = np.array([x[1] for x in q])
        a = 100 * np.array([x[2] for x in q])
        print(
            k,
            len(q),
            "width median",
            np.median(w).round(2),
            np.percentile(w, [25, 75]).round(2),
            "means",
            a.mean(0).round(2),
        )
