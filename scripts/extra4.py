import json, glob, numpy as np, fin_core as C, carr
from scipy.stats import binomtest
from scipy.signal import butter, sosfilt, detrend, minimum_phase
from multiprocessing import Pool


def ds(i):
    jf = sorted(glob.glob("results/FIN/sub-*.json"))[i]
    R = json.load(open(jf))
    if R["ds"] != "18":
        return None
    z = np.load(jf.replace(".json", ".npz"), allow_pickle=True)
    fs = float(z["fs"])
    ch = list(z["ch"])
    if "Pz" not in ch:
        return None
    x = detrend(z["X"].astype(float)[ch.index("Pz")])
    y = C.filt(x, fs, "zero")[::4]
    g = C.good_mask(y, fs / 4, 100, 150)
    if g.sum() < 120 * fs / 4:
        return None
    n = len(x) - (len(x) - 1) % 4
    x = x[:n]
    g = g[: len(x[::4])]
    rng = np.random.default_rng(i)
    A = np.abs(np.fft.rfft(x))
    so = np.sort(x)
    s = rng.permutation(x)
    for _ in range(30):
        S = np.fft.rfft(s)
        s = np.fft.irfft(A * np.exp(1j * np.angle(S)), n)
        s = so[np.argsort(np.argsort(s))]
    o = []
    for q in (x, s):
        a = C.O2(C.filt(q, fs, "minimum")[::4], g)
        b = C.O2(C.filt(q[::-1].copy(), fs, "minimum")[::4], g[::-1])
        o += [(a + b) / 2, (a - b) / 2]
    return o


def wave():
    fs = 500.0
    t = np.arange(int(20 * fs)) / fs
    TH = np.linspace(0, 2 * np.pi, 25)[:-1]
    F = {
        "minimum-phase FIR 0.1-30": lambda z: C.filt(z, fs, "minimum"),
        "Butterworth 4, 0.1-30": lambda z: sosfilt(
            butter(4, [0.1, 30], "band", fs=fs, output="sos"), z
        ),
        "Butterworth 4, 7-25": lambda z: sosfilt(
            butter(4, [7, 25], "band", fs=fs, output="sos"), z
        ),
    }
    from scipy.signal import freqz, sosfreqz

    g = np.zeros(len(t[::4]), bool)
    g[1000:1500] = True
    for k, h in F.items():
        D, Z = ([], [])
        for th in TH:
            x = np.cos(2 * np.pi * 10 * t + 0.37) + 0.4 * np.cos(4 * np.pi * 10 * t + 0.74 + th)
            D.append((C.O2(h(x)[::4], g) - C.O2(h(x[::-1].copy())[::4], g)) / 2)
            Z.append(C.O2(x[::4], g))
        print(k, "r(D, unfiltered) = %.2f" % np.corrcoef(D, Z)[0, 1])


if __name__ == "__main__":
    wave()
    with Pool(2) as p:
        v = [q for q in p.map(ds, range(len(glob.glob("results/FIN/sub-*.json")))) if q]
    v = np.array(v)
    P = lambda a: (
        lambda q: "%+.5f [%+.5f %+.5f] p %.2g"
        % (q["mean"], q["mean"] - 1.96 * q["se"], q["mean"] + 1.96 * q["se"], q["p"])
    )(C.signflip(np.asarray(a, float)))
    print(
        "n",
        len(v),
        "S data",
        P(v[:, 0]),
        "S surr",
        P(v[:, 2]),
        "\nD data",
        P(v[:, 1]),
        "D surr",
        P(v[:, 3]),
        "D diff",
        P(v[:, 1] - v[:, 3]),
    )
    json.dump(v.tolist(), open("results/DSURR.json", "w"))
    O = json.load(open("results/FULL.json"))
    bt = lambda x: "%d/%d %.0f%% p %.2g" % (
        x.sum(),
        len(x),
        100 * x.mean(),
        binomtest(int(x.sum()), len(x)).pvalue,
    )
    for g in ("YA", "TD", "ASD SIBLING", "eyesclosed", "eyesopen"):
        for c in ("Pz", "Oz"):
            w = [x[c] for x in O if x["g"] == g and c in x]
            G = lambda k: np.array([x[k] for x in w])
            H = (G("OA") - G("inv")) / 2
            E = (G("OA") + G("inv")) / 2
            print("\n", g, c, len(w), "OA", P(G("OA")))
            print("   H", P(H), "E", P(E), "H/OA %.2f" % (H.mean() / G("OA").mean()))
            print(
                "   harm-band delay",
                P(G("harm")),
                "| other >13 delay",
                P(G("rest")),
                "| low",
                P(G("low")),
            )
            print(
                "   K>0",
                bt(G("b_K") > 0),
                "| OA<0",
                bt(G("OA") < 0),
                "| ter",
                np.array([x["ter"] for x in w]).mean(0).round(4),
            )
    M = json.load(open("results/MAN_summary.json"))
    print([k for k in M][:30])
