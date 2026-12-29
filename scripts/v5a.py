import os, glob, json, numpy as np, fin_core as C, carr, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
from scipy.signal import detrend, butter, sosfiltfilt
from multiprocessing import Pool

FD = 125.0
K = int(FD)
HH = {}


def fl(x, fs, hi):
    if (fs, hi) not in HH:
        HH[fs, hi] = mne.filter.create_filter(
            np.zeros(int(100 * fs)), fs, 0.1, hi, fir_design="firwin", phase="zero"
        )
    h = HH[fs, hi]
    from scipy.signal import fftconvolve

    return fftconvolve(x, h)[(len(h) - 1) // 2 :][: len(x)]


def H(w, g):
    lo = carr.fir(w, FD, None, 13.0)
    a = C.O2(w, g)
    b = C.O2(2 * lo - w, g)
    return (a, (a - b) / 2)


def one(p):
    z = np.load(p)
    d, s, t = os.path.basename(p)[:-4].split("_")
    t = t.lower()
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    o = dict(d=d, s=s, t=t)
    if any((c not in X for c in ("Oz", "TP9", "TP10"))):
        return o
    m = (X["TP9"] + X["TP10"]) / 2
    D = lambda x, hi=30.0: fl(detrend(x), fs, hi)
    q = int(fs / FD)
    q2 = q // 2
    y = D(X["Oz"] - m)[::q]
    g = C.good_mask(y, FD, 100, 150, edge=20.0)
    if g.sum() < 90 * FD:
        return o
    o["main"] = 1
    b0 = carr.bisp(y, g, FD)
    f = b0["f"]
    o["f"] = f
    g2 = np.repeat(g, 2)[: len(X["Oz"][::q2])]
    o["lp"] = {}
    for hi in (25.0, 30.0, 35.0, 40.0, 45.0):
        w = D(X["Oz"] - m, hi)[::q2]
        n = min(len(w), len(g2))
        o["lp"][str(int(hi))] = C.O2(w[:n], g2[:n], 2)
    mean = lambda L: np.mean([X[c] for c in L], 0)
    R = {"mastoids": m, "average": X["AVG"]}
    for n, L in (
        ("Cz", ["Cz"]),
        ("T7T8", ["T7", "T8"]),
        ("localA", ["POz", "O1", "O2"]),
        ("POz", ["POz"]),
        ("localB", ["Pz", "PO7", "PO8"]),
    ):
        if all((c in X for c in L)):
            R[n] = mean(L)
    o["ref"] = {}

    def fixb(w, g):
        n = 250
        st = np.arange(0, len(w) - n, n // 2)
        st = st[[g[a : a + n].all() for a in st]]
        S = w[st[:, None] + np.arange(n)]
        S = np.fft.rfft((S - S.mean(1, keepdims=True)) * np.hanning(n), axis=1)
        i = int(round(2 * f))
        b = np.mean(S[:, i] ** 2 * np.conj(S[:, 2 * i])) / np.sqrt(
            np.mean(abs(S[:, i]) ** 4) * np.mean(abs(S[:, 2 * i]) ** 2)
        )
        return (b.real, b.imag)

    for n, r in R.items():
        w = D(X["Oz"] - r)[::q]
        a, h = H(w, g)
        re, im = fixb(w, g)
        o["ref"][n] = dict(
            OA=a,
            H=h,
            re=re,
            im=im,
            K=2 * re * im,
            r=float(np.corrcoef(w[g], y[g])[0, 1]),
            amp=float(w[g].std() / y[g].std()),
        )
    if "P4" in X and "O2" in X:
        w = D(X["P4"] - X["O2"])[::q]
        a, h = H(w, g)
        o["p4o2"] = dict(OA=a, H=h, skew=C.skd(w, g))
    if "O2" in X:
        w = D(X["O2"] - m)[::q]
        o["o2"] = dict(OA=C.O2(w, g), skew=C.skd(w, g))
    B = lambda f0: carr.fir(y, FD, max(f0 - 2.5, 2.0), f0 + 2.5)
    b2, bc = (B(2 * f), B(2 * f + 5))
    sc = b2[g].std() / bc[g].std()
    y3 = y - bc + sc * bc
    o["band"] = dict(
        H2f=(C.O2(y, g) - C.O2(y - 2 * b2, g)) / 2,
        Hc=(C.O2(y, g) - C.O2(y - 2 * bc, g)) / 2,
        Hc_eq=(C.O2(y3, g) - C.O2(y3 - 2 * sc * bc, g)) / 2,
    )
    from scipy.stats import spearmanr

    n = int(2 * FD)
    st = np.arange(0, len(y) - n, n)
    st = st[[g[a : a + n].all() for a in st]]
    al = carr.fir(y, FD, f - 1.5, f + 1.5)
    amp = lambda w: np.array([w[a : a + n].std() for a in st])
    A = amp(al)
    o["ac"] = dict(h=float(spearmanr(A, amp(b2))[0]), c=float(spearmanr(A, amp(bc))[0]))
    chs = [c for c in z["ch"] if c not in ("TP9", "TP10", "AVG")]
    Y = np.array([D(X[c] - X["AVG"])[::q] for c in chs])
    P = lambda f0, h: np.log([carr.fir(w, FD, f0 - h, f0 + h)[g].std() for w in Y])
    a, b, c = (P(f, 1.5), P(2 * f, 1.5), P(2 * f + 5, 1.5))
    o["topo"] = dict(h=float(np.corrcoef(a, b)[0, 1]), c=float(np.corrcoef(a, c)[0, 1]))
    w = D(X["Oz"] - m, 45.0)[::q2]
    n = min(len(w), len(g2))
    w = w[:n]
    lo = D(X["Oz"] - m, 25.0)[::q2][:n]
    hi = w - lo
    k2 = int(250)
    gs = g2[:n] & np.roll(g2[:n], k2)
    o["fast"] = dict(orig=C.O2(w, gs, 2), disp=C.O2(lo + np.roll(hi, k2), gs, 2))
    return o


if __name__ == "__main__":
    L = sorted(glob.glob("derived/v5/*.npz"))
    with Pool(2) as p:
        o = p.map(one, L, chunksize=2)
    json.dump(o, open("results/V5A.json", "w"))
    print(len(o), sum(("main" in x for x in o)))
