import os, glob, json, numpy as np, fin_core as C, carr, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
from v5a import fl
from scipy.signal import detrend, butter, sosfiltfilt
from multiprocessing import Pool

FD = 125.0
N = 250
F = np.fft.rfftfreq(N, 1 / FD)
I = np.arange(1, 65)
band = lambda f: np.where(f < 7, 0, np.where(f <= 13, 1, 2))
i1, i2 = np.meshgrid(I, I, indexing="ij")
i3 = i1 + i2
ok3 = i3 <= 64


def tri(w, g):
    d = np.r_[0, np.diff(w)]
    st = np.arange(0, len(w) - N, N // 2)
    st = st[[g[a : a + N].all() for a in st]]
    S = d[st[:, None] + np.arange(N)]
    h = np.hanning(N)
    S = np.fft.rfft((S - S.mean(1, keepdims=True)) * h, axis=1) / N
    v = np.mean(d[g] ** 2) ** 1.5
    B = np.zeros(ok3.shape)
    a, b = (i1[ok3], i2[ok3])
    B[ok3] = 6 * np.mean((S[:, a] * S[:, b] * np.conj(S[:, a + b])).real, 0) / np.mean(h**3) / v
    o = {}
    for x in range(3):
        for y in range(x, 3):
            for z in range(3):
                m = (
                    ok3
                    & (np.minimum(band(F[i1]), band(F[i2])) == x)
                    & (np.maximum(band(F[i1]), band(F[i2])) == y)
                    & (band(F[np.minimum(i3, 64)]) == z)
                )
                s = B[m].sum()
                if m.any():
                    o["sab"[x] + "sab"[y] + ">" + "sab"[z]] = float(s)
    return (o, float(B.sum()), B.astype("f4"))


def terc(y, g, p):
    n = int(FD)
    p = np.convolve(p, np.ones(n) / n, "same")
    q = np.quantile(p[g], [1 / 3, 2 / 3])
    return [C.O2(y, g & m) for m in (p < q[0], (p >= q[0]) & (p < q[1]), p >= q[1])]


def one(p):
    z = np.load(p)
    d, s, t = os.path.basename(p)[:-4].split("_")
    t = t.lower()[4:]
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    o = dict(d=d, s=s, t=t)
    q = int(fs / FD)
    if any((c not in X for c in ("Oz", "TP9", "TP10"))):
        return None
    m = (X["TP9"] + X["TP10"]) / 2
    D = lambda x: fl(detrend(x), fs, 30.0)[::q]
    y = D(X["Oz"] - m)
    g = C.good_mask(y, FD, 100, 150, edge=20.0)
    if g.sum() < 90 * FD:
        return None
    o["oa"] = C.O2(y, g)
    o["tri"], o["trisum"], B = tri(y, g)
    o["skd"] = C.skd(y, g)
    f = carr.bisp(y, g, FD)["f"]
    o["f"] = f
    np.save(f"derived/tri_{d}_{s}_{t}.npy", B)
    bp = lambda x, a, b: sosfiltfilt(butter(4, [a, b], "band", fs=fs, output="sos"), x)
    e = lambda x: (bp(x, 55, 95) ** 2)[::q]
    eo = e(X["Oz"] - m)
    o["emg"] = float(np.log(eo[g].mean()))
    o["t_emg"] = terc(y, g, eo)
    if "T7" in X and "T8" in X:
        et = e(X["T7"] - m) + e(X["T8"] - m)
        o["t_emgT"] = terc(y, g, et)
        o["emgT"] = float(np.log(et[g].mean()))
    if "Fz" in X:
        sl = (sosfiltfilt(butter(3, [0.5, 4], "band", fs=fs, output="sos"), X["Fz"] - m) ** 2)[::q]
        o["t_slowF"] = terc(y, g, sl)
    sl = (sosfiltfilt(butter(3, [0.5, 6], "band", fs=fs, output="sos"), X["Oz"] - m) ** 2)[::q]
    o["t_slowO"] = terc(y, g, sl)
    o["topo"] = {}
    o["topoA"] = {}
    o["bip"] = {}
    for c in z["ch"]:
        if c in ("TP9", "TP10", "AVG"):
            continue
        w = D(X[c] - m)
        o["topo"][str(c)] = C.O2(w, g)
        o["bip"][str(c)] = fx(w, g, f)
        o["topoA"][str(c)] = C.O2(D(X[c] - X["AVG"]), g)
    al = lambda w: carr.fir(w, FD, f - 1.5, f + 1.5)
    for a, b in (("P4", "O2"), ("P3", "O1")):
        if a in X and b in X:
            A, O = (D(X[a] - m), D(X[b] - m))
            w = A - O
            dA, dO = [np.r_[0, np.diff(k)][g] for k in (A, O)]
            v = np.mean((dA - dO) ** 2) ** 1.5
            from scipy.signal import hilbert

            ha, ho = (hilbert(al(A))[g], hilbert(al(O))[g])
            c = np.mean(ha * np.conj(ho))
            o[a + b] = dict(
                oa=C.O2(w, g),
                oaA=C.O2(A, g),
                oaO=C.O2(O, g),
                skd=C.skd(w, g),
                terms=[
                    float(np.mean(k) / v)
                    for k in (dA**3, -3 * dA**2 * dO, 3 * dA * dO**2, -(dO**3))
                ],
                lr=float(np.log(al(A)[g].std() / al(O)[g].std())),
                ph=float(abs(np.angle(c))),
                plv=float(abs(c) / np.sqrt(np.mean(abs(ha) ** 2) * np.mean(abs(ho) ** 2))),
                rel=float(np.log(al(w)[g].std() / al(O)[g].std())),
                bip=fx(w, g, f),
            )
    return o


def fx(w, g, f):
    st = np.arange(0, len(w) - N, N // 2)
    st = st[[g[a : a + N].all() for a in st]]
    S = w[st[:, None] + np.arange(N)]
    S = np.fft.rfft((S - S.mean(1, keepdims=True)) * np.hanning(N), axis=1)
    i = int(round(2 * f))
    b = np.mean(S[:, i] ** 2 * np.conj(S[:, 2 * i])) / np.sqrt(
        np.mean(abs(S[:, i]) ** 4) * np.mean(abs(S[:, 2 * i]) ** 2)
    )
    return [float(b.real), float(b.imag)]


if __name__ == "__main__":
    with Pool(2) as p:
        o = [x for x in p.map(one, sorted(glob.glob("derived/v5/*.npz")), chunksize=2) if x]
    json.dump(o, open("results/SRC1.json", "w"))
    print(len(o))
