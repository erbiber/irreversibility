import json, numpy as np, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
from scipy.signal import firwin, oaconvolve, welch, hilbert
from scipy.stats import spearmanr, wilcoxon, ttest_1samp
from multiprocessing import Pool


def flt(x, fs, lo, hi, tr=1.0):
    n = int(3.3 * fs / tr) | 1
    h = firwin(n, hi, fs=fs) if lo is None else firwin(n, [lo, hi], pass_zero=False, fs=fs)
    return oaconvolve(x, h, "same")


def slowhp(x, fs):
    n = int(33 * fs) | 1
    return x - oaconvolve(x, firwin(n, 0.05, fs=fs), "same")


def OA(y, g):
    d = np.sign(np.diff(y))
    k = g[:-2] & g[1:-1] & g[2:]
    return 100 * np.mean(
        ((d[:-1] > 0) & (d[1:] > 0)).astype(int)[k] - ((d[:-1] < 0) & (d[1:] < 0)).astype(int)[k]
    )


def mask(y, fd):
    from numpy.lib.stride_tricks import sliding_window_view as sw

    h = int(0.5 * fd) + 1
    p = np.pad(y, h, mode="edge")
    w = sw(p, 2 * h + 1)
    g = (abs(y) <= 100) & (w.max(1) - w.min(1) <= 150)
    e = int(20 * fd)
    g[:e] = False
    g[-e:] = False
    return g


sk = lambda y, g: (lambda v: float(np.mean((v - v.mean()) ** 3) / v.std() ** 3))(
    np.diff(y)[g[1:] & g[:-1]]
)


def one(a):
    d, s, t = a
    T = {"R1": "eyes" + t, "R2": "Eyes" + t.capitalize()}[d]
    raw = (
        mne.io.read_raw_brainvision(f"data/ds004148/{s}_ses-session1_task-{T}_eeg.vhdr")
        if d == "R1"
        else mne.io.read_raw_edf(f"data/ds005385/{s}_ses-1_task-{T}_acq-pre_eeg.edf")
    )
    fs = raw.info["sfreq"]
    q = int(fs / 125)
    L = ["Oz", "P4", "O2", "P3", "O1", "Pz", "T7", "T8", "Cz", "TP9", "TP10"]
    X = (
        dict(zip(L, raw.get_data(picks=L) * 1000000.0))
        if 0
        else {c: raw.get_data(picks=[c])[0] * 1000000.0 for c in L}
    )
    m = (X["TP9"] + X["TP10"]) / 2
    P = lambda x: flt(slowhp(x - x.mean(), fs), fs, None, 30.0)[::q]
    y = P(X["Oz"] - m)
    g = mask(y, 125.0)
    o = dict(d=d, s=s, t=t, oa=OA(y, g), sec=float(g.sum() / 125))
    fr, Pw = welch(y[2500:-2500], 125, nperseg=500)
    r = (fr >= 7) & (fr <= 13)
    b = (fr >= 3) & (fr <= 30)
    f = fr[r][
        np.argmax(
            (
                np.log(Pw)
                - np.polyval(np.polyfit(np.log(fr[b]), np.log(Pw[b]), 1), np.log(fr.clip(0.1)))
            )[r]
        )
    ]
    o["f"] = float(f)
    lo = flt(y, 125.0, None, 2 * f + 2.5)
    hi = y - lo
    gs = g & np.roll(g, 125)
    o["d_hi"] = OA(lo + np.roll(hi, 125), gs)
    av = np.mean([X[c] for c in L[:9]], 0)
    G = np.repeat(g, q)[: len(m)]
    G = np.pad(G, (0, len(m) - len(G)))
    for n, (l, h) in dict(b35=(35, 45), b55=(55, 95), b105=(105, 145)).items():
        o[n] = {
            c: float(np.log(flt(X[c] - m, fs, l, h, 4.0)[G].std()))
            for c in ("Oz", "Pz", "T7", "T8", "Cz")
        }
    i = np.flatnonzero(g)
    hv = i[len(i) // 2]
    ga, gb = (g.copy(), g.copy())
    ga[hv:] = 0
    gb[:hv] = 0
    e = flt(X["Oz"] - m, fs, 55, 95, 4.0)[::q][: len(g)]
    o["half"] = [OA(y, ga), OA(y, gb), float(np.log(e[ga].std())), float(np.log(e[gb].std()))]
    w = flt(X["Oz"] - m, fs, 20, 95, 4.0)[:: int(fs / 500)]
    gw = np.pad(np.repeat(g, 4), (0, 8))[: len(w)]
    o["skf"] = sk(w, gw)
    w2 = flt(X["Oz"] - m, fs, 35, 95, 4.0)[:: int(fs / 500)]
    o["skf35"] = sk(w2, gw)
    o["skamp"] = float(np.mean((w[gw] - w[gw].mean()) ** 3) / w[gw].std() ** 3)
    al = lambda x: flt(x, 125.0, f - 1.5, f + 1.5)[g].std()
    for a_, b_ in (("P4", "O2"), ("P3", "O1")):
        A, B = (P(X[a_] - m), P(X[b_] - m))
        o[a_ + b_] = dict(oa=OA(A - B, g), lr=float(np.log(al(A) / al(B))))
        if t == "closed":
            o[a_ + b_]["g"] = {
                str(k): OA(A * np.exp(k) - B, g) for k in (-0.35, -0.3, -0.25, 0.25, 0.3, 0.35)
            }
    rng = np.random.default_rng(int(s[4:]) + 1000)
    for c in ("Oz", "Pz"):
        v = y if c == "Oz" else P(X[c] - m)
        F = np.fft.rfft(v)
        S = [
            abs(OA(np.fft.irfft(abs(F) * np.exp(2j * np.pi * rng.random(len(F))), len(v)), g))
            for _ in range(20)
        ]
        o["x" + c] = float(abs(OA(v, g)) - np.mean(S))
    o["ap"] = float(np.log(al(y)))
    return o


if __name__ == "__main__":
    K = [(r["d"], r["s"], r["t"]) for r in json.load(open("results/SRC1.json"))]
    with Pool(2) as p:
        o = p.map(one, K, chunksize=2)
    json.dump(o, open("results/SRCD.json", "w"))
    G = lambda d, t: [r for r in o if r["d"] == d and r["t"] == t]
    A = lambda g, k: np.array([r[k] for r in g])
    tt = lambda v: "%.2f (p %.1e)" % (np.mean(v), ttest_1samp(v, 0).pvalue)
    S1 = {(r["d"], r["s"], r["t"]): 100 * r["oa"] for r in json.load(open("results/SRC1.json"))}
    for d in ("R1", "R2"):
        for t in ("closed", "open"):
            g = G(d, t)
            v = A(g, "oa")
            print(
                d,
                t,
                len(g),
                "OA",
                tt(v),
                "r with ours %.3f" % np.corrcoef(v, [S1[d, r["s"], t] for r in g])[0, 1],
                "| fast delayed",
                tt(A(g, "d_hi")),
                "| fast amp by ch",
                {c: round(np.mean([r["b55"][c] for r in g]), 2) for c in g[0]["b55"]},
            )
            print(
                "   D2 skew20-95",
                tt(A(g, "skf")),
                "~OA",
                np.round(spearmanr(A(g, "skf"), v), 4),
                "| 35-95",
                tt(A(g, "skf35")),
                np.round(spearmanr(A(g, "skf35"), v), 4),
                "| amp skew",
                tt(A(g, "skamp")),
                np.round(spearmanr(A(g, "skamp"), v), 4),
            )
        g = G(d, "open")
        v = A(g, "oa")
        H = A(g, "half")
        print(
            d,
            "D3 fast h1~OA h2",
            np.round(spearmanr(H[:, 2], H[:, 1]), 4),
            "fast h2~OA h1",
            np.round(spearmanr(H[:, 3], H[:, 0]), 4),
        )
        for n in ("b35", "b55", "b105"):
            e = np.array([r[n]["Oz"] for r in g])
            l = e <= np.median(e)
            print(
                "  D4", n, "rho", np.round(spearmanr(e, v), 5), "low", tt(v[l]), "high", tt(v[~l])
            )
        for k in ("P4O2", "P3O1"):
            g = G(d, "closed")
            print(
                k,
                d,
                len(g),
                tt([r[k]["oa"] for r in g]),
                "ratio %.2f" % np.exp(np.mean([r[k]["lr"] for r in g])),
                {
                    q: tt([r[k]["g"][q] for r in g])
                    for q in (("-0.35", "-0.3", "-0.25") if d == "R1" else ("0.25", "0.3", "0.35"))
                },
            )
        for c in ("Oz", "Pz"):
            a, b = [{r["s"]: r["x" + c] for r in G(d, t)} for t in ("closed", "open")]
            s = sorted(set(a) & set(b))
            print(
                "D |OA| excess",
                d,
                c,
                len(s),
                "%.2f %.2f p %.4f"
                % (
                    np.mean([a[i] for i in s]),
                    np.mean([b[i] for i in s]),
                    wilcoxon([a[i] - b[i] for i in s]).pvalue,
                ),
            )
