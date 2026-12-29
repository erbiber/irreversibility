import os, glob, json, numpy as np, fin_core as C, carr, warnings

warnings.filterwarnings("ignore")
from v5a import fl
from v6a import nb
from scipy.signal import detrend, welch
from multiprocessing import Pool

FD = 125.0
LR = {r + k: None for r in "x" for k in "y"}
S1 = {(r["d"], r["s"], r["t"]): r for r in json.load(open("results/SRC1.json"))}
LR = {
    (d, k): np.mean(
        [r[k]["lr"] for (a, b, t), r in S1.items() if a == d and t == "closed" and (k in r)]
    )
    for d in ("R1", "R2")
    for k in ("P4O2", "P3O1")
}


def one(p):
    d, s, t = os.path.basename(p)[:-4].split("_")
    t = t.lower()[4:]
    if (d, s, t) not in S1:
        return None
    r = S1[d, s, t]
    z = np.load(p)
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    q = int(fs / FD)
    m = (X["TP9"] + X["TP10"]) / 2
    D = lambda x: fl(detrend(x), fs, 30.0)[::q]
    y = D(X["Oz"] - m)
    g = C.good_mask(y, FD, 100, 150, edge=20.0)
    f = r["f"]
    o = dict(d=d, s=s, t=t, f=f, oa=C.O2(y, g))
    k = 125
    gs = g & np.roll(g, k)
    for n, f0 in (("3f", 3 * f), ("3f-4", 3 * f - 4), ("2f", 2 * f)):
        b = nb(y, FD, f0)
        o["i_" + n] = C.O2(y - 2 * b, g)
        o["d_" + n] = C.O2(y - b + np.roll(b, k), gs)
    b2, b3 = (nb(y, FD, 2 * f), nb(y, FD, 3 * f))
    o["i_23"] = C.O2(y - 2 * b2 - 2 * b3, g)
    hi = y - carr.fir(y, FD, None, 2 * f + 2.5)
    o["d_hi"] = C.O2(y - hi + np.roll(hi, k), gs)
    o["i_hi"] = C.O2(y - 2 * hi, g)
    lo = y - hi
    o["lo2"] = C.O2(lo, g)
    gg = np.repeat(g, q)[: len(m)]
    x = X["Oz"] - m
    fr, P = welch(x[int(20 * fs) : -int(20 * fs)], fs, nperseg=int(2 * fs))
    o["psd"] = np.log10(P[(fr >= 2) & (fr <= 120)]).tolist()
    fr = fr
    o["ap"] = float(np.log(carr.fir(y, FD, f - 1.5, f + 1.5)[g].std()))
    o["bp"] = float(np.log(carr.fir(y, FD, 20.0, 30.0)[g].std()))
    o["hf"] = float(np.log(np.sqrt(P[(fr >= 55) & (fr <= 95)].mean())))
    for a, b in (("P4", "O2"), ("P3", "O1")):
        if a in X and b in X and (t == "closed"):
            A, O = (D(X[a] - m), D(X[b] - m))
            G = np.exp(LR["R2" if d == "R1" else "R1", a + b] - LR[d, a + b])
            o[a + b] = [C.O2(A - O, g), C.O2(G * A - O, g), G]
    return o


if __name__ == "__main__":
    with Pool(2) as p:
        o = [x for x in p.map(one, sorted(glob.glob("derived/v5/*.npz")), chunksize=2) if x]
    json.dump(o, open("results/SRC3.json", "w"))
    rng = np.random.default_rng(2)

    def pv(x):
        x = np.asarray(x, float)
        s = rng.choice([-1, 1], (20000, len(x)))
        return (1 + np.sum(abs((s * x).mean(1)) >= abs(x.mean()) - 1e-15)) / 20001

    G = lambda d, t: [r for r in o if r["d"] == d and r["t"] == t]
    CC = [("R1", "closed"), ("R2", "closed"), ("R1", "open"), ("R2", "open")]
    print("B2")
    for n in (
        "oa",
        "i_2f",
        "d_2f",
        "i_3f",
        "d_3f",
        "i_3f-4",
        "d_3f-4",
        "i_23",
        "i_hi",
        "d_hi",
        "lo2",
    ):
        print(
            "%7s" % n,
            *[
                "%6.2f (%.4f)" % (100 * np.mean(v), pv(v))
                for v in [[r[n] for r in G(d, t)] for d, t in CC]
            ],
        )
    print("B1 map top cells, contribution x1000 (f1,f2 in units of f, bins .25)")
    F = np.arange(1, 65) * 0.5
    for d, t in CC:
        M = np.zeros((14, 14))
        Hz = np.zeros((64, 64))
        for r in G(d, t):
            B = np.load(f"derived/tri_{d}_{r['s']}_{t}.npy")
            Hz += B
            a = np.round(F / r["f"] / 0.25).astype(int)
            i, j = np.meshgrid(a, a, indexing="ij")
            ok = (i < 14) & (j < 14)
            np.add.at(M, (i[ok], j[ok]), B[ok])
        M /= len(G(d, t))
        Hz /= len(G(d, t))
        T = np.triu(M + M.T - np.diag(np.diag(M)))
        ix = np.argsort(-abs(T).ravel())[:7]
        print(
            d,
            t,
            [
                ("%.2f+%.2f" % (i // 14 * 0.25, i % 14 * 0.25), round(1000.0 * T.ravel()[i], 1))
                for i in ix
            ],
        )
        U = np.triu(Hz + Hz.T - np.diag(np.diag(Hz)))
        ix = np.argsort(-abs(U).ravel())[:6]
        print(
            "    Hz",
            [("%.1f+%.1f" % (F[i // 64], F[i % 64]), round(1000.0 * U.ravel()[i], 2)) for i in ix],
        )
    print("B3")
    from scipy.stats import spearmanr, rankdata

    fr = np.arange(2, 120.1, 0.5)
    for d, t in CC:
        P = np.mean([r["psd"] for r in G(d, t)], 0)
        print(
            d,
            t,
            "log10 PSD at",
            {
                int(k): round(float(P[np.argmin(abs(fr - k))]), 2)
                for k in (10, 20, 25, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 100, 110)
            },
        )
        sm = np.array([P[i] - np.median(P[max(0, i - 6) : i + 7]) for i in range(len(P))])
        print("   lines", [(float(fr[i]), round(float(sm[i]), 2)) for i in np.argsort(-sm)[:6]])
    for d in ("R1", "R2"):
        g = G(d, "open")
        v = np.array([r["oa"] for r in g])
        res = lambda a, Z: (
            lambda A: rankdata(a) - A @ np.linalg.lstsq(A, rankdata(a), rcond=None)[0]
        )(np.column_stack([np.ones(len(a))] + [rankdata(x) for x in Z]))
        ap = [r["ap"] for r in g]
        hf = np.array([r["hf"] for r in g])
        bp = [r["bp"] for r in g]
        print(
            d,
            "OA~hf",
            spearmanr(v, hf)[:2],
            "| alpha",
            np.corrcoef(res(v, [ap]), res(hf, [ap]))[0, 1],
            "OA~alpha",
            spearmanr(v, ap)[:2],
            "OA~beta20-30",
            spearmanr(v, bp)[:2],
            "| alpha",
            np.corrcoef(res(v, [ap]), res(bp, [ap]))[0, 1],
        )
        lo = hf <= np.median(hf)
        print(
            "  low half OA %.2f (%.4f) high half %.2f (%.4f)"
            % (100 * v[lo].mean(), pv(v[lo]), 100 * v[~lo].mean(), pv(v[~lo])),
            "hf means",
            hf[lo].mean(),
            hf[~lo].mean(),
        )
    print("B4")
    for k in ("P4O2", "P3O1"):
        for d in ("R1", "R2"):
            a = 100 * np.array([r[k][:2] for r in G(d, "closed") if k in r])
            print(
                k,
                d,
                "gain %.2f" % [r[k][2] for r in G(d, "closed") if k in r][0],
                "OA %.2f -> %.2f (p %.4f), change p %.4f"
                % (*a.mean(0), pv(a[:, 1]), pv(a[:, 1] - a[:, 0])),
            )
