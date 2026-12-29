import glob, json, os, numpy as np, carr, fin_core as C
from multiprocessing import Pool
from scipy.signal import detrend
from scipy.stats import spearmanr


def b_of(p):
    if "/FIN/" in p:
        R = json.load(open(p))
        z = np.load(p.replace(".json", ".npz"), allow_pickle=True)
        fs = float(z["fs"])
        fd = fs / 4
        ch = list(z["ch"])
        d18 = R["ds"] == "18"
        if "Oz" not in ch:
            return None
        ty = z["stype"].astype(int)
        sd = np.round(z["stim"] / 4).astype(int)
        rd = np.round(z["resp"] / 4).astype(int)
        ev = [(sd[ty == q], np.arange(int((1.2 if d18 else 1.5) * fd))) for q in np.unique(ty)] + (
            [(rd, np.arange(int(-0.3 * fd), int(0.8 * fd)))] if len(rd) > 10 else []
        )
        y = C.filt(detrend(z["X"].astype(float), axis=1)[ch.index("Oz")], fs, "zero")[::4]
        g = C.good_mask(y, fd, *((100, 150) if d18 else (150, 200)))
        if g.sum() < 120 * fd:
            return None
        b = carr.bisp(y - C.fir_fit(y, g, ev, None), g, fd)
        return (R["group"], R["subject"], b["re"], b["im"])
    z = np.load(p)
    s, t = os.path.basename(p)[:-4].split("_")[:2]
    if "/sig/" in p:
        fd = float(z["fd"])
        b = carr.bisp(z["Y"][1], C.good_mask(z["Y"][1], fd, 100, 150, edge=20.0), fd)
        return (t, s, b["re"], b["im"])
    b = carr.bisp(z["y"].astype(float), z["g"], 125.0)
    return ("R2" + t, s, b["re"], b["im"])


if __name__ == "__main__":
    L = (
        sorted(glob.glob("results/FIN/sub-*.json"))
        + sorted(glob.glob("derived/sig/*.npz"))
        + sorted(glob.glob("results/R2/*_Oz.npz"))
    )
    with Pool(2) as P:
        B = [x for x in P.map(b_of, L, chunksize=2) if x]
    cv = {
        (x["g"], x["s"]): x["Oz"]["c"] for x in json.load(open("results/DELAY.json")) if "Oz" in x
    }
    cv.update({("R2" + x["g"], x["s"]): x["c"] for x in json.load(open("results/DELAY2.json"))})
    m = np.arange(9) * 0.125
    rng = np.random.default_rng(1)
    S, Q = ({}, {})
    zs = lambda v: (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True)
    for g in ("YA", "TD", "ASD SIBLING", "eyesopen", "eyesclosed", "R2EyesClosed", "R2EyesOpen"):
        w = [x for x in B if x[0] == g]
        b = np.array([x[2] + 1j * x[3] for x in w])
        A = np.array([cv[x[0], x[1]] for x in w])[:, :9]
        P = (b[:, None] * np.exp(2j * np.pi * m)).imag
        k = len(w)
        K = zs(A) @ zs(P).T / 9
        r = float(np.median(np.diag(K)))
        u = [float(np.median(K[np.arange(k), rng.permutation(k)])) for _ in range(5000)]
        c = np.linalg.lstsq(
            np.column_stack([np.cos(2 * np.pi * m), np.sin(2 * np.pi * m), np.ones(9)]),
            A.T,
            rcond=None,
        )[0]
        z = c[1] + 1j * c[0]
        dg = lambda x: float(np.degrees(np.angle(x)))
        S[g] = [k, float(np.corrcoef(A.mean(0), P.mean(0))[0, 1]), r]
        Q[g] = dict(
            med=r,
            null=float(np.mean(u)),
            p=(1 + sum((v >= r for v in u))) / 5001,
            phO=dg(z.mean()),
            phB=dg(b.mean()),
            absdiff=float(np.median(np.abs(np.degrees(np.angle(z * np.conj(b)))))),
            rho=float(spearmanr(abs(z), abs(b))[0]),
        )
    json.dump(S, open("results/V5C.json", "w"))
    json.dump(Q, open("results/V5D.json", "w"))
