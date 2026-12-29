import sys, json, glob, numpy as np, fin_core as C, carr
from scipy.signal import detrend
from scipy.stats import spearmanr
from multiprocessing import Pool

D = "results/FIN"


def one(jf):
    R = json.load(open(jf))
    s = R["subject"]
    z = np.load(f"{D}/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    X = detrend(z["X"].astype(float), axis=1)
    ch = list(z["ch"])
    fd = fs / 4
    ds = R["ds"]
    O = dict(g=R["group"], s=s)
    rng = np.random.default_rng(int(s[4:]))
    ty = z["stype"].astype(int)
    sd = np.round(z["stim"] / 4).astype(int)
    rd = np.round(z["resp"] / 4).astype(int)
    ev = [
        (sd[ty == q], np.arange(int((1.2 if ds == "18" else 1.5) * fd))) for q in np.unique(ty)
    ] + ([(rd, np.arange(int(-0.3 * fd), int(0.8 * fd)))] if len(rd) > 10 else [])
    for c in ("Pz", "Oz"):
        if c not in ch:
            continue
        y = C.filt(X[ch.index(c)], fs, "zero")[::4]
        g = C.good_mask(y, fd, *((100, 150) if ds == "18" else (150, 200)))
        if g.sum() < 120 * fd:
            continue
        w = y - C.fir_fit(y, g, ev, None)
        O[c] = carr.carrier(w, g, fd)
        F = np.fft.rfft(w - w.mean())
        sg = np.fft.irfft(np.abs(F) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(F))), len(w))
        O[c]["null"] = dict(O2=C.O2(sg, g), rise=carr.rise(sg, g, fd))
        a, b = carr.halves(g)
        O[c]["null"]["h"] = [C.O2(sg, a), carr.rise(sg, b, fd)]
    return O


if __name__ == "__main__":
    with Pool(2) as p:
        o = p.map(one, sorted(glob.glob(D + "/sub-*.json")), chunksize=4)
    json.dump(o, open("results/CARR_old.json", "w"))
    P = lambda v: "%+.5f p %.2g" % (lambda q: (q["mean"], q["p"]))(C.signflip(v))
    for g in ("YA", "TD", "ASD SIBLING"):
        for c in ("Pz", "Oz"):
            w = [x[c] for x in o if x["g"] == g and c in x]
            G = lambda k: np.array([x[k] for x in w])
            hh = lambda a, b, k: np.array([x[a][k] for x in w])
            r = lambda a, b: "%.2f" % spearmanr(a, b)[0]
            print("\n", g, c, len(w))
            print(
                "  O2~rise full",
                r(G("O2"), G("rise")),
                "| cross-half",
                r(hh("h1", 0, "O2"), hh("h2", 0, "rise")),
                r(hh("h2", 0, "O2"), hh("h1", 0, "rise")),
                "| O2 rel",
                r(hh("h1", 0, "O2"), hh("h2", 0, "O2")),
                "| surrogate null full",
                r([x["null"]["O2"] for x in w], [x["null"]["rise"] for x in w]),
                "cross-half",
                r([x["null"]["h"][0] for x in w], [x["null"]["h"][1] for x in w]),
            )
            print(
                "  O2",
                P(G("O2_same")),
                "after shifting >13 Hz by 1 s",
                P(G("O2_swap")),
                "diff",
                P(G("O2_same") - G("O2_swap")),
                "| rise after",
                P(G("rise_swap")),
            )
            print("  EP", P(G("EP_same")), "swap", P(G("EP_swap")))
            print(
                "  bicoh re",
                P(G("b_re")),
                "im",
                P(G("b_im")),
                "K",
                P(G("b_K")),
                "| im~O2",
                r(G("b_im"), G("O2")),
                "cross-half",
                r(hh("h1", 0, "im"), hh("h2", 0, "O2")),
                r(hh("h2", 0, "im"), hh("h1", 0, "O2")),
                "| K>0 %.2f" % np.mean(G("b_K") > 0),
                "f %.1f" % np.median(G("b_f")),
            )
            t = np.array([x["ter"] for x in w])
            print(
                "  O2 by alpha amplitude tercile",
                t.mean(0).round(5),
                "high-low",
                P(t[:, 2] - t[:, 0]),
            )
