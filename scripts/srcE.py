import os, glob, json, numpy as np, fin_core as C, carr, warnings

warnings.filterwarnings("ignore")
from v5a import fl
from v6a import nb
from scipy.signal import detrend
from multiprocessing import Pool

FD = 125.0
S1 = {(r["d"], r["s"], r["t"]): r for r in json.load(open("results/SRC1.json"))}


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
    o = dict(d=d, s=s, t=t, b=r["bip"]["Oz"])
    b = nb(y, FD, 2 * f)
    w = y - b + np.roll(b, 125)
    gs = g & np.roll(g, 125)
    h1, h2 = carr.halves(gs)
    o["oa"] = C.O2(y, gs)
    o["d2"] = C.O2(w, gs)
    o["h"] = [C.O2(y, h1), C.O2(y, h2), C.O2(w, h1), C.O2(w, h2)]
    rng = np.random.default_rng(5)

    def sur(v):
        F = np.fft.rfft(v)
        return float(
            np.mean(
                [
                    abs(
                        C.O2(
                            np.fft.irfft(abs(F) * np.exp(2j * np.pi * rng.random(len(F))), len(v)),
                            gs,
                        )
                    )
                    for _ in range(20)
                ]
            )
        )

    o["s0"], o["s2"] = (sur(y), sur(w))
    if t == "closed":
        for a, c in (("P4", "O2"), ("P3", "O1")):
            if a in X and c in X:
                A, O = (D(X[a] - m), D(X[c] - m))
                lr = r[a + c]["lr"]
                o[a + c] = {
                    k: C.O2(A * np.exp(np.log(float(k)) - lr) - O, g)
                    for k in ("0.8", "1.0", "1.25")
                }
                o[a + c]["raw"] = r[a + c]["oa"]
    return o


if __name__ == "__main__":
    with Pool(1) as p:
        o = [x for x in p.map(one, sorted(glob.glob("derived/v5/*.npz")), chunksize=2) if x]
    json.dump(o, open("results/SRCE.json", "w"))
    rng = np.random.default_rng(1)
    from scipy.stats import spearmanr, wilcoxon

    G = lambda d, t: [r for r in o if r["d"] == d and r["t"] == t]

    def gap(a, b):
        a, b = (100 * np.array(a), 100 * np.array(b))
        bt = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(4000)]
        return "%.2f [%.2f, %.2f]" % (a.mean() - b.mean(), *np.percentile(bt, [2.5, 97.5]))

    for k in ("P4O2", "P3O1"):
        for v in ("raw", "0.8", "1.0", "1.25"):
            a, b = [[r[k][v] for r in G(d, "closed") if k in r] for d in ("R1", "R2")]
            print(k, v, "R1 %.2f R2 %.2f gap" % (100 * np.mean(a), 100 * np.mean(b)), gap(a, b))
        A, B = [
            np.array([[r[k]["raw"], r[k]["1.0"]] for r in G(d, "closed") if k in r])
            for d in ("R1", "R2")
        ]
        bt = []
        for _ in range(4000):
            a = A[rng.integers(0, len(A), len(A))].mean(0)
            b = B[rng.integers(0, len(B), len(B))].mean(0)
            bt.append(100 * (1 - (a[1] - b[1]) / (a[0] - b[0])))
        print(
            "  share accounted %.0f %% [%.0f, %.0f]"
            % (
                100 * (1 - (A[:, 1].mean() - B[:, 1].mean()) / (A[:, 0].mean() - B[:, 0].mean())),
                *np.percentile(bt, [2.5, 97.5]),
            )
        )
    for d in ("R1", "R2"):
        for t in ("closed", "open"):
            g = G(d, t)
            H = np.array([r["h"] for r in g])
            v = np.array([r["oa"] for r in g])
            w = np.array([r["d2"] for r in g])
            im = [r["b"][1] for r in g]
            print(
                d,
                t,
                "SD OA %.2f after 2f %.2f" % (100 * v.std(), 100 * w.std()),
                "split-half OA %.2f after 2f delay %.2f"
                % (spearmanr(H[:, 0], H[:, 1])[0], spearmanr(H[:, 2], H[:, 3])[0]),
                "OA~Im b %.2f" % spearmanr(v, im)[0],
                "| after 2f delay ~Im b %.2f" % spearmanr(w, im)[0],
            )
        a, b = [{r["s"]: r for r in G(d, t)} for t in ("closed", "open")]
        s = sorted(set(a) & set(b))
        for k, q in (("oa", "s0"), ("d2", "s2")):
            u, v = [100 * np.array([abs(M[i][k]) - M[i][q] for i in s]) for M in (a, b)]
            print(
                "  |OA| excess",
                d,
                k,
                "%.2f %.2f p %.4f" % (u.mean(), v.mean(), wilcoxon(u, v).pvalue),
            )
    S3 = [r for r in json.load(open("results/SRC3.json")) if r["t"] == "open"]
    a = [r for r in S3 if r["d"] == "R1"]
    b = [r for r in S3 if r["d"] == "R2"]
    import statsmodels.api as sm

    y = 100 * np.array([r["oa"] for r in a + b])
    Z = sm.add_constant(np.c_[np.r_[np.ones(len(a)), np.zeros(len(b))], [r["hf"] for r in a + b]])
    f = sm.OLS(y, Z).fit(cov_type="HC3")
    print(
        "E3 raw gap %.2f; adj %.2f" % (y[: len(a)].mean() - y[len(a) :].mean(), f.params[1]),
        f.conf_int()[1],
        "p",
        f.pvalues[1],
    )
    A4 = [x for x in json.load(open("results/SRC4.json")) if x["t"] == "open" and "Oz" in x]
    print(
        "power ratio avg ref median",
        10
        ** (
            np.mean([x["hf"]["Oz"] for x in A4 if x["d"] == "R1"])
            - np.mean([x["hf"]["Oz"] for x in A4 if x["d"] == "R2"])
        ),
    )
