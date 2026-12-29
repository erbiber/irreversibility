import json, os, glob, numpy as np, fin_core as C, warnings

warnings.filterwarnings("ignore")
from scipy.stats import spearmanr, rankdata, wilcoxon, t as TT
import statsmodels.api as sm
from v5a import fl
from scipy.signal import detrend
from multiprocessing import Pool

J = lambda k: json.load(open("results/" + k))
S1, S3, S4, E, V = (J("SRC1.json"), J("SRC3.json"), J("SRC4.json"), J("SRCE.json"), J("V6A.json"))
L = {(r["d"], r["s"], r["t"]): r for r in S1}
LG = np.linspace(-1.6, 1.6, 33)


def grid(p):
    d, s, t = os.path.basename(p)[:-4].split("_")
    r = L.get((d, s, t.lower()[4:]))
    if r is None or r["t"] != "closed" or "P4O2" not in r:
        return None
    z = np.load(p)
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    m = (X["TP9"] + X["TP10"]) / 2
    D = lambda x: fl(detrend(x), fs, 30.0)[:: int(fs / 125)]
    g = C.good_mask(D(X["Oz"] - m), 125.0, 100, 150, edge=20.0)
    A, O = (D(X["P4"] - m), D(X["O2"] - m))
    return (d, s, r["P4O2"]["lr"], [C.O2(A * np.exp(l - r["P4O2"]["lr"]) - O, g) for l in LG])


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    out = {}

    def par(x, y, Z):
        R = lambda a: (lambda A: rankdata(a) - A @ np.linalg.lstsq(A, rankdata(a), rcond=None)[0])(
            np.column_stack([np.ones(len(a))] + [rankdata(q) for q in Z])
        )
        r = np.corrcoef(R(x), R(y))[0, 1]
        n = len(x) - 2 - len(Z)
        return (float(r), float(2 * TT.sf(abs(r) * np.sqrt(n / (1 - r * r)), n)))

    for d in ("R1", "R2"):
        g = [r for r in S3 if r["d"] == d and r["t"] == "open"]
        v, h, a, b = [[r[k] for r in g] for k in ("oa", "hf", "ap", "bp")]
        out["F1", d] = (par(v, h, [a]), par(v, h, [b]), par(v, b, [h]), spearmanr(v, b)[:2])
        print(
            "F1",
            d,
            "fast|alpha %.2f %.4f; fast|beta %.2f %.4f; beta|fast %.2f %.4f; beta %.2f %.5f"
            % sum(map(tuple, out["F1", d]), ()),
            "rho fast,beta %.2f" % spearmanr(h, b)[0],
        )
    from v6a import nb

    ap = {(r["d"], r["s"], r["t"]): r["ap"] for r in S3}
    for d in ("R1", "R2"):
        a, b = [{r["s"]: r for r in E if r["d"] == d and r["t"] == t} for t in ("closed", "open")]
        s = sorted(set(a) & set(b))
        e = 100 * np.array([abs(a[i]["oa"]) - a[i]["s0"] - abs(b[i]["oa"]) + b[i]["s0"] for i in s])
        da = np.array([ap[d, i, "closed"] - ap[d, i, "open"] for i in s])
        f = sm.OLS(e, sm.add_constant(da)).fit(cov_type="HC3")
        print(
            "F2 Oz",
            d,
            "diff %.2f" % e.mean(),
            "rho %.2f" % spearmanr(e, da)[0],
            "at equal alpha %.2f" % f.params[0],
            f.conf_int()[0],
            "p %.3f slope p %.4f" % tuple(f.pvalues),
            "mean dalpha %.2f" % da.mean(),
        )
        for c in ("Oz", "Pz"):
            A, B = [
                {
                    r["s"]: r[c]
                    for r in V
                    if r.get("k") == "rest" and r["d"] == d and (r["t"] == "eyes" + t) and (c in r)
                }
                for t in ("closed", "open")
            ]
            ss = sorted(set(A) & set(B))
            q = lambda M: np.array(
                [
                    (lambda x: np.sign(x) * np.sqrt(abs(x)))(M[i]["ep"][0] - M[i]["ep_f"][0])
                    for i in ss
                ]
            )
            print("F3", d, c, "%.4f" % wilcoxon(q(A), q(B)).pvalue)
            if c == "Pz":
                x = lambda k: np.array(
                    [A[i][k] - A[i]["ep_s"] - (B[i][k] - B[i]["ep_s"]) for i in ss]
                )
                w = x("ep_d") - x("ep_u")
                print(
                    "F6",
                    d,
                    "2f minus upper band, change in state diff %.2fe-3 p %.3f"
                    % (1000.0 * w.mean(), C.signflip(w)["p"]),
                )
    with Pool(2) as p:
        G = [x for x in p.map(grid, sorted(glob.glob("derived/v5/*.npz"))) if x]
    for d in ("R1", "R2"):
        g = [x for x in G if x[0] == d]
        lr = np.array([x[2] for x in g])
        M = np.array([x[3] for x in g])
        at = lambda l: np.array([np.interp(q, LG, m) for q, m in zip(l, M)])
        ob = spearmanr(lr, at(lr))[0]
        pm = [(lambda l: spearmanr(l, at(l))[0])(rng.permutation(lr)) for _ in range(2000)]
        w = [L[d, x[1], "closed"]["P4O2"] for x in g]
        oa = [x["oa"] for x in w]
        print(
            "F4",
            d,
            "obs %.2f perm med %.2f [%.2f, %.2f]"
            % (ob, np.median(pm), *np.percentile(pm, [2.5, 97.5])),
            "F5 phase",
            np.round(spearmanr([x["ph"] for x in w], oa), 3),
            "OA diff",
            np.round(spearmanr([x["oaA"] - x["oaO"] for x in w], oa), 4),
        )
