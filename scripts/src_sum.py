import json, numpy as np
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu

R = json.load(open("results/SRC1.json"))
S = json.load(open("results/SRC2.json"))
rng = np.random.default_rng(1)


def p(x):
    x = np.asarray(x, float)
    s = rng.choice([-1, 1], (20000, len(x)))
    return (1 + np.sum(abs((s * x).mean(1)) >= abs(x.mean()) - 1e-15)) / 20001


G = lambda d, t: [r for r in R if r["d"] == d and r["t"] == t]
C = [("R1", "closed"), ("R2", "closed"), ("R1", "open"), ("R2", "open")]
print("== check OA / skd / trisum")
for d, t in C:
    g = G(d, t)
    print(
        d,
        t,
        len(g),
        "OA %.2f" % (100 * np.mean([r["oa"] for r in g])),
        "skd %.3f" % np.mean([r["skd"] for r in g]),
        "tri %.3f" % np.mean([r["trisum"] for r in g]),
        "r %.3f" % np.corrcoef([r["skd"] for r in g], [r["trisum"] for r in g])[0, 1],
        "OA~skd r %.2f" % np.corrcoef([r["oa"] for r in g], [r["skd"] for r in g])[0, 1],
    )
print("== U1a triples x1000")
ks = [k for k in R[0]["tri"]]
for k in ks:
    print(
        "%6s" % k,
        *[
            "%8.1f (%.3f)" % (1000.0 * np.mean(v), p(v))
            for v in [[r["tri"][k] for r in G(d, t)] for d, t in C]
        ]
    )
print("== U1b,c terciles OA (low mid high; high-low p)")
for n in ("t_emg", "t_emgT", "t_slowF", "t_slowO"):
    for d, t in C[2:] + C[:2]:
        a = 100 * np.array([r[n] for r in G(d, t) if n in r])
        print(n, d, t, a.mean(0).round(2), "p %.4f" % p(a[:, 2] - a[:, 0]))
for d, t in C[2:]:
    g = [r for r in G(d, t) if "emgT" in r]
    print(
        "across people OA~EMG Oz",
        d,
        spearmanr([r["oa"] for r in g], [r["emg"] for r in g]),
        "temporal",
        spearmanr([r["oa"] for r in g], [r["emgT"] for r in g])[:2],
        "level",
        np.mean([r["emg"] for r in g]),
    )
print("== U1c,d saccades")
K = {("R2", r["s"]) for r in G("R2", "open")} | {("R1", r["s"]) for r in G("R1", "open")}
for d in ("R1", "R2"):
    g = [r for r in S if r["d"] == d and (d, r["s"]) in K]
    a = [r for r in g if r["near"] is not None and r["far"] is not None]
    n, f = [100 * np.array([r[k] for r in a]) for k in ("near", "far")]
    x = 100 * np.array([r["oa"] for r in g])
    e = np.array([r["erp"] for r in g if r.get("erp")]).mean(0)
    print(
        d,
        "raw OA %.2f p %.4f n %d" % (x.mean(), p(x), len(g)),
        "steps/s %.2f amp %.1f"
        % (np.mean([r["rate"] for r in g]), np.mean([r["amp"] for r in g if r["amp"]])),
        "near %.2f far %.2f diff p %.4f n %d; far p %.4f"
        % (n.mean(), f.mean(), p(n - f), len(a), p(f)),
        "erp max %.2f at %d ms, min %.2f at %d"
        % (e.max(), (e.argmax() - 25) * 8, e.min(), (e.argmin() - 25) * 8),
    )
print("== U1e topo")
for ref in ("topo", "topoA"):
    print(ref)
    for c in [
        "Fz",
        "F3",
        "F4",
        "C3",
        "Cz",
        "C4",
        "T7",
        "T8",
        "P7",
        "P3",
        "Pz",
        "P4",
        "P8",
        "PO7",
        "POz",
        "PO8",
        "O1",
        "Oz",
        "O2",
    ]:
        print(
            "%4s" % c,
            *[
                "%6.2f (%.4f)" % (100 * np.mean(v), p(v))
                for v in [[r[ref][c] for r in G(d, t) if c in r[ref]] for d, t in C]
            ]
        )
print("== U1f biphase of group mean, deg")
for c in ["Fz", "Cz", "Pz", "P3", "P4", "POz", "O1", "Oz", "O2", "PO7", "PO8"]:
    a = []
    for d, t in C:
        b = np.mean([complex(*r["bip"][c]) for r in G(d, t) if c in r["bip"]])
        a.append((np.degrees(np.angle(b)), abs(b)))
    print(
        "%4s" % c,
        *["%7.0f (%.2f)" % x for x in a],
        "| R1-R2 closed %.0f open %.0f"
        % tuple(((a[i][0] - a[i + 1][0] + 180) % 360 - 180 for i in (0, 2)))
    )
print("== U2")
import statsmodels.api as sm

for k in ("P4O2", "P3O1"):
    Z = {}
    for d, t in C:
        g = [r[k] for r in G(d, t) if k in r]
        Z[d, t] = g
        m = lambda q: np.array([r[q] for r in g])
        T = np.array([r["terms"] for r in g])
        b = np.mean([complex(*r["bip"]) for r in g])
        print(
            k,
            d,
            t,
            len(g),
            "OA %.2f p%.4f" % (100 * m("oa").mean(), p(m("oa"))),
            "site %.2f occ %.2f" % (100 * m("oaA").mean(), 100 * m("oaO").mean()),
            "terms",
            (1000.0 * T.mean(0)).round(1),
            "p",
            [round(p(x), 4) for x in T.T],
            "lr %.2f ph %.0f plv %.2f biph %.0f (%.2f)"
            % (
                m("lr").mean(),
                np.degrees(np.median(m("ph"))),
                m("plv").mean(),
                np.degrees(np.angle(b)),
                abs(b),
            ),
            "neg %d" % (m("oa") < 0).sum(),
        )
    a, b = (Z["R1", "closed"], Z["R2", "closed"])
    al = a + b
    ds = np.r_[np.ones(len(a)), np.zeros(len(b))]
    y = 100 * np.array([r["oa"] for r in al])
    for cov in (
        [],
        ["lr"],
        ["ph"],
        ["plv"],
        ["lr", "ph", "plv"],
        ["oaA", "oaO"],
        ["lr", "ph", "plv", "oaA", "oaO"],
    ):
        X = sm.add_constant(
            np.column_stack([ds] + [[r[c] * (100 if c[0] == "o" else 1) for r in al] for c in cov])
        )
        f = sm.OLS(y, X).fit(cov_type="HC3")
        print(
            "  adj",
            cov,
            "dataset diff %.2f p %.4f R2 %.2f" % (f.params[1], f.pvalues[1], f.rsquared),
            dict(zip(cov, np.c_[f.params[2:], f.pvalues[2:]].round(3).tolist())),
        )
    for q in ("lr", "ph", "plv"):
        print("  R1 vs R2", q, mannwhitneyu([r[q] for r in a], [r[q] for r in b]).pvalue)
print("== U3")
V = json.load(open("results/V6A.json"))
V = [r for r in V if r.get("k") == "rest"]
for d in ("R1", "R2"):
    for c in ("Oz", "Pz"):
        A = {r["s"]: r[c] for r in V if r["d"] == d and r["t"] == "eyesclosed" and (c in r)}
        B = {r["s"]: r[c] for r in V if r["d"] == d and r["t"] == "eyesopen" and (c in r)}
        s = sorted(set(A) & set(B))
        ex = lambda M, k: 1000.0 * np.array(
            [(M[i][k][0] if k == "ep" else M[i][k]) - M[i]["ep_f"][0] for i in s]
        )
        for k in ("ep", "ep_d"):
            a, b = (ex(A, k), ex(B, k))
            print(
                d,
                c,
                k,
                "closed %.2f open %.2f; med %.2f %.2f"
                % (a.mean(), b.mean(), np.median(a), np.median(b)),
                "wilc %.4f" % wilcoxon(a, b).pvalue,
            )
        a = 100 * np.abs([A[i]["oa"] for i in s])
        b = 100 * np.abs([B[i]["oa"] for i in s])
        print(
            "   |OA| closed %.2f open %.2f wilc %.4f" % (a.mean(), b.mean(), wilcoxon(a, b).pvalue)
        )
