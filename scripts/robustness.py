import sys
import json, glob, os, numpy as np, fin_core as C, carr, pandas as pd
from scipy import stats as st

RB = "results/"
J = lambda f: json.load(open(f))
rg = np.random.default_rng(20261229)
OUT = {}
A6 = J(RB + "V6A.json")
A6n = [dict(x, d="R3") for x in J("results/R3/V6A.json")]
G = {"YA": "YA", "TD": "TD", "ASD SIBLING": "SIB"}
T = {}
for x in A6 + A6n:
    if "Oz" not in x:
        continue
    k = G[x["g"]] if x.get("k") == "task" else x["d"] + "|" + x["t"][4:]
    T.setdefault(k, []).append(x["Oz"])


def bca(v, f=np.mean, B=10000):
    v = np.asarray(v, float)
    n = len(v)
    i = rg.integers(0, n, (B, n))
    b = np.array([f(v[q]) for q in i]) if f is not np.mean else v[i].mean(1)
    t = f(v)
    z = st.norm.ppf(((b < t).sum() + 0.5 * (b == t).sum()) / B)
    j = np.array([f(np.delete(v, q, 0)) for q in range(n)])
    d = j.mean() - j
    a = (d**3).sum() / (6 * (d**2).sum() ** 1.5) if (d**2).sum() > 0 else 0
    q = st.norm.cdf(
        z + (z + st.norm.ppf([0.025, 0.975])) / (1 - a * (z + st.norm.ppf([0.025, 0.975])))
    )
    return np.quantile(b, q)


print("a) Table 2")
for k, w in T.items():
    for q in ("oa", "i_2f", "i_up", "i_dn", "d_2f", "d_other"):
        v = 100 * np.array([x[q] for x in w])
        lo, hi = bca(v)
        c = v[np.argsort(abs(v))[: len(v) - int(np.ceil(0.05 * len(v)))]]
        s = C.signflip(v)
        OUT[f"{k}|{q}"] = dict(
            n=len(v),
            m=v.mean(),
            lo=lo,
            hi=hi,
            med=np.median(v),
            tr=st.trim_mean(v, 0.2),
            cut=c.mean(),
            dz=v.mean() / v.std(ddof=1),
            p=s["p"],
        )
        o = OUT[f"{k}|{q}"]
        print(
            f"{k:9s}{q:8s} n{o['n']:3d} {o['m']:+.2f} BCa[{lo:+.2f},{hi:+.2f}] normal[{s['mean'] - 1.96 * s['se']:+.2f},{s['mean'] + 1.96 * s['se']:+.2f}] med {o['med']:+.2f} trim {o['tr']:+.2f} -5% {o['cut']:+.2f} dz {o['dz']:+.2f}"
        )
print("b) entropy")
SU = J("results/R3/SURR100.json")
C6 = [x for x in J(RB + "V6C.json")] + [dict(x, d="R3") for x in J("results/R3/V6C.json")]
F5 = {}
for x in A6 + A6n:
    if x.get("k") == "rest":
        for c in ("Oz", "Pz"):
            if c in x:
                F5[x["d"], x["s"], x["t"], c] = x[c]["ep_f"][0]
S1 = {(x["d"], x["s"], x["t"], c): x[c] for x in SU for c in ("Oz", "Pz") if c in x}
D = {(x["d"], x["s"], x["t"], c): x[c] for x in C6 for c in ("Oz", "Pz") if c in x}
for d in ("R1", "R2", "R3"):
    for c in ("Oz", "Pz"):
        for t in ("eyesclosed", "eyesopen"):
            K = [k for k in S1 if k[0] == d and k[2] == t and (k[3] == c)]
            fl = np.array([np.mean(S1[k][1:]) for k in K])
            sd = np.array([np.std(S1[k][1:], ddof=1) for k in K])
            ep = np.array([S1[k][0] for k in K])
            f5 = np.array([F5[k] for k in K])
            ex = 1000.0 * (ep - fl)
            ab = np.array([np.mean(np.array(S1[k][1:]) >= S1[k][0]) for k in K])
            lo, hi = bca(ex)
            L = [ex.mean(), lo, hi, np.median(ex), st.trim_mean(ex, 0.2)]
            OUT[f"EP|{d}|{c}|{t}"] = dict(
                n=len(K),
                m=L[0],
                lo=lo,
                hi=hi,
                med=L[3],
                tr=L[4],
                m5=1000.0 * (ep - f5).mean(),
                mc5=1000.0 * (sd.mean() / 5**0.5),
                mc100=1000.0 * sd.mean() / 10,
                above=100 * np.mean(ab < 0.05),
                w=st.wilcoxon(ex).pvalue,
            )
            P2 = np.array(
                [
                    [
                        D[k]["ep"] - D[k]["d_2f"],
                        D[k]["ep"] - fl[i],
                        D[k]["ep"] - D[k]["d_up"],
                        D[k]["ep"] - D[k]["d_dn"],
                    ]
                    for i, k in enumerate(K)
                ]
            )
            r = lambda M: 100 * M[:, 0].mean() / M[:, 1].mean()
            a, b = bca(P2, r, 4000)
            per = np.sort(P2[:, 1])[::-1]
            o = OUT[f"EP|{d}|{c}|{t}"]
            o.update(
                sh=r(P2),
                shlo=a,
                shhi=b,
                num=1000.0 * P2[:, 0].mean(),
                den=1000.0 * P2[:, 1].mean(),
                top10=100 * per[: max(1, round(0.1 * len(per)))].sum() / per.sum(),
                medrem=1000.0 * np.median(P2[:, 0]),
                share_pos=100 * np.mean(P2[:, 0] > 0),
                wrem=st.wilcoxon(P2[:, 0]).pvalue,
            )
            print(
                d,
                c,
                t,
                {k: round(float(v), 3) if v > 0.001 else float("%.1g" % v) for k, v in o.items()},
            )
        a, b = [
            {
                k[1]: 1000.0 * (S1[k][0] - np.mean(S1[k][1:]))
                for k in S1
                if k[0] == d and k[2] == t and (k[3] == c)
            }
            for t in ("eyesclosed", "eyesopen")
        ]
        ss = sorted(set(a) & set(b))
        v = np.array([a[s] - b[s] for s in ss])
        q = C.signflip(v)
        lo, hi = bca(v)
        OUT[f"EPd|{d}|{c}"] = dict(
            n=len(ss), m=v.mean(), lo=lo, hi=hi, p=q["p"], w=st.wilcoxon(v).pvalue, med=np.median(v)
        )
        print("   closed-open excess", OUT[f"EPd|{d}|{c}"])
print("e) Holm")
RE = J(RB + "REST_summary.json")
ks = [k for k in RE if k.startswith("Oz|")]
print(ks[:40])
E1 = [
    f"{k}|{q}"
    for k in ("YA", "TD", "SIB", "R1|closed", "R2|closed")
    for q in ("oa", "i_2f", "i_up", "i_dn")
]
h = C.holm([OUT[k]["p"] for k in E1])
print({k: round(x, 4) for k, x in zip(E1, h)})
OUT["holmT2"] = dict(zip(E1, map(float, h)))
print("f) sqrt2")
for k in ("TD", "SIB"):
    for q in ("oa", "i_2f", "i_up", "i_dn"):
        v = 100 * np.array([x[q] for x in T[k]])
        t = v.mean() / (v.std(ddof=1) / len(v) ** 0.5) / 2**0.5
        p = 2 * st.t.sf(abs(t), len(v) / 2 - 1)
        print(k, q, round(v.mean(), 2), "t", round(t, 2), "p %.2g" % p)
        OUT[f"rel|{k}|{q}"] = float(p)
print("d) exclusions")
PT = pd.read_csv("data/ds005385/participants.tsv", sep="\t").set_index("participant_id")
for d, rd in (("R2", "results/R2/"), ("R3", "results/R3/R2/")):
    R = {}
    for f in glob.glob(rd + "*.json"):
        x = J(f)
        R[x["s"], x["state"]] = x
    av = {}
    for t in ("EyesClosed", "EyesOpen"):
        ss = sorted({k[0] for k in R})
        inc = [s for s in ss if "OA" in R[s, t]["ch"].get("Oz", {})]
        ex = [s for s in ss if s not in inc]
        a = lambda S: np.array(
            [100 * R[s, t]["ref"]["average"]["OA"] for s in S if "average" in R[s, t]["ref"]]
        )
        av[t] = {
            s: 100 * R[s, t]["ref"]["average"]["OA"] for s in ss if "average" in R[s, t]["ref"]
        }
        x, y = (a(inc), a(ex))
        print(
            d,
            t,
            "inc",
            len(inc),
            "exc",
            len(ex),
            "age",
            PT.age[inc].mean().round(1),
            PT.age[ex].mean().round(1),
            "women",
            (PT.sex[inc] == "F").mean().round(2),
            (PT.sex[ex] == "F").mean().round(2),
            "OAavg %.2f (%d) %.2f (%d) MW p %.3f"
            % (x.mean(), len(x), y.mean(), len(y), st.mannwhitneyu(x, y).pvalue),
            "age p %.2f sex p %.2f"
            % (
                st.mannwhitneyu(PT.age[inc], PT.age[ex]).pvalue,
                st.fisher_exact(
                    [
                        [(PT.sex[inc] == "F").sum(), (PT.sex[inc] == "M").sum()],
                        [(PT.sex[ex] == "F").sum(), (PT.sex[ex] == "M").sum()],
                    ]
                )[1],
            ),
        )
        al = np.array(list(av[t].values()))
        q = C.signflip(al)
        print("   all avg ref %.2f p %.5f n %d" % (q["mean"], q["p"], len(al)))
        OUT[f"ex|{d}|{t}"] = dict(
            inc=len(inc),
            exc=len(ex),
            ai=PT.age[inc].mean(),
            ae=PT.age[ex].mean(),
            wi=(PT.sex[inc] == "F").mean(),
            we=(PT.sex[ex] == "F").mean(),
            oi=x.mean(),
            ni=len(x),
            oe=y.mean(),
            ne=len(y),
            p=st.mannwhitneyu(x, y).pvalue,
            all=q["mean"],
            alln=len(al),
        )
    ss = sorted(set(av["EyesClosed"]) & set(av["EyesOpen"]))
    q = C.signflip([av["EyesClosed"][s] - av["EyesOpen"][s] for s in ss])
    print(d, "state diff avg ref %.2f p %.5f n %d" % (q["mean"], q["p"], len(ss)))
    OUT[f"exd|{d}"] = q
json.dump(OUT, open("results/R3/ROB.json", "w"), default=float, indent=0)
