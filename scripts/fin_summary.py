import glob, json, numpy as np, sys
import fin_core as C
from scipy.stats import binomtest

R = [json.load(open(f)) for f in sorted(glob.glob("results/FIN/sub-*.json"))]
ok = lambda ds, gr=None: [
    r for r in R if r["status"] == "ok" and r["ds"] == ds and (gr is None or r["group"] == gr)
]
G = {"ds006018": ok("18"), "TD": ok("77", "TD"), "SIB": ok("77", "ASD SIBLING")}
S = {}
fmt = lambda q: f"{q['mean']:+.5f} se {q['se']:.5f} p {q['p']:.4g} n {q['n']}"
for ds in ("18", "77"):
    print(
        ds,
        "not ok:",
        [
            (r["subject"], r["group"], r["status"])
            for r in R
            if r["ds"] == ds and r["status"] != "ok"
        ],
    )
print(
    {
        k: (len(v), "good s median %.0f" % np.median([r["good_s"]["Pz"] for r in v]))
        for k, v in G.items()
    }
)
print("\n== C2")
for k, v in G.items():
    for ch in ("Pz", "Cz"):
        w = [r for r in v if "C2_" + ch in r]
        if not w:
            continue
        for c in ("clean|minimum", "resid|minimum", "resid|zero", "resid_hw|minimum"):
            for q in (
                ("O2", "O2d2", "O2d4", "O2d8", "skew")
                if ch == "Pz" and c.startswith("resid|")
                else ("O2",)
            ):
                for pt in ("A", "S", "Dh"):
                    S[f"C2|{k}|{ch}|{c}|{q}|{pt}"] = C.signflip(
                        [r["C2_" + ch][c][q][pt] for r in w]
                    )
                print(
                    k,
                    ch,
                    c,
                    q,
                    " ".join(
                        (
                            f"{pt} {S[f'C2|{k}|{ch}|{c}|{q}|{pt}']['mean']:+.5f} (p {S[f'C2|{k}|{ch}|{c}|{q}|{pt}']['p']:.3g})"
                            for pt in ("A", "S", "Dh")
                        )
                    ),
                )
key = [f"C2|{k}|Pz|resid|minimum|O2|Dh" for k in ("ds006018", "TD")]
S["C2_holm"] = dict(zip(("ds006018", "TD"), C.holm([S[q]["p"] for q in key])))
print("primary Holm", S["C2_holm"])
print("\n== D")


def acc(h, n):
    b = binomtest(int(h), int(n), 0.5)
    c = b.proportion_ci()
    return dict(k=int(h), n=int(n), acc=h / n, lo=c.low, hi=c.high, p=b.pvalue)


for k, v in G.items():
    o = np.array([r["D"]["O2_resid_zero"] for r in v])
    sg = np.sign(o)
    h2 = np.array([sg[i] == np.sign(np.mean(np.delete(o, i))) for i in range(len(o))])
    h3 = np.array([r["D"]["J"] > 0 for r in v])
    sh = np.array([r["D"]["J_shift_pos"] for r in v])
    b, c = (int(np.sum(h3 & ~h2)), int(np.sum(~h3 & h2)))
    mc = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    se = sh.std(ddof=1) / np.sqrt(len(sh))
    S["D|" + k] = dict(
        D2=acc(h2.sum(), len(o)),
        D3=acc(h3.sum(), len(o)),
        mcnemar=mc,
        bc=[b, c],
        D4=dict(
            mean=float(sh.mean()), lo=float(sh.mean() - 1.96 * se), hi=float(sh.mean() + 1.96 * se)
        ),
        curve={
            m: float(np.mean([r["D"]["curve"][m] for r in v if m in r["D"]["curve"]]))
            for m in ("5", "10", "20", "50", "100", "200")
            if any((m in r["D"]["curve"] for r in v))
        },
    )
    print(k, json.dumps(S["D|" + k]))
print("\n== E1")
for k, v in G.items():
    w = [r["E1"] for r in v if "E1" in r]
    for q in ("Dlin", "Dq", "Dch"):
        S[f"E1|{k}|{q}"] = C.signflip([r[q] for r in w])
        print(k, q, fmt(S[f"E1|{k}|{q}"]))
    S["E1_holm|" + k] = C.holm([S[f"E1|{k}|Dq"]["p"], S[f"E1|{k}|Dch"]["p"]])
    print("  Holm Dq, Dch", S["E1_holm|" + k])
print("\n== E2")
for k, v in G.items():
    w = [r["E2_stim"] for r in v if "E2_stim" in r]
    print(
        k,
        "max MI identity diff %.1e" % max((r["MI_id"] for r in w)),
        "n trials median",
        np.median([r["n"] for r in w]),
    )
    for q in ("MI", "R2f", "R2b", "Dt"):
        S[f"E2|{k}|stim|{q}"] = C.signflip([r[q] for r in w])
        print(" stimulus", q, fmt(S[f"E2|{k}|stim|{q}"]))
    w = [r for r in v if "E2_bg" in r and "E2_stim_matched" in r]
    if w:
        for q in ("MI", "R2f", "R2b", "Dt"):
            a, b = [np.array([r[z][q] for r in w]) for z in ("E2_stim_matched", "E2_bg")]
            S[f"E2|{k}|matched|{q}"] = dict(
                stim=C.signflip(a),
                bg=C.signflip(b),
                diff=C.signflip(a - b),
                tost05=C.tost(a - b, 0.05),
            )
            print(
                "  matched",
                q,
                "stim",
                fmt(S[f"E2|{k}|matched|{q}"]["stim"]),
                "| bg",
                fmt(S[f"E2|{k}|matched|{q}"]["bg"]),
                "| diff",
                fmt(S[f"E2|{k}|matched|{q}"]["diff"]),
                "TOST.05 %.3g" % S[f"E2|{k}|matched|{q}"]["tost05"],
            )
print("\n== F (E1c-2)")
F = {
    "TD": [r for r in R if r["group"] == "TD"],
    "SIB": [r for r in R if r["group"] == "ASD SIBLING"],
}
F["POOLED"] = F["TD"] + F["SIB"]
for k, v in F.items():
    for ch in ("Cz", "Pz"):
        w = [r["F_" + ch] for r in v if r.get("F_" + ch, {}).get("n_iv", 0) >= 150]
        if len(w) < 5:
            print(k, ch, "n", len(w))
            continue
        B = np.array([r["b"] for r in w])
        b = B.mean(1)
        bp = np.array([r["b_plant"] for r in w]).mean(1)
        s = C.signflip(b)
        sp = C.signflip(bp)
        t = B.mean(0) / (B.std(0, ddof=1) / np.sqrt(len(B)))
        rng = np.random.default_rng(20261228)
        mx = []
        for _ in range(5000):
            X = B * rng.choice([-1, 1], len(B))[:, None]
            mx.append(np.max(np.abs(X.mean(0) / (X.std(0, ddof=1) / np.sqrt(len(B))))))
        S[f"F|{k}|{ch}"] = dict(
            **s,
            tost1=C.tost(b, 1.0),
            planted_gain=float((bp - b).mean()),
            planted_p=sp["p"],
            lags=B.mean(0).tolist(),
            t=t.tolist(),
            pmax=float((1 + np.sum(np.array(mx) >= np.abs(t).max())) / 5001),
            iv=float(np.median([r["n_iv"] for r in w])),
        )
        print(
            k,
            ch,
            fmt(s),
            "TOST 1uV %.4g" % S[f"F|{k}|{ch}"]["tost1"],
            "planted gain %.3f p %.3g" % (S[f"F|{k}|{ch}"]["planted_gain"], sp["p"]),
            "lags",
            np.round(B.mean(0), 2),
            "pmax %.3f" % S[f"F|{k}|{ch}"]["pmax"],
            "intervals",
            S[f"F|{k}|{ch}"]["iv"],
        )
json.dump(S, open("results/FIN_summary.json", "w"), indent=1, default=float)
