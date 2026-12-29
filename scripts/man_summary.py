import json, glob, numpy as np, sys
import fin_core as C

R = [json.load(open(f)) for f in sorted(glob.glob("results/MAN/sub-*.json"))]
S = {}
GR = {"YA": "ds006018", "TD": "TD", "ASD SIBLING": "SIB"}
for g, n in GR.items():
    w = [r["parity"] for r in R if r["group"] == g and "parity" in r]
    print("\n", n, "n", len(w), "dur min", min((x["dur"] for x in w)))
    S[n] = {}
    for k in w[0]["f"]:
        a = np.array([x["f"][k] for x in w])
        b = np.array([x["r"][k] for x in w])
        d = np.abs(a) + np.abs(b)
        d[d == 0] = np.nan
        e = np.nanmedian(np.abs(a - b) / d)
        o = np.nanmedian(np.abs(a + b) / d)
        me = np.nanmax(np.abs(a - b) / d)
        mo = np.nanmax(np.abs(a + b) / d)
        q = C.signflip(b - a)
        S[n][k] = dict(
            e=e,
            o=o,
            emax=me,
            omax=mo,
            fwd=float(np.median(a)),
            rev=float(np.median(b)),
            diff_p=q["p"],
            share_up=float(np.mean(b > a)),
            n=len(a),
        )
        print(
            "  %-18s e %.1e (max %.1e) o %.1e fwd %+.4g rev %+.4g  rev-fwd p %.3g up %.2f"
            % (k, e, me, o, np.median(a), np.median(b), q["p"], np.mean(b > a))
        )
    S[n + "_var"] = {}
    for k in [k for k in R[0]["var"]]:
        v = [r["var"][k] for r in R if r["group"] == g and r["var"].get(k) is not None]
        if len(v) > 5:
            q = C.signflip(v)
            S[n + "_var"][k] = q
            print("  var %-10s %+.5f se %.5f p %.3g n %d" % (k, q["mean"], q["se"], q["p"], q["n"]))
json.dump(S, open("results/MAN_summary.json", "w"), indent=1, default=float)
