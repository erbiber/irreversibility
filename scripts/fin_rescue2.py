import sys, glob, json, re, numpy as np
import fin_core as C, mne
from scipy.signal import detrend, butter, sosfiltfilt
from scipy.stats import spearmanr, binomtest

D = "results/FIN"


def rise(w, g, fd):
    nb = sosfiltfilt(butter(3, [7, 13], "band", fs=fd, output="sos"), w)
    w4 = np.interp(np.arange(0, len(w) - 1, 0.25), np.arange(len(w)), w)
    s = nb > 0
    ch = np.flatnonzero(s[1:] != s[:-1]) + 1
    ex = []
    for a, b in zip(ch[:-1], ch[1:]):
        if not g[a : b + 1].all():
            ex.append(None)
            continue
        seg = w4[4 * a : 4 * b - 3]
        ex.append((4 * a + (np.argmax(seg) if s[a] else np.argmin(seg)), bool(s[a])))
    R, F = ([], [])
    for x, y in zip(ex[:-1], ex[1:]):
        if x and y and (0 < y[0] - x[0] < 4 * fd / 6):
            (F if x[1] else R).append(y[0] - x[0])
    return np.mean(R) / (np.mean(R) + np.mean(F)) - 0.5


def Q(u, g, k):
    a, b = (u[:-k], u[k:])
    m = g[:-k] & g[k:]
    return float(np.mean((a**3 * b - a * b**3)[m]))


o_ = []
for jf in sorted(glob.glob(D + "/sub-*.json")):
    R = json.load(open(jf))
    s = R["subject"]
    z = np.load(f"{D}/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    X = detrend(z["X"].astype(float), axis=1)
    X0 = detrend(z["X0"].astype(float), axis=1)
    ch = list(z["ch"])
    fd = fs / 4
    ds = R["ds"]
    O = dict(g=R["group"])
    ty = z["stype"].astype(int)
    sd = np.round(z["stim"] / 4).astype(int)
    rd = np.round(z["resp"] / 4).astype(int)
    ev = [
        (sd[ty == q], np.arange(int((1.2 if ds == "18" else 1.5) * fd))) for q in np.unique(ty)
    ] + ([(rd, np.arange(int(-0.3 * fd), int(0.8 * fd)))] if len(rd) > 10 else [])
    for c in ("Pz", "Oz"):
        if c not in ch:
            continue
        i = ch.index(c)
        y = C.filt(X[i], fs, "zero")[::4]
        g = C.good_mask(y, fd, *((100, 150) if ds == "18" else (150, 200)))
        if g.sum() < 120 * fd:
            continue
        w = y - C.fir_fit(y, g, ev, None)
        k = int(round(0.064 * fd))
        zs = lambda v, cl: np.clip((v - v[g].mean()) / v[g].std(), -cl, cl)
        q = dict(O2=C.O2(w, g))
        f, b = (rise(w, g, fd), rise(w[::-1], g[::-1], fd))
        q["rise_odd"] = (f - b) / 2
        q["rise_bias"] = (f + b) / 2
        hp = mne.filter.filter_data(w, fd, 1.0, None, fir_design="firwin")
        raw = C.filt(X0[i], fs, "zero")[::4]
        q["Q64"] = Q(zs(w, 5), g, k)
        q["Q64rev"] = Q(zs(w, 5)[::-1], g[::-1], k)
        q["Q64neg"] = Q(zs(-w, 5), g, k)
        q["Q64_1Hz"] = Q(zs(hp, 5), g, k)
        q["Q64_clip3"] = Q(zs(w, 3), g, k)
        q["Q64_noICA"] = Q(zs(raw, 5), g, k)
        al = sosfiltfilt(butter(3, 13, "low", fs=fd, output="sos"), w)
        q["Q64_lp13"] = Q(zs(al, 5), g, k)
        n = np.flatnonzero(g)
        h = n[len(n) // 2]
        g1, g2 = (g.copy(), g.copy())
        g1[h:] = 0
        g2[:h] = 0
        q["Q64_h1"], q["Q64_h2"] = (Q(zs(w, 5), g1, k), Q(zs(w, 5), g2, k))
        O[c] = q
    o_.append(O)
json.dump(o_, open("results/FIN_rescue2.json", "w"))
p = lambda v: "%+.5f se %.5f p %.3g" % (lambda q: (q["mean"], q["se"], q["p"]))(C.signflip(v))
for g in ("YA", "TD", "ASD SIBLING"):
    for c in ("Pz", "Oz"):
        w = [o[c] for o in o_ if o["g"] == g and c in o]
        print(
            "\n",
            g,
            c,
            len(w),
            "identities",
            max((abs(x["Q64"] + x["Q64rev"]) for x in w)),
            max((abs(x["Q64"] - x["Q64neg"]) for x in w)),
        )
        for k in (
            "Q64",
            "Q64_1Hz",
            "Q64_clip3",
            "Q64_noICA",
            "Q64_lp13",
            "Q64_h1",
            "Q64_h2",
            "rise_odd",
            "rise_bias",
        ):
            print("  %-10s" % k, p([x[k] for x in w]))
        a = np.array([x["Q64"] for x in w])
        r = spearmanr([x["O2"] for x in w], [x["rise_odd"] for x in w])
        b = binomtest(int(sum(a > 0)), len(a), 0.5)
        ci = b.proportion_ci()
        print(
            "  share Q64>0 %.2f [%.2f, %.2f] p %.3g; O2 vs rise_odd rho %.2f p %.1g"
            % (np.mean(a > 0), ci.low, ci.high, b.pvalue, *r)
        )
