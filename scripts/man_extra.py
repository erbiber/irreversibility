import json, glob, numpy as np, pandas as pd, sys
import fin_core as C
from scipy.signal import detrend, butter, sosfiltfilt
from scipy import stats as st

R = [json.load(open(f)) for f in sorted(glob.glob("results/FIN/sub-*.json"))]
G = json.load(open("results/FIN_groups.json"))
out = {}
p7 = pd.read_csv("data/ds006777/participants.tsv", sep="\t").set_index("participant_id")
p1 = pd.read_csv("data/ds006018/participants.tsv", sep="\t").set_index("participant_id")
print(p1.columns.tolist()[:12])
print(p1.head(2).to_string()[:600])
for g in ("YA", "TD", "ASD SIBLING"):
    ids = [r["subject"] for r in R if r["group"] == g]
    p = (p1 if g == "YA" else p7).loc[ids]
    a = (
        p["Age_Grouped"].value_counts().to_dict()
        if g == "YA"
        else "%.1f sd %.1f %.1f-%.1f"
        % (p["age"].mean(), p["age"].std(), p["age"].min(), p["age"].max())
    )
    print(
        g,
        len(ids),
        a,
        p[[c for c in p.columns if c.lower() in ("sex", "gender")][0]].value_counts().to_dict(),
    )
    w = [r for r in R if r["group"] == g]
    print(
        "  ICA comps removed median",
        np.median([r["nx"] for r in w]),
        (min((r["nx"] for r in w)), max((r["nx"] for r in w))),
        "good s Pz",
        np.percentile(
            [r["good_s"]["Pz"] for r in w if "Pz" in r["good_s"]], [0, 25, 50, 75, 100]
        ).round(0),
    )
for g, n in (("TD", "TD"), ("ASD SIBLING", "SIB")):
    for c in ("Cz", "Pz"):
        b = np.array(
            [
                np.mean(r["F_" + c]["b"])
                for r in R
                if r["group"] == g and r.get("F_" + c, {}).get("n_iv", 0) >= 150
            ]
        )
        se = b.std(ddof=1) / len(b) ** 0.5
        k = st.t.ppf(0.95, len(b) - 1) * se
        print(
            n,
            c,
            "%.2f [%.2f, %.2f] n %d sd %.2f"
            % (b.mean(), b.mean() - k, b.mean() + k, len(b), b.std(ddof=1)),
        )
nst = []
soa = []
W = {}
for r in R:
    s = r["subject"]
    z = np.load(f"results/FIN/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    t = np.sort(z["stim"]) / fs
    d = np.diff(t)
    d = d[d < 5]
    nst.append((r["group"], len(t), z["X"].shape[1] / fs))
    soa.append((r["group"], d.min(), np.median(d), d.max(), d.std()))
    ch = list(z["ch"])
    if "Oz" not in ch:
        continue
    x = detrend(z["X"].astype(float), axis=1)[ch.index("Oz")]
    y = C.filt(x, fs, "zero")[::4]
    fd = fs / 4
    g = C.good_mask(y, fd, *((100, 150) if r["ds"] == "18" else (150, 200)))
    if g.sum() < 120 * fd:
        continue
    nb = sosfiltfilt(butter(3, [7, 13], "band", fs=fd, output="sos"), y)
    am = np.abs(nb)
    up = nb > 0
    e = np.flatnonzero(up[1:] != up[:-1]) + 1
    L = int(0.16 * fd)
    pk = []
    for a, b in zip(e[:-1], e[1:]):
        if up[a] and a > L and (b + L < len(y)) and g[a - L : b + L].all():
            pk.append(a + np.argmax(y[a:b]))
    pk = np.array([p for p in pk if p - L >= 0 and p + L < len(y)])
    amp = nb[pk]
    pk = pk[amp > np.percentile(amp, 75)]
    seg = y[pk[:, None] + np.arange(-L, L + 1)]
    m = seg.mean(0)
    m = (m - m.mean()) / m.std()
    tt = np.arange(-L, L + 1) / fd * 1000
    W.setdefault(r["group"], []).append(np.interp(np.arange(-150, 151, 4), tt, m).tolist())
D = pd.DataFrame(nst, columns=["g", "n", "dur"])
print(D.groupby("g").median())
S = pd.DataFrame(soa, columns=["g", "min", "med", "max", "sd"])
print(S.groupby("g").median())
json.dump(W, open("results/MAN_wave.json", "w"))
