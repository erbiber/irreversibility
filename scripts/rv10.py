import glob, os, json, numpy as np, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
import fin_core as C, carr, delay
from v5a import fl
from v6a import nb
from scipy.signal import detrend, lfilter
from multiprocessing import Pool

OFF = list(range(-7, 11))


def core(w, g, fd, f=None):
    f = f or carr.bisp(w, g, fd)["f"]
    o = dict(f=f, oa=C.O2(w, g))
    b = nb(w, fd, 2 * f)
    sb = b[g].std()
    for h in (2.0, 3.0):
        o["al%d" % h] = C.O2(w - 2 * nb(w, fd, f, h), g)
    o["sw"] = [
        (
            C.O2(w - 2 * nb(w, fd, 2 * f + k), g)
            if 2 * f + k + 3 < fd / 2 and 2 * f + k - 3 > 0.5
            else None
        )
        for k in OFF
    ]
    for n, k in (("up", 5), ("dn", -5)):
        v = nb(w, fd, 2 * f + k)
        s = sb / v[g].std()
        y = w - v + s * v
        o["H_" + n] = (C.O2(y, g) - C.O2(y - 2 * s * v, g)) / 2
    return o


def loc(w, g, fd, f):
    b = nb(w, fd, 2 * f)
    return [C.O2(w, g), C.O2(w - 2 * b, g)]


def task(j):
    delay.curve = core
    r = delay.task(j)
    if not r or "Oz" not in r:
        return r
    s = r["s"]
    z = np.load(f"results/FIN/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    ds = json.load(open(j))["ds"]
    f = r["Oz"]["f"]
    fd = fs / 4
    if ds == "18":
        raw = mne.io.read_raw_brainvision(
            glob.glob(f"data/ds006018/**/{s}*.vhdr", recursive=True)[0], preload=True
        )
    else:
        raw = mne.io.read_raw_bdf(
            f"data/ds006777/{s}/eeg/{s}_task-AVSRT_run-01_eeg.bdf", preload=True
        )
    X = lambda c: raw.get_data(picks=[c])[0] * 1000000.0
    i = list(z["ch"]).index("Oz")
    y = C.filt(detrend(z["X"][i].astype(float)), fs, "zero")[::4]
    g = C.good_mask(y, fd, *((100, 150) if ds == "18" else (150, 200)))
    r["chk"] = [raw.n_times - z["X"].shape[1], raw.info["sfreq"] - fs]
    ty = z["stype"].astype(int)
    sd = np.round(z["stim"] / 4).astype(int)
    rd = np.round(z["resp"] / 4).astype(int)
    ev = [
        (sd[ty == q], np.arange(int((1.2 if ds == "18" else 1.5) * fd))) for q in np.unique(ty)
    ] + ([(rd, np.arange(int(-0.3 * fd), int(0.8 * fd)))] if len(rd) > 10 else [])
    for n, L in (("o12", ["O1", "O2"]), ("po", ["POz", "O1", "O2"])):
        if any((c not in raw.ch_names or c in list(z["bad"]) for c in L + ["Oz"])):
            continue
        w = C.filt(detrend(X("Oz") - np.mean([X(c) for c in L], 0)), fs, "zero")[::4]
        w = w[: len(g)]
        r["loc_" + n] = loc(w - C.fir_fit(w, g, ev, None), g, fd, f)
    return r


def rest(p):
    d, s, t = os.path.basename(p)[:-4].split("_")
    z = np.load(p)
    X = dict(zip(z["ch"], z["X"].astype(float)))
    fs = float(z["fs"])
    o = dict(d=d, s=s, t=t.lower()[4:])
    if any((c not in X for c in ("Oz", "TP9", "TP10"))):
        return None
    m = (X["TP9"] + X["TP10"]) / 2
    D = lambda x, hi=30.0, q=int(fs / 125): fl(detrend(x), fs, hi)[::q]
    y = D(X["Oz"] - m)
    g = C.good_mask(y, 125.0, 100, 150, edge=20.0)
    if g.sum() < 90 * 125:
        return None
    o["Oz"] = core(y, g, 125.0)
    f = o["Oz"]["f"]
    for n, L in (("o12", ["O1", "O2"]), ("po", ["POz", "O1", "O2"])):
        if all((c in X for c in L)):
            o["loc_" + n] = loc(D(X["Oz"] - np.mean([X[c] for c in L], 0)), g, 125.0, f)
    g2 = np.repeat(g, 2)
    q2 = int(fs / 250)
    for n, x in (("oz45", X["Oz"] - m),) + (
        (("p45", X["P4"] - X["O2"]),) if "P4" in X and "O2" in X else ()
    ):
        w = D(x, 45.0, q2)
        k = min(len(w), len(g2))
        o[n] = C.O2(w[:k], g2[:k], 2)
    return o


def go(p):
    return rest(p) if p.endswith(".npz") else task(p)


if __name__ == "__main__":
    rng = np.random.default_rng(4)
    S = []
    for _ in range(20):
        x = lfilter(
            [1],
            [1, -2 * 0.985 * np.cos(2 * np.pi * 10 / 125), 0.985**2],
            rng.standard_normal(50000),
        )
        x /= x.std()
        from scipy.signal import hilbert

        h = hilbert(x)
        y = (
            x
            + 0.25 * np.imag(h**2) / abs(h).mean()
            + 0.15 * rng.standard_normal(50000).cumsum() * 0
            + 0.1 * rng.standard_normal(50000)
        )
        y = fl(y, 125.0, 30.0)
        S.append(core(y, np.ones(50000, bool), 125.0))
    print(
        "sim oa %.2f al2 %.2f al3 %.2f"
        % tuple((100 * np.mean([s[k] for s in S]) for k in ("oa", "al2", "al3"))),
        "sweep",
        (100 * np.mean([[np.nan if v is None else v for v in s["sw"]] for s in S], 0))
        .round(1)
        .tolist(),
    )
    L = sorted(glob.glob("results/FIN/sub-*.json")) + sorted(glob.glob("derived/v5/*.npz"))
    with Pool(2) as P:
        o = [x for x in P.imap(go, L, chunksize=2) if x]
    json.dump(o, open("results/RV10.json", "w"), default=float)
    print(len(o))
