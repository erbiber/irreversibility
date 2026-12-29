import sys, os, json, glob, numpy as np, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
import fin_core as C, carr
from scipy.signal import detrend
from multiprocessing import Pool

MM = np.arange(0, 4.01, 0.125)


def curve(w, g, fd):
    f = carr.bisp(w, g, fd)["f"]
    lo = carr.fir(w, fd, None, 13.0)
    hi = w - lo
    n = len(w)
    N = n + int(2 * fd)
    H = np.fft.rfft(hi, N)
    fr = np.fft.rfftfreq(N, 1 / fd)
    o = []
    for m in MM:
        t = m / (2 * f)
        h = np.fft.irfft(H * np.exp(-2j * np.pi * fr * t), N)[:n]
        k = int(np.ceil(t * fd))
        gs = g & np.roll(g, k)
        o.append(C.O2(lo + h, gs))
    k = int(fd)
    gs = g & np.roll(g, k)
    sp = {}
    for c in (11.0, 13.0, 15.0, 16.0):
        l = carr.fir(w, fd, None, c)
        sp[str(int(c))] = C.O2(l + np.roll(w - l, k), gs)
    return dict(
        f=f, c=o, one=C.O2(lo + np.roll(hi, k), gs), same=C.O2(w, gs), sp=sp, inv=C.O2(lo - hi, g)
    )


def task(jf):
    D = "results/FIN"
    R = json.load(open(jf))
    s = R["subject"]
    z = np.load(f"{D}/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    X = detrend(z["X"].astype(float), axis=1)
    ch = list(z["ch"])
    fd = fs / 4
    ds = R["ds"]
    O = dict(g=R["group"], s=s)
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
        O[c] = curve(y - C.fir_fit(y, g, ev, None), g, fd)
    return O


def rest(a):
    s, t = a
    ff = f"derived/sig/{s}_{t}.npz"
    if not os.path.exists(ff):
        raw = mne.io.read_raw_brainvision(
            f"data/ds004148/{s}_ses-session1_task-{t}_eeg.vhdr", preload=True
        )
        fs = raw.info["sfreq"]
        chs = list(raw.ch_names)
        flt = raw.copy().filter(1.0, 30.0, fir_design="firwin").resample(125.0)
        lv = np.log(flt.get_data().var(1) + 1e-30)
        m = np.median(lv)
        mad = 1.4826 * np.median(np.abs(lv - m))
        bad = [c for c, v in zip(chs, lv) if abs(v - m) > 4 * mad and c not in ("Fp1", "Fp2")]
        good = [c for c in chs if c not in bad]
        flt.pick(good)
        raw.pick(good)
        ica = mne.preprocessing.ICA(20, method="fastica", random_state=42, max_iter="auto")
        ica.fit(flt)
        ex = set()
        for c in ("Fp1", "Fp2"):
            if c in good:
                ex |= set((int(q) for q in ica.find_bads_eog(flt, ch_name=c)[0]))
        ica.exclude = sorted(ex)
        ica.apply(raw)
        ref = raw.get_data(picks=["TP9", "TP10"]).mean(0)
        want = ["Pz", "Oz"]
        X = detrend((raw.get_data(picks=want) - ref) * 1000000.0, axis=1)
        np.savez(ff, Y=np.stack([C.filt(x, fs, "zero")[::4] for x in X]), fd=fs / 4)
    z = np.load(ff)
    fd = float(z["fd"])
    O = dict(g=t, s=s)
    for c, y in zip(("Pz", "Oz"), z["Y"]):
        O[c] = curve(y, C.good_mask(y, fd, 100, 150, edge=20.0), fd)
    return O


def go(a):
    return task(a) if isinstance(a, str) else rest(a)


if __name__ == "__main__":
    os.makedirs("derived/sig", exist_ok=True)
    L = sorted(glob.glob("results/FIN/sub-*.json")) + [
        (f"sub-{i:02d}", t) for i in range(1, 61) for t in ("eyesopen", "eyesclosed")
    ]
    with Pool(2) as p:
        o = p.map(go, L, chunksize=2)
    json.dump(o, open("results/DELAY.json", "w"))
    P = lambda v: "%+.5f p %.2g" % (lambda q: (q["mean"], q["p"]))(C.signflip(v))
    for g in ("YA", "TD", "ASD SIBLING", "eyesclosed", "eyesopen"):
        for c in ("Pz", "Oz"):
            w = [x[c] for x in o if x["g"] == g and c in x]
            A = np.array([x["c"] for x in w])
            print(
                g,
                c,
                len(w),
                "m0",
                P(A[:, 0]),
                "| .5",
                P(A[:, 4]),
                "| 1",
                P(A[:, 8]),
                "| 1.5",
                P(A[:, 12]),
                "| 2",
                P(A[:, 16]),
                "| 1s",
                P([x["one"] for x in w]),
                "| inverted",
                P([x["inv"] for x in w]),
            )
            print("   curve", (10000.0 * A.mean(0)).round(0).astype(int).tolist())
            print("   splits", {k: P([x["sp"][k] for x in w]) for k in ("11", "13", "15", "16")})
