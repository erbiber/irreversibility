import json, glob, os, numpy as np, fin_core as C, carr, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
from multiprocessing import Pool
from scipy.signal import butter, sosfiltfilt, hilbert, detrend

FD = 125.0


def st(w, g):
    return np.array([C.O2(w, g), C.skd(w, g)])


def bandpart(w, f0, h=2.5):
    return carr.fir(w, FD, max(f0 - h, 2.0), f0 + h)


def one(a):
    k, p = a
    if k == "R1":
        z = np.load(p)
        y = z["Y"][1]
        g = C.good_mask(y, FD, 100, 150, edge=20.0)
        t = os.path.basename(p)[:-4].split("_")[1]
    else:
        z = np.load(p)
        y = z["y"].astype(float)
        g = z["g"]
        t = {"EyesClosed": "eyesclosed", "EyesOpen": "eyesopen"}[
            os.path.basename(p)[:-4].split("_")[1]
        ]
    b = carr.bisp(y, g, FD)
    f = b["f"]
    k1 = int(FD)
    gs = g & np.roll(g, k1)
    o = dict(d=k, t=t, f=f, peak=b["peak"], base=st(y, g).tolist(), same=st(y, gs).tolist())
    bands = {"2f": 2 * f, "2f+5": 2 * f + 5, "1.5f": 1.5 * f, "2f-5": 2 * f - 5}
    for n, f0 in bands.items():
        q = bandpart(y, f0)
        o["inv " + n] = st(y - 2 * q, g).tolist()
        o["del " + n] = st(y - q + np.roll(q, k1), gs).tolist()
        o["pw " + n] = float(q[g].var())
    q = bandpart(y, f)
    o["del f"] = st(y - q + np.roll(q, k1), gs).tolist()
    return o


def ref(s):
    p = f"data/ds005385/{s}_ses-1_task-EyesClosed_acq-pre_eeg.edf"
    raw = mne.io.read_raw_edf(p, preload=True)
    G = lambda L: raw.get_data(picks=L).mean(0) * 1000000.0
    F = lambda x: C.filt(detrend(x), 1000.0, "zero")[::8]
    oz = G(["Oz"])
    m = F(oz - G(["TP9", "TP10"]))
    l = F(oz - G(["POz", "O1", "O2"]))
    g = C.good_mask(m, FD, 100, 150, edge=20.0)
    if g.sum() < 60 * FD:
        return None
    f = carr.bisp(m, g, FD)["f"]
    h = lambda x, f0: hilbert(
        sosfiltfilt(butter(3, [f0 - 1.5, f0 + 1.5], "band", fs=FD, output="sos"), x)
    )
    r = []
    for f0 in (f, 2 * f):
        a, b = (h(m, f0)[g], h(l, f0)[g])
        c = np.mean(b * np.conj(a)) / np.sqrt(np.mean(abs(a) ** 2) * np.mean(abs(b) ** 2))
        r += [abs(c), np.angle(c), np.sqrt(np.mean(abs(b) ** 2) / np.mean(abs(a) ** 2))]
    return r + [C.O2(m, g), C.O2(l, g), C.O2(-l, g)]


if __name__ == "__main__":
    L = [("R1", p) for p in sorted(glob.glob("derived/sig/*.npz"))] + [
        ("R2", p) for p in sorted(glob.glob("results/R2/*_Oz.npz"))
    ]
    with Pool(2) as P:
        o = P.map(one, L, chunksize=4)
        r = [x for x in P.map(ref, open("scripts/ds005385_subjects.txt").read().split()[:60]) if x]
    json.dump(o, open("results/STRESS.json", "w"))
    json.dump(r, open("results/STRESS_ref.json", "w"))
    for d in ("R1", "R2"):
        for t in ("eyesclosed", "eyesopen"):
            w = [x for x in o if x["d"] == d and x["t"] == t]
            print("\n", d, t, len(w))
            for k in (
                "base",
                "inv 2f",
                "inv 2f+5",
                "inv 1.5f",
                "inv 2f-5",
                "same",
                "del 2f",
                "del 2f+5",
                "del 1.5f",
                "del 2f-5",
                "del f",
            ):
                v = np.array([x[k] for x in w])
                a, b = (C.signflip(v[:, 0]), C.signflip(v[:, 1]))
                print(
                    "  %-10s OA %+.5f p %.2g | skew %+.4f p %.2g"
                    % (k, a["mean"], a["p"], b["mean"], b["p"])
                )
            print(
                "   band power",
                {
                    k: round(float(np.median([x["pw " + k] for x in w])), 2)
                    for k in ("2f", "2f+5", "1.5f", "2f-5")
                },
            )
    r = np.array(r)
    print("\nref n", len(r))
    print("coherence alpha, 2f", np.median(r[:, 0]).round(2), np.median(r[:, 3]).round(2))
    for i, n in ((1, "alpha phase local vs mastoid"), (4, "2f phase")):
        m = np.mean(np.exp(1j * r[:, i]))
        print(
            n,
            "mean angle %.0f deg, concentration %.2f, share |angle|>90: %.2f"
            % (np.degrees(np.angle(m)), abs(m), np.mean(abs(r[:, i]) > np.pi / 2)),
        )
    q = abs(r[:, 1]) > np.pi / 2
    print(
        "OA mast/local when alpha flipped",
        r[q, 6].mean(),
        r[q, 7].mean(),
        q.sum(),
        "not flipped",
        r[~q, 6].mean(),
        r[~q, 7].mean(),
        (~q).sum(),
    )
