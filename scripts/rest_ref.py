import os, json, numpy as np, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
import fin_core as C, carr
from scipy.signal import detrend
from multiprocessing import Pool

RAW = "data/ds004148"
OUT = "derived/ref"
os.makedirs(OUT, exist_ok=True)


def one(a):
    s, t = a
    r0 = json.load(open(f"results/R1/{s}_{t}.json"))
    raw = mne.io.read_raw_brainvision(f"{RAW}/{s}_ses-session1_task-{t}_eeg.vhdr", preload=True)
    fs = 500.0
    raw.pick([c for c in raw.ch_names if c not in r0["bad"]])
    D = raw.get_data() * 1000000.0
    ch = raw.ch_names
    o = {}
    x = D[ch.index("Oz")]
    m = lambda L: np.mean([D[ch.index(c)] for c in L if c in ch], 0)
    for n, ref in (
        ("mastoids", m(["TP9", "TP10"])),
        ("average", D.mean(0)),
        ("Cz", m(["Cz"])),
        ("T7T8", m(["T7", "T8"])),
        ("local", m(["POz", "O1", "O2"])),
    ):
        y = C.filt(detrend(x - ref), fs, "zero")[::4]
        g = C.good_mask(y, 125.0, 100, 150, edge=20.0)
        if g.sum() < 100 * 125:
            continue
        v, k = carr.swap(y, 125.0)
        gs = g & np.roll(g, k)
        o[n] = [C.O2(y, gs), C.O2(v, gs)]
    json.dump(dict(s=s, t=t, o=o), open(f"{OUT}/{s}_{t}.json", "w"))


if __name__ == "__main__":
    L = [(f"sub-{i:02d}", t) for i in range(1, 61) for t in ("eyesopen", "eyesclosed")]
    with Pool(2) as p:
        list(p.imap_unordered(one, L))
    import glob

    R = [json.load(open(f)) for f in glob.glob(OUT + "/*.json")]
    S = {}
    for t in ("eyesclosed", "eyesopen"):
        for n in ("mastoids", "average", "Cz", "T7T8", "local"):
            v = np.array([r["o"][n] for r in R if r["t"] == t and n in r["o"]])
            a, b = (C.signflip(v[:, 0]), C.signflip(v[:, 1]))
            S[f"{t}|{n}"] = dict(o=a, s=b)
            print(
                t,
                n,
                "%+.5f p %.2g n %d | shifted %+.5f p %.2g"
                % (a["mean"], a["p"], len(v), b["mean"], b["p"]),
            )
    json.dump(S, open("results/REST_ref.json", "w"))
