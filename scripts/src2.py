import json, numpy as np, mne, fin_core as C, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
from v5a import fl
from scipy.signal import detrend, find_peaks
from multiprocessing import Pool

FD = 125.0


def one(a):
    d, s = a
    raw = (
        mne.io.read_raw_brainvision(
            f"data/ds004148/{s}_ses-session1_task-eyesopen_eeg.vhdr", preload=True
        )
        if d == "R1"
        else mne.io.read_raw_edf(
            f"data/ds005385/{s}_ses-1_task-EyesOpen_acq-pre_eeg.edf", preload=True
        )
    )
    fs = raw.info["sfreq"]
    q = int(fs / FD)
    X = lambda c: raw.get_data(picks=[c])[0] * 1000000.0
    m = (X("TP9") + X("TP10")) / 2
    D = lambda x: fl(detrend(x), fs, 30.0)[::q]
    y = D(X("Oz") - m)
    g = C.good_mask(y, FD, 100, 150, edge=20.0)
    if g.sum() < 90 * FD:
        return None
    h = D(X("F7") - X("F8"))
    k = 5
    w = np.convolve(h, np.ones(k) / k, "same")
    st = np.abs(np.r_[w[k:], np.zeros(k)] - np.r_[np.zeros(k), w[:-k]])
    md = 1.4826 * np.median(np.abs(st[g] - np.median(st[g])))
    pk, _ = find_peaks(st, height=np.median(st[g]) + 5 * md, distance=int(0.2 * FD))
    pk = pk[g[pk]]
    n = np.zeros(len(y), bool)
    for p in pk:
        n[p : p + 50] = True
    o = dict(
        d=d,
        s=s,
        oa=C.O2(y, g),
        rate=float(len(pk) / g.sum() * FD),
        amp=float(np.median(st[pk])) if len(pk) else None,
        near=C.O2(y, g & n) if (g & n).sum() > 500 else None,
        far=C.O2(y, g & ~n) if (g & ~n).sum() > 3000 else None,
    )
    E = (
        np.stack([y[p - 25 : p + 75] for p in pk if p > 25 and p + 75 < len(y)])
        if len(pk) > 5
        else None
    )
    if E is not None:
        o["erp"] = (E.mean(0) - E.mean()).tolist()
    return o


if __name__ == "__main__":
    L = [("R1", f"sub-{i:02d}") for i in range(1, 61)] + [
        ("R2", s) for s in open("scripts/ds005385_subjects.txt").read().split()
    ]
    with Pool(2) as p:
        o = [x for x in p.map(one, L, chunksize=2) if x]
    json.dump(o, open("results/SRC2.json", "w"))
    print(len(o))
