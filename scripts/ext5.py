import os, sys, numpy as np, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
from multiprocessing import Pool
from scipy.signal import detrend

OUT = "derived/v5"
os.makedirs(OUT, exist_ok=True)
W = [
    "Oz",
    "Pz",
    "POz",
    "O1",
    "O2",
    "PO7",
    "PO8",
    "P3",
    "P4",
    "Cz",
    "Fz",
    "C3",
    "C4",
    "T7",
    "T8",
    "TP9",
    "TP10",
    "P7",
    "P8",
    "F3",
    "F4",
]


def one(a):
    d, s, t = a
    f = f"{OUT}/{d}_{s}_{t}.npz"
    if os.path.exists(f):
        return
    raw = (
        mne.io.read_raw_brainvision(
            f"data/ds004148/{s}_ses-session1_task-{t}_eeg.vhdr", preload=True
        )
        if d == "R1"
        else mne.io.read_raw_edf(f"data/ds005385/{s}_ses-1_task-{t}_acq-pre_eeg.edf", preload=True)
    )
    raw.pick([c for c in raw.ch_names if c.lower() != "status"])
    raw.set_channel_types({c: "eeg" for c in raw.ch_names})
    chs = list(raw.ch_names)
    fs = raw.info["sfreq"]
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
    X = raw.get_data() * 1000000.0
    av = X.mean(0)
    w = [c for c in W if c in good]
    np.savez(
        f,
        X=np.vstack([X[[good.index(c) for c in w]], av]).astype("f4"),
        ch=w + ["AVG"],
        fs=fs,
        nbad=len(bad),
    )


if __name__ == "__main__":
    L = [("R1", f"sub-{i:02d}", t) for i in range(1, 61) for t in ("eyesclosed", "eyesopen")] + [
        ("R2", s, t)
        for s in open("scripts/ds005385_subjects.txt").read().split()
        for t in ("EyesClosed", "EyesOpen")
    ]
    with Pool(2) as p:
        list(p.imap_unordered(one, L))
        print("done")
