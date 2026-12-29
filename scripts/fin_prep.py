import sys, os, json, glob, time, numpy as np, pandas as pd, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
OUT = "results/FIN"
os.makedirs(OUT, exist_ok=True)
B7 = "data/ds006777"
import re

TARGET = [11, 22, 33, 44, 55]
STANDARD = [10 * a + b for a in range(1, 6) for b in range(1, 6) if a != b]
EOG = [
    "HEOG",
    "VEOG",
    "HEOG_left",
    "HEOG_right",
    "VEOG_lower",
    "heog",
    "veog",
    "EOG",
    "LHEOG",
    "RHEOG",
    "LVEOG",
    "UVEOG",
    "HEL",
    "HER",
    "VEL",
    "VER",
]


def p18(s):
    raw = mne.io.read_raw_brainvision(
        f"data/ds006018/{s}/eeg/{s}_task-visualoddball_eeg.vhdr", preload=True
    )
    fs = raw.info["sfreq"]
    raw.set_channel_types({c: "eog" for c in raw.ch_names if c in EOG})
    raw.set_channel_types({c: "eeg" for c in ("LM", "RM")})
    ref = raw.copy().filter(0.1, 30.0, fir_design="firwin")
    fit = ref.copy().filter(1.0, None, fir_design="firwin")
    ica = mne.preprocessing.ICA(n_components=20, method="fastica", random_state=42, max_iter="auto")
    ica.fit(fit)
    ica.exclude = (
        ica.find_bads_eog(ref)[0] if len(mne.pick_types(ref.info, eeg=False, eog=True)) else []
    )
    nx = len(ica.exclude)
    w = ["Fz", "Pz", "Oz", "LM", "RM"]
    x0 = raw.get_data(picks=w)
    c = ica.apply(raw.copy()).get_data(picks=w)
    f = lambda d: (d[:3] - d[3:].mean(0)) * 1000000.0
    ev, ids = mne.events_from_annotations(raw)
    code = {
        v: int(re.search("(\\d+)\\s*$", q)[1]) if re.search("(\\d+)\\s*$", q) else -1
        for q, v in ids.items()
    }
    kd = np.array([code[v] for v in ev[:, 2]])
    st = np.isin(kd, TARGET + STANDARD)
    k = int(round(fs / 125.0))
    g = lambda a: np.round(a / k).astype(np.int64) * k
    np.savez(
        f"{OUT}/{s}.npz",
        X=f(c).astype(np.float32),
        X0=f(x0).astype(np.float32),
        fs=fs,
        ch=["Fz", "Pz", "Oz"],
        stim=g(ev[st, 0] + int(round(0.02 * fs))),
        stype=np.isin(kd[st], TARGET).astype(int),
        resp=g(np.sort(ev[np.isin(kd, (201, 202)), 0])),
        nx=nx,
        bad=[],
    )
    return f"ok nx={nx}"


def p77(s):
    raw = mne.io.read_raw_bdf(f"{B7}/{s}/eeg/{s}_task-AVSRT_run-01_eeg.bdf", preload=True)
    chs = [c for c in raw.ch_names if not c.startswith("EXG") and c != "Status"][:64]
    raw.pick(chs)
    fs = raw.info["sfreq"]
    raw.set_channel_types({c: "eeg" for c in chs})
    f = raw.copy().filter(1.0, 30.0, fir_design="firwin").resample(128.0)
    lv = np.log(f.get_data().var(1) + 1e-30)
    med = np.median(lv)
    mad = 1.4826 * np.median(np.abs(lv - med))
    bad = [chs[i] for i in np.flatnonzero(np.abs(lv - med) > 4 * mad)]
    bad = [b for b in bad if b not in ("Fp1", "Fp2")]
    good = [c for c in chs if c not in bad]
    f.pick(good)
    raw.pick(good)
    f.set_eeg_reference("average", projection=False)
    raw.set_eeg_reference("average", projection=False)
    ica = mne.preprocessing.ICA(n_components=20, method="fastica", random_state=42, max_iter="auto")
    ica.fit(f)
    ex = set()
    for c in ("Fp1", "Fp2"):
        if c in good:
            ex |= set((int(q) for q in ica.find_bads_eog(f, ch_name=c)[0]))
    ica.exclude = sorted(ex)
    want = ["Fz", "Cz", "Pz", "Oz"]
    have = [c for c in want if c in good]
    X0 = raw.get_data(picks=have) * 1000000.0
    ica.apply(raw)
    X = raw.get_data(picks=have) * 1000000.0
    e = pd.read_csv(f"{B7}/{s}/eeg/{s}_task-AVSRT_run-01_events.tsv", sep="\t")
    typ = {"Auditory_stim": 0, "Visual_stim": 1, "Audiovisual_stim": 2}
    st = e[e.trial_type.isin(typ)].sort_values("sample")
    np.savez(
        f"{OUT}/{s}.npz",
        X=X.astype(np.float32),
        X0=X0.astype(np.float32),
        fs=fs,
        ch=have,
        stim=st["sample"].values.astype(int),
        stype=st.trial_type.map(typ).values.astype(int),
        resp=np.sort(e[e.trial_type == "Response_button"]["sample"].values.astype(int)),
        nx=len(ex),
        bad=bad,
    )
    return f"ok nx={len(ex)} bad={bad}"


if __name__ == "__main__":
    ds, i, k = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    subs = [
        l.strip()
        for l in open(
            "scripts/ds006018_subjects.txt" if ds == "18" else "scripts/ds006777_subjects.txt"
        )
    ]
    for s in subs[i::k]:
        if os.path.exists(f"{OUT}/{s}.npz"):
            continue
        t = time.time()
        try:
            r = (p18 if ds == "18" else p77)(s)
        except Exception as ex:
            r = f"raised {type(ex).__name__}: {ex}"
        print(s, r, "%.0fs" % (time.time() - t), flush=True)
