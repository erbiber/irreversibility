import sys, os, json, glob, numpy as np, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
import fin_core as C, carr
from scipy.signal import detrend
from multiprocessing import Pool

R = "results/R2"
os.makedirs(R, exist_ok=True)


def full(w, g, fd):
    o = carr.carrier(w, g, fd)
    lo = carr.fir(w, fd, None, 13.0)
    o["OA"] = C.O2(w, g)
    o["inv"] = C.O2(2 * lo - w, g)
    f = o["b_f"]
    k = int(fd)
    hi = w - lo
    b2 = carr.fir(w, fd, 2 * f - 2.5, 2 * f + 2.5) if 2 * f - 2.5 > 13 else None
    gs = g & np.roll(g, k)
    b = carr.fir(hi, fd, max(2 * f - 2.5, 8.0), 2 * f + 2.5)
    o["harm"] = C.O2(w - b + np.roll(b, k), gs)
    r = hi - b
    o["rest"] = C.O2(w - r + np.roll(r, k), gs)
    o["low"] = C.O2(lo, g)
    return o


def one(a):
    s, t = a
    f = f"{R}/{s}_{t}.json"
    if os.path.exists(f):
        return
    raw = mne.io.read_raw_edf(f"data/ds005385/{s}_ses-1_task-{t}_acq-pre_eeg.edf", preload=True)
    raw.pick([c for c in raw.ch_names if c.lower() != "status"])
    raw.set_channel_types({c: "eeg" for c in raw.ch_names})
    fs = raw.info["sfreq"]
    chs = list(raw.ch_names)
    flt = raw.copy().filter(1.0, 30.0, fir_design="firwin").resample(125.0)
    lv = np.log(flt.get_data().var(1) + 1e-30)
    m = np.median(lv)
    mad = 1.4826 * np.median(np.abs(lv - m))
    bad = [c for c, v in zip(chs, lv) if abs(v - m) > 4 * mad and c not in ("Fp1", "Fp2")]
    amp = float(np.median(np.abs(flt.get_data(picks=["Oz"]))) * 1000000.0)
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
    O = dict(s=s, state=t, bad=bad, nx=len(ex), amp=amp, dur=raw.n_times / fs, ch={}, ref={})
    G = lambda L: raw.get_data(picks=L).mean(0)
    fd = fs / 8
    P = lambda x: C.filt(detrend(x * 1000000.0), fs, "zero")[::8]
    refs = dict(
        mastoids=["TP9", "TP10"],
        average=good,
        Cz=["Cz"],
        T7T8=["T7", "T8"],
        local=["POz", "O1", "O2"],
    )
    for c in ("Oz", "Pz"):
        if c not in good:
            continue
        for rn, rl in refs.items():
            if c == "Pz" and rn != "mastoids" or any((q not in good for q in rl)):
                continue
            y = P(G([c]) - G(rl))
            g = C.good_mask(y, fd, 100, 150, edge=20.0)
            sec = float(g.sum() / fd)
            if rn == "mastoids":
                O["ch"][c] = dict(good=sec)
                if sec >= 90:
                    O["ch"][c].update(full(y, g, fd))
                    np.savez(f"{R}/{s}_{t}_{c}.npz", y=y.astype("f4"), g=g)
            if c == "Oz" and sec >= 90:
                lo = carr.fir(y, fd, None, 13.0)
                v, k = carr.swap(y, fd)
                O["ref"][rn] = dict(
                    OA=C.O2(y, g),
                    inv=C.O2(2 * lo - y, g),
                    swap=C.O2(v, g & np.roll(g, k)),
                    K=carr.bisp(y, g, fd)["K"],
                )
    json.dump(O, open(f, "w"))


if __name__ == "__main__":
    L = [
        (s, t)
        for s in open("scripts/ds005385_subjects.txt").read().split()
        for t in ("EyesClosed", "EyesOpen")
    ]
    L = [a for a in L if os.path.exists(f"data/ds005385/{a[0]}_ses-1_task-{a[1]}_acq-pre_eeg.edf")]
    with Pool(2) as p:
        list(p.imap_unordered(one, L))
    print("done", len(L))
