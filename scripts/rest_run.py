import sys, os, json, glob, numpy as np, mne, warnings

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
import fin_core as C, carr
from scipy.signal import detrend
from multiprocessing import Pool

RAW = "data/ds004148"
OUT = "results/R1"
os.makedirs(OUT, exist_ok=True)


def io(Z, g, T=4):
    Z = Z[:, g]
    Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
    A = Z[:, :-T] @ Z[:, T:].T / Z.shape[1]
    return float(np.sum((A - A.T) ** 2))


def one(a):
    s, t = a
    f = f"{OUT}/{s}_{t}.json"
    if os.path.exists(f):
        return
    raw = mne.io.read_raw_brainvision(f"{RAW}/{s}_ses-session1_task-{t}_eeg.vhdr", preload=True)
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
    O = dict(s=s, state=t, bad=bad, nx=len(ex), dur=raw.n_times / fs, ch={})
    if "TP9" in good and "TP10" in good:
        ref = raw.get_data(picks=["TP9", "TP10"]).mean(0)
        want = [c for c in ("Fz", "Cz", "CPz", "Pz", "POz", "Oz", "O1", "O2") if c in good]
        X = detrend((raw.get_data(picks=want) - ref) * 1000000.0, axis=1)
        fd = fs / 4
        Y = {c: C.filt(x, fs, "zero")[::4] for c, x in zip(want, X)}
        M = {c: C.good_mask(y, fd, 100, 150, edge=20.0) for c, y in Y.items()}
        rng = np.random.default_rng(20261228 + int(s[4:]))
        for c in want:
            o = dict(good=float(M[c].sum() / fd))
            if o["good"] >= 100:
                if c in ("Pz", "Oz"):
                    o.update(carr.carrier(Y[c], M[c], fd))
                    F = np.fft.rfft(Y[c] - Y[c].mean())
                    fl = []
                    for _ in range(5):
                        sg = np.fft.irfft(
                            np.abs(F) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(F))), len(Y[c])
                        )
                        fl.append(carr.irr(sg, M[c]))
                    o["EP_floor"] = float(np.mean(fl))
                else:
                    o["O2"] = C.O2(Y[c], M[c])
            O["ch"][c] = o
        cs = [c for c in ("Pz", "Fz", "Oz") if c in want]
        if len(cs) == 3:
            g = np.all([M[c] for c in cs], 0)
            if g.sum() >= 100 * fd:
                Z = np.stack([Y[c] for c in cs])
                sw = [carr.swap(z, fd) for z in Z]
                gs = g & np.roll(g, sw[0][1])
                O["IO_same"] = io(Z, gs)
                O["IO_swap"] = io(np.stack([q[0] for q in sw]), gs)
    json.dump(O, open(f, "w"))
    return s


if __name__ == "__main__":
    L = [(f"sub-{i:02d}", t) for i in range(1, 61) for t in ("eyesopen", "eyesclosed")]
    with Pool(2) as p:
        list(p.imap_unordered(one, L))
    print("done")
