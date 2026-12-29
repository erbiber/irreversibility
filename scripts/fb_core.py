import numpy as np, mne
from scipy.signal import butter, sosfilt

mne.set_log_level("ERROR")
import parity_measures as _pm

_ns = vars(_pm)
o2, skew_d, dirpred, ep_markov, _codes = (
    _ns["o2"],
    _ns["skew_d"],
    _ns["dirpred"],
    _ns["ep_markov"],
    _ns["_codes"],
)
FS = 500.0


def mne_f(x, phase):
    return mne.filter.filter_data(
        x[None].astype(np.float64), FS, 0.1, 30.0, fir_design="firwin", phase=phase, verbose=False
    )[0]


def hw(x, order):
    return sosfilt(butter(order, 140.0, fs=FS, output="sos"), x)


CHAINS = {
    "none": lambda x: x,
    "ZP": lambda x: mne_f(x, "zero"),
    "MP": lambda x: mne_f(x, "minimum"),
    "HW2": lambda x: mne_f(hw(x, 2), "minimum"),
    "HW5": lambda x: mne_f(hw(x, 5), "minimum"),
}


def stats(y):
    return dict(O2=o2(y), skew=skew_d(y), dp=dirpred(y), EP=ep_markov(_codes(y, False)))


def AB(x, chain, seg=None):
    F = CHAINS[chain]
    fx = F(x)
    fr = F(x[::-1].copy())[::-1]
    if seg is not None:
        fx, fr = (fx[seg[0] : seg[1]], fr[seg[0] : seg[1]])
    fx, fr = (fx[::4], fr[::4])
    a = stats(fx)
    b = stats(fr[::-1].copy())
    return (a, b)


def iaaft(x, rng, it=100):
    s = np.sort(x)
    amp = np.abs(np.fft.rfft(x))
    y = rng.permutation(x)
    for _ in range(it):
        Y = np.fft.rfft(y)
        y = np.fft.irfft(amp * np.exp(1j * np.angle(Y)), len(x))
        y = s[np.argsort(np.argsort(y))]
    return y
