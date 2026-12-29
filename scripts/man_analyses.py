import sys, os, glob, json, numpy as np, warnings

warnings.filterwarnings("ignore")
import fin_core as C, mne
from scipy.signal import detrend, fftconvolve
import parity_measures as _pm

ns = vars(_pm)
from sklearn.cluster import KMeans

D = "results/FIN"
OUT = "results/MAN"
os.makedirs(OUT, exist_ok=True)
H = {}


def fir(x, fs, lo, hi):
    if (fs, lo, hi) not in H:
        H[fs, lo, hi] = mne.filter.create_filter(
            np.zeros(int(100 * fs)), fs, lo, hi, fir_design="firwin", phase="zero"
        )
    h = H[fs, lo, hi]
    return fftconvolve(x, h)[(len(h) - 1) // 2 :][: len(x)]


def te(y, x, p=10):
    Y = np.lib.stride_tricks.sliding_window_view(y, p + 1)
    X = np.lib.stride_tricks.sliding_window_view(x, p + 1)
    t = Y[:, p]
    o = np.column_stack([Y[:, :p], np.ones(len(t))])
    f = np.column_stack([o, X[:, :p]])
    r = lambda A: np.mean((t - A @ np.linalg.lstsq(A, t, rcond=None)[0]) ** 2)
    return float(0.5 * np.log(r(o) / r(f)))


def parity(Y, fs, lab):
    x = Y[0]
    n60 = int(60 * fs)
    mid = len(x) // 2
    s60 = x[mid - n60 // 2 : mid - n60 // 2 + n60]
    Z = (Y - Y.mean(1, keepdims=True)) / Y.std(1, keepdims=True)
    T = 4
    Ct = Z[:, :-T] @ Z[:, T:].T / Z.shape[1]
    c = np.bincount(lab, minlength=8)
    j = np.argsort(c)[-2:]
    a, b = (min(j), max(j))
    u = ns
    return dict(
        EP_states=u["ep_markov"](lab),
        INSIDEOUT=float(np.sum((Ct - Ct.T) ** 2)),
        ordinal_two_sided=u["zanin"](x, fs),
        EP_ordinal=u["ep_markov"](u["_codes"](x, False)),
        variance=u["var"](x),
        spec_ent=u["spec_ent"](x, fs),
        perm_ent=u["pe"](x, True),
        LZ76=u["lz"](s60),
        SampEn=u["sampen"](s60),
        MSE3=u["mse"](s60, 3),
        pf_MI=u["pastfut_mi"](x[: len(x) // int(0.25 * fs) * int(0.25 * fs)], fs),
        TE_Fz_Pz=te(x, Y[1]),
        flux=float(
            np.sum((lab[:-1] == a) & (lab[1:] == b)) - np.sum((lab[:-1] == b) & (lab[1:] == a))
        )
        / len(lab),
        NR_Pz_Fz=float(Ct[0, 1] - Ct[1, 0]),
        O2=u["o2"](x),
        skew=u["skew_d"](x),
        lin_dirpred=u["dirpred"](x),
    )


i, k = (int(sys.argv[1]), int(sys.argv[2]))
for jf in sorted(glob.glob(D + "/sub-*.json"))[i::k]:
    R = json.load(open(jf))
    s = R["subject"]
    f = f"{OUT}/{s}.json"
    if R["status"] != "ok" or os.path.exists(f):
        continue
    z = np.load(f"{D}/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    X = detrend(z["X"].astype(float), axis=1)
    X0 = detrend(z["X0"].astype(float), axis=1)
    ch = list(z["ch"])
    fd = fs / 4
    ds = R["ds"]
    amp = (100, 150) if ds == "18" else (150, 200)
    O = dict(subject=s, group=R["group"])
    cs = [c for c in ("Pz", "Fz", "Oz") if c in ch]
    Yd = np.stack([C.filt(X[ch.index(c)], fs, "zero")[::4] for c in cs])
    g = C.good_mask(Yd[0], fd, *amp)
    if len(cs) == 3:
        Y = Yd[:, g][:, : int(300 * fd)]
        Zs = ((Y - Y.mean(1, keepdims=True)) / Y.std(1, keepdims=True)).T
        lab = KMeans(8, n_init=4, random_state=0).fit_predict(Zs)
        O["parity"] = dict(
            f=parity(Y, fd, lab),
            r=parity(Y[:, ::-1].copy(), fd, lab[::-1].copy()),
            dur=Y.shape[1] / fd,
        )
    ty = z["stype"].astype(int)
    sd = np.round(z["stim"] / 4).astype(int)
    rd = np.round(z["resp"] / 4).astype(int)
    ev = [
        (sd[ty == q], np.arange(int((1.2 if ds == "18" else 1.5) * fd))) for q in np.unique(ty)
    ] + ([(rd, np.arange(int(-0.3 * fd), int(0.8 * fd)))] if len(rd) > 10 else [])
    xp = X[ch.index("Pz")]
    y = Yd[0]
    res = y - C.fir_fit(y, g, ev, None)
    V = {}
    V["main"] = C.O2(res, g)
    y0 = C.filt(X0[ch.index("Pz")], fs, "zero")[::4]
    g0 = C.good_mask(y0, fd, *amp)
    V["no_ICA"] = C.O2(y0, g0) if g0.sum() > 60 * fd else None
    gn = np.zeros(len(y), bool)
    e = int(40 * fd)
    gn[e:-e] = True
    V["no_mask"] = C.O2(y, gn)
    gh = C.good_mask(y, fd, amp[0] / 2, amp[1] / 2)
    V["half_thr"] = C.O2(res, gh) if gh.sum() > 60 * fd else None
    yn = C.filt(xp, fs, "zero")
    V["grid2"] = C.O2(yn[2::4][: len(g)], g[: len(yn[2::4])])
    V["hp1"] = C.O2(fir(xp, fs, 1.0, 30.0)[::4], g)
    far = g.copy()
    for q in sd:
        far[max(0, q - int(0.1 * fd)) : q + int(1.0 * fd)] = False
    V["far"] = C.O2(y, far) if far.sum() > 30 * fd else None
    for nm, lo, hi in (
        ("b7_13", 7.0, 13.0),
        ("b13_30", 13.0, 30.0),
        ("b7_30", 7.0, 30.0),
        ("lp13", 0.1, 13.0),
    ):
        V[nm] = C.O2(fir(xp, fs, lo, hi)[::4], g)
    if "Oz" in ch:
        yo = Yd[cs.index("Oz")]
        go = C.good_mask(yo, fd, *amp)
        for nm, lo, hi in (
            ("Oz_b7_13", 7.0, 13.0),
            ("Oz_b13_30", 13.0, 30.0),
            ("Oz_b7_30", 7.0, 30.0),
        ):
            V[nm] = (
                C.O2(fir(X[ch.index("Oz")], fs, lo, hi)[::4], go) if go.sum() > 60 * fd else None
            )
    O["var"] = V
    json.dump(O, open(f, "w"), default=float)
    print(s, flush=True)
