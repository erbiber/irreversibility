import sys, os, json, time, glob, numpy as np
import fin_core as C
from scipy.signal import detrend
from scipy.interpolate import interp1d

D = "results/FIN"
IDX = json.load(open("results/FIN_groups.json"))
ramp = lambda l: np.where((l >= -0.5) & (l < 0), 2 * (l + 0.5) / 0.5, 0.0)


def erpJ(E, sel):
    m = E[sel].mean(0)
    m = m - m.mean()
    L = len(m) // 2
    return float(np.mean(m[L + 1 :] ** 2) - np.mean(m[:L] ** 2))


def one(s, ds):
    z = np.load(f"{D}/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    X = detrend(z["X"].astype(float), axis=1)
    ch = list(z["ch"])
    k = 4
    fd = fs / k
    amp, ptp = (100, 150) if ds == "18" else (150, 200)
    stim, stype, resp = (z["stim"].astype(int), z["stype"].astype(int), z["resp"].astype(int))
    o = np.argsort(stim)
    stim, stype = (stim[o], stype[o])
    sd, rd = (np.round(stim / k).astype(int), np.round(resp / k).astype(int))
    R = dict(subject=s, ds=ds, group=IDX[s], nx=int(z["nx"]), ch=ch)
    rng = np.random.default_rng(20261228 + int(s[4:]))
    zp = np.stack([C.filt(x, fs, "zero")[::k] for x in X])
    n = zp.shape[1]
    M = {c: C.good_mask(zp[i], fd, amp, ptp) for i, c in enumerate(ch)}
    R["good_s"] = {c: float(M[c].sum() / fd) for c in ch}
    if "Pz" not in ch:
        R["status"] = "no_Pz"
    else:
        R["status"] = "ok" if R["good_s"]["Pz"] >= 120 else "short"
    ev = [
        (sd[stype == q], np.arange(int((1.2 if ds == "18" else 1.5) * fd)))
        for q in np.unique(stype)
    ] + ([(rd, np.arange(int(-0.3 * fd), int(0.8 * fd)))] if len(rd) > 10 else [])
    RX, rz = ([], [])
    for i, c in enumerate(ch):
        if M[c].sum() < 60 * fd:
            RX.append(X[i])
            rz.append(zp[i])
            continue
        p = C.fir_fit(zp[i], M[c], ev, None)
        rz.append(zp[i] - p)
        RX.append(
            X[i]
            - interp1d(np.arange(n) * k, p, bounds_error=False, fill_value=0.0, kind="cubic")(
                np.arange(X.shape[1])
            )
        )
    RX = np.stack(RX)
    rz = np.stack(rz)
    for c in [c for c in ("Pz", "Cz") if c in ch and M[c].sum() >= 120 * fd]:
        i = ch.index(c)
        q = {}
        for nm, x in (("clean", X[i]), ("resid", RX[i])):
            for ph in ("minimum", "zero"):
                q[f"{nm}|{ph}"] = C.AB(x, M[c], fs, ph)
        q["resid_hw|minimum"] = C.AB(C.hw5(RX[i], fs), M[c], fs, "minimum")
        R["C2_" + c] = q
    if R["status"] == "ok":
        i = ch.index("Pz")
        y, g = (zp[i], M["Pz"])
        r = {}
        L = int(round(0.5 * fd))
        lag = np.arange(-L, L + 1)
        ok = np.lib.stride_tricks.sliding_window_view(g, 2 * L + 1).all(1)
        ev_ok = lambda a: a[(a - L >= 0) & (a + L < n)][ok[a[(a - L >= 0) & (a + L < n)] - L]]
        a = ev_ok(sd)
        E = y[a[:, None] + lag]
        r["n_ev"] = len(a)
        r["J"] = erpJ(E, slice(None))
        yr = y[::-1]
        ar = n - 1 - a
        r["J_rev"] = erpJ(yr[ar[:, None] + lag], slice(None))
        r["erp"] = E.mean(0).tolist()
        f = np.flatnonzero(g)
        span = f[-1] - f[0]
        js = []
        for _ in range(200):
            b = ev_ok(
                np.sort((sd - f[0] + rng.integers(int(5 * fd), span - int(5 * fd))) % span + f[0])
            )
            js.append(erpJ(y[b[:, None] + lag], slice(None)) if len(b) > 20 else np.nan)
        r["J_shift_pos"] = float(np.nanmean(np.array(js) > 0))
        r["curve"] = {
            str(m): float(np.mean([erpJ(E, rng.choice(len(a), m, False)) > 0 for _ in range(100)]))
            for m in (5, 10, 20, 50, 100, 200)
            if m <= len(a)
        }
        r["O2_resid_zero"] = R["C2_Pz"]["resid|zero"]["O2"]["A"]
        r["O2_clean_zero"] = R["C2_Pz"]["clean|zero"]["O2"]["A"]
        R["D"] = r
        cs = [c for c in ("Pz", "Fz", "Oz") if c in ch and M[c].sum() >= 120 * fd]
        gg = np.all([M[c] for c in cs], 0)[::2]
        if len(cs) == 3 and gg.sum() > 60 * fd:
            R["E1"] = C.dirpred(np.stack([rz[ch.index(c)][::2] for c in cs]), gg, 0)
        yn = C.filt(X[i], fs, "zero")
        gn = np.repeat(g, k)[: len(yn)]
        gn = np.pad(gn, (0, len(yn) - len(gn)))

        def bins(an, lo, hi, m):
            e = np.round(np.linspace(lo, hi, m + 1) * fs).astype(int)
            return np.stack(
                [yn[an[:, None] + np.arange(e[j], e[j + 1])].mean(1) for j in range(m)], 1
            )

        def usable(an):
            an = an[(an > 0) & (an + 0.6 * fs < len(yn))]
            return np.array([q for q in an if gn[q : q + int(0.6 * fs) + 1].all()], int)

        def dem(V, t):
            V = V.copy()
            [V.__setitem__(t == u, V[t == u] - V[t == u].mean(0)) for u in np.unique(t)]
            return V

        us = usable(stim)
        ty = stype[np.searchsorted(stim, us)]
        keep = np.isin(ty, [u for u in np.unique(ty) if (ty == u).sum() >= 15])
        us, ty = (us[keep], ty[keep])
        if len(us) >= 60:
            e, l = (dem(bins(us, 0, 0.15, 5), ty), dem(bins(us, 0.3, 0.6, 5), ty))
            R["E2_stim"] = dict(
                n=len(us),
                **C.trial(e, l, rng),
                MI_id=abs(C.gmi(e, l) - C.gmi(l[:, ::-1], e[:, ::-1])),
            )
        if ds == "77":
            iv = np.diff(stim) / fs
            q = np.flatnonzero((iv >= 1.8 + 0.02) & (iv < 3.3))
            bg = np.array([int(stim[j] + fs * rng.uniform(1.2, iv[j] - 0.6 - 0.01)) for j in q])
            u = usable(bg)
            tb = stype[q][np.isin(bg, u)]
            if len(u) >= 60 and len(us) >= len(u) * 0.8 and (len(tb) == len(u)):
                e, l = (dem(bins(u, 0, 0.15, 5), tb), dem(bins(u, 0.3, 0.6, 5), tb))
                m = min(len(u), len(us))
                R["E2_bg"] = dict(n=len(u), **C.trial(e[:m], l[:m], rng))
                w = []
                for _ in range(20):
                    j = rng.choice(len(us), m, False)
                    w.append(
                        C.trial(
                            dem(bins(us[j], 0, 0.15, 5), ty[j]),
                            dem(bins(us[j], 0.3, 0.6, 5), ty[j]),
                            rng,
                            20,
                        )
                    )
                R["E2_stim_matched"] = {q: float(np.mean([v[q] for v in w])) for q in w[0]}
    if ds == "77":
        for c in [c for c in ("Cz", "Pz") if c in ch]:
            y = C.filt(X[ch.index(c)], fs, "minimum")[::8]
            g = M[c][::2]
            g = g[: len(y)]
            y = y[: len(g)]
            s8 = np.round(stim / 8).astype(int)
            try:
                b, m = C.survival(y, g, s8, stype, fs / 8)
                bp, _ = C.survival(y, g, s8, stype, fs / 8, plant=ramp)
                R["F_" + c] = dict(n_iv=m, b=b.tolist(), b_plant=bp.tolist())
            except Exception as ex:
                R["F_" + c] = dict(n_iv=0, err=str(ex)[:80])
    json.dump(R, open(f"{D}/{s}.json", "w"), default=float)
    return R["status"]


if __name__ == "__main__":
    ds, i, k = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    subs = sorted((s for s in IDX if (IDX[s] == "YA") == (ds == "18")))
    for s in subs[i::k]:
        if os.path.exists(f"{D}/{s}.json") or not os.path.exists(f"{D}/{s}.npz"):
            continue
        t = time.time()
        try:
            r = one(s, ds)
        except Exception as ex:
            import traceback

            traceback.print_exc()
            r = f"raised {type(ex).__name__}: {ex}"
        print(s, r, "%.0fs" % (time.time() - t), flush=True)
