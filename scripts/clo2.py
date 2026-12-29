from clo import *


def hp(w, fd, f):
    return mne.filter.filter_data(
        w.astype(float), fd, f, None, fir_design="firwin", phase="zero", verbose="ERROR"
    )


def prep(j, c):
    J = json.load(open(j))
    s = J["subject"]
    z = np.load(f"results/FIN/{s}.npz", allow_pickle=True)
    fs = float(z["fs"])
    fd = fs / 4
    ch = list(z["ch"])
    if c not in ch:
        return None
    st = np.round(z["stim"] / 4).astype(int)
    rs = np.round(z["resp"] / 4).astype(int)
    ty = z["stype"]
    y = C.filt(detrend(z["X"][ch.index(c)].astype(float)), fs, "zero")[::4]
    g = C.good_mask(y, fd, *((100, 150) if J["ds"] == "18" else (150, 200)))
    if g.sum() < 120 * fd:
        return None
    lg = np.arange(0, int((1.2 if J["ds"] == "18" else 1.5) * fd))
    ev = [(st[ty == q], lg) for q in np.unique(ty)]
    if len(rs) > 10:
        ev.append((rs, np.arange(int(-0.3 * fd), int(0.8 * fd))))
    return (J["group"], s, y - C.fir_fit(y, g, ev, None), g, st, ty, fd)


def shifts(on, ty, g, fd, rng, nd=20):
    n = len(g)
    o = []
    for _ in range(200):
        s = (on + int(rng.uniform(5 * fd, n - 5 * fd))) % n
        q = valid(s, g, fd)
        if q.sum() >= 60:
            o.append((s[q], ty[q]))
        if len(o) == nd:
            break
    return o


def one(j):
    if json.load(open(j))["group"] not in ("YA", "TD", "ASD SIBLING") or not os.path.exists(
        j.replace(".json", ".npz")
    ):
        return None
    O = {}
    for ci, c in enumerate(("Pz", "Oz")):
        p = prep(j, c)
        if p is None:
            continue
        G, s, w, g, on, ty, fd = p
        O.update(g=G, s=s)
        rng = np.random.default_rng([20261230, int(s[4:]), ci])
        k = valid(on, g, fd)
        if k.sum() < 60:
            continue
        A, T = (on[k], ty[k])
        sh = shifts(on, ty, g, fd, rng)
        if len(sh) < 20:
            continue
        m = min(len(A), min((len(x[0]) for x in sh)))
        r = lambda w_, A_, T_, m_=m: r2(w_, *pick(A_, T_, m_, rng), fd, rng)
        o = {
            "m": m,
            "s": np.mean([r(w, A, T) for _ in range(20)]),
            "d": np.mean([r(w, *x) for x in sh]),
        }
        ix = np.arange(len(w))
        wi = np.interp(ix, ix[g], w[g])
        a, b = (ix[g][0], ix[g][-1] + 1)
        u = wi[a:b]
        o["ct"] = np.mean([r(copy(u, rng), A - a, T) for _ in range(20)])
        L = int(60 * fd)
        nb = max(1, len(u) // L)
        E_ = np.linspace(0, len(u), nb + 1).astype(int)
        q = A - a
        bi = np.searchsorted(E_, q, "right") - 1
        ok = q + int(np.ceil(0.6 * fd)) + 1 < E_[np.minimum(bi + 1, nb)]
        mb = min(m, int(ok.sum()))
        if mb >= 60:
            o["cb"] = np.mean(
                [
                    r(
                        np.concatenate(
                            [
                                copy(u[E_[i] : E_[i + 1]], rng) + u[E_[i] : E_[i + 1]].mean()
                                for i in range(nb)
                            ]
                        ),
                        q[ok],
                        T[ok],
                        mb,
                    )
                    for _ in range(20)
                ]
            )
            o["sB"] = np.mean([r(w, A[ok], T[ok], mb) for _ in range(20)])
        for f in (0.25, 0.5):
            h = hp(w, fd, f)
            o[f"s{f}"] = np.mean([r(h, A, T) for _ in range(20)])
            o[f"d{f}"] = np.mean([r(h, *x) for x in sh])
        if G == "YA":
            for sd in (5, 10, 20):
                v = plant(w, on, fd, rng, sd)
                h = hp1(v, fd)
                o[f"p{sd}"] = np.mean([r(v, A, T) for _ in range(20)]) - np.mean(
                    [r(v, *x) for x in sh]
                )
                o[f"q{sd}"] = np.mean([r(h, A, T) for _ in range(20)]) - np.mean(
                    [r(h, *x) for x in sh]
                )
        O[c] = o
    return O or None


if __name__ == "__main__":
    with Pool(2) as P:
        R = [x for x in P.imap(one, sorted(glob.glob("results/FIN/sub-*.json")), chunksize=2) if x]
    json.dump(R, open("results/CLO2.json", "w"), default=float)
    from scipy import stats as S

    def ci(d):
        d = np.array(d)
        h = S.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
        return f"{100 * d.mean():+.1f} [{100 * (d.mean() - h):+.1f},{100 * (d.mean() + h):+.1f}] p{C.signflip(d)['p']:.2g}"

    for G in ("YA", "TD", "ASD SIBLING"):
        for c in ("Pz", "Oz"):
            q = [x[c] for x in R if x["g"] == G and c in x]
            f = lambda k: np.array([x.get(k, np.nan) for x in q])
            print(
                G,
                c,
                len(q),
                {k: round(100 * np.nanmean(f(k)), 1) for k in q[0] if k != "m"},
                "nB",
                np.isfinite(f("cb")).sum(),
            )
            d = f("s") - f("ct")
            e = f("sB") - f("cb")
            e = e[np.isfinite(e)]
            o1 = lambda v: S.t.cdf((v.mean() - 0.05) / (v.std(ddof=1) / len(v) ** 0.5), len(v) - 1)
            print(
                "  s-ct",
                ci(d),
                "one-sided<5",
                f"{o1(d):.2g}",
                "s-cb",
                ci(e),
                f"{o1(e):.2g}",
                "d-ct",
                ci(f("d") - f("ct")),
                ".25 s-d",
                ci(f("s0.25") - f("d0.25")),
                ".5",
                ci(f("s0.5") - f("d0.5")),
            )
            if G == "YA":
                print("  plants", {k: ci(f(k)) for k in ("p5", "p10", "p20", "q5", "q10", "q20")})
