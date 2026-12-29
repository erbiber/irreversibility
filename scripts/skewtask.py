import json, glob, numpy as np, delay, third, stress, fin_core as C, carr
from multiprocessing import Pool


def full(w, g, fd):
    third.FD = stress.FD = fd
    f = carr.bisp(w, g, fd)["f"]
    q = stress.bandpart(w, f * 2)
    r = w - carr.fir(w, fd, None, 13.0)
    o = dict(
        oa=C.O2(w, g),
        skew=C.skd(w, g),
        sk=third.skewparts(w, g),
        inv2f=[C.O2(w - 2 * q, g), C.skd(w - 2 * q, g)],
        inv=C.skd(w - 2 * r, g),
    )
    k1 = int(fd)
    gs = g & np.roll(g, k1)
    for n, f0 in {"2f": 2 * f, "2f+5": 2 * f + 5}.items():
        q = stress.bandpart(w, f0)
        o["del " + n] = [C.O2(w - q + np.roll(q, k1), gs), C.skd(w - q + np.roll(q, k1), gs)]
    return o


def T(j):
    delay.curve = full
    return delay.task(j)


if __name__ == "__main__":
    with Pool(2) as P:
        o = P.map(T, sorted(glob.glob("results/FIN/sub-*.json")), chunksize=4)
    json.dump(o, open("results/SKEWTASK.json", "w"))
    F = lambda v: (
        lambda q: "%+.4f [%+.4f %+.4f] p%.2g"
        % (q["mean"], q["mean"] - 1.96 * q["se"], q["mean"] + 1.96 * q["se"], q["p"])
    )(C.signflip(np.array(v)))
    for g in ("YA", "TD", "ASD SIBLING"):
        for c in ("Pz", "Oz"):
            w = [x[c] for x in o if x["g"] == g and c in x]
            print(
                g,
                c,
                len(w),
                "skew",
                F([x["skew"] for x in w]),
                "| inverted",
                F([x["inv"] for x in w]),
            )
            print("    lll,llh,lhh,hhh", [F([x["sk"][i] for x in w]) for i in range(4)])
            print(
                "    invert 2f OA",
                F([x["inv2f"][0] for x in w]),
                "skew",
                F([x["inv2f"][1] for x in w]),
                "| del 2f skew",
                F([x["del 2f"][1] for x in w]),
                "| del 2f+5 skew",
                F([x["del 2f+5"][1] for x in w]),
            )
