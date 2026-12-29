import json, glob, delay, stress, fin_core as C, carr
from multiprocessing import Pool


def fn(w, g, fd):
    stress.FD = fd
    f = carr.bisp(w, g, fd)["f"]
    return dict(idn=C.O2(w - 2 * stress.bandpart(w, 2 * f - 5), g))


def T(j):
    delay.curve = fn
    return delay.task(j)


if __name__ == "__main__":
    with Pool(2) as P:
        o = [x for x in P.map(T, sorted(glob.glob("results/FIN/sub-*.json")), chunksize=4) if x]
    json.dump(o, open("results/V6B.json", "w"))
