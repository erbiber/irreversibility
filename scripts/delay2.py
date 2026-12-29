import json, glob, os, numpy as np, delay
from multiprocessing import Pool


def f(p):
    z = np.load(p)
    b = os.path.basename(p)[:-4].split("_")
    return dict(s=b[0], g=b[1], ch=b[2], **delay.curve(z["y"].astype(float), z["g"], 125.0))


if __name__ == "__main__":
    with Pool(2) as p:
        o = p.map(f, sorted(glob.glob("results/R2/*_Oz.npz")))
    json.dump(o, open("results/DELAY2.json", "w"))
    for g in ("EyesClosed", "EyesOpen"):
        A = np.array([x["c"] for x in o if x["g"] == g])
        q = [delay.C.signflip(A[:, i]) for i in (4, 8)]
        print(
            g,
            len(A),
            (10000.0 * A.mean(0)).round(0).astype(int).tolist(),
            [(round(x["mean"], 5), x["p"]) for x in q],
        )
