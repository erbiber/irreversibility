import json, glob, numpy as np, sys
import fin_core as C
from scipy.signal import detrend
import parity_measures as _pm

ns = vars(_pm)
for f in sorted(glob.glob("results/MAN/sub-*.json")):
    r = json.load(open(f))
    if "parity" not in r:
        continue
    z = np.load(f"results/FIN/{r['subject']}.npz", allow_pickle=True)
    fs = float(z["fs"])
    fd = fs / 4
    x = detrend(z["X"].astype(float), axis=1)[list(z["ch"]).index("Pz")]
    y = C.filt(x, fs, "zero")[::4]
    g = C.good_mask(y, fd, *((100, 150) if r["group"] == "YA" else (150, 200)))
    y = y[g][: int(300 * fd)]
    L = int(0.25 * fd)
    y = y[: len(y) // L * L]
    r["parity"]["f"]["pf_MI"] = ns["pastfut_mi"](y, fd)
    r["parity"]["r"]["pf_MI"] = ns["pastfut_mi"](y[::-1].copy(), fd)
    json.dump(r, open(f, "w"))
