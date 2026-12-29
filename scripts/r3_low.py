import sys
import json, glob

o = {t: [] for t in ("eyesclosed", "eyesopen")}
for f in sorted(glob.glob("results/R3/R2/*.json")):
    x = json.load(open(f))
    q = x["ch"].get("Oz", {})
    if "low" in q:
        o[x["state"].lower()].append(q["low"])
print({k: (len(v), sum(v) / len(v)) for k, v in o.items()})
json.dump(o, open("results/R3/LOW.json", "w"))
import os, numpy as np, carr

b = []
for f in sorted(glob.glob("results/R3/R2/*_EyesClosed_Oz.npz")):
    z = np.load(f)
    q = carr.bisp(z["y"].astype(float), z["g"], 125.0)
    b.append([q["re"], q["im"]])
json.dump(b, open("results/R3/BIS.json", "w"))
