import numpy as np, fin_core as C

fs = 500.0
t = np.arange(int(200 * fs)) / fs
g = np.ones(len(t) // 4, bool)
g[:5000] = 0
g[-5000:] = 0
v = []
for ph in np.linspace(0, 2 * np.pi, 49):
    x = np.sin(2 * np.pi * 10.03 * t) + 0.4 * np.sin(2 * np.pi * 20.06 * t + ph)
    q = C.AB(x, g, fs, "minimum")["O2"]
    v.append((ph, C.O2(C.filt(x, fs, "zero")[::4], g), q["A"], q["S"], q["Dh"]))
V = np.array(v)
