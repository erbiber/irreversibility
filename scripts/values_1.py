import glob
import json, re, sys, subprocess, numpy as np
from scipy.stats import spearmanr, t as T
import fin_core as C, glob

B = "results/"
J = lambda f: json.load(open(B + f))
F, MA, RS, RR, PH, PRE, FP = (
    J("FIN_summary.json"),
    J("MAN_summary.json"),
    J("FIN_rescue.json"),
    J("FIN_rescue2.json"),
    J("FIN_posthoc.json"),
    J("FB_precheck_synthetic.json"),
    J("FIN_precheck.json"),
)
FIN = [json.load(open(f)) for f in sorted(glob.glob(B + "FIN/sub-*.json"))]
G = {"YA": "ds006018", "TD": "TD", "SIB": "SIB"}
GN = {"YA": "YA", "TD": "TD", "SIB": "ASD SIBLING"}


def n(x, d=4, plus=False):
    s = f"{abs(x):.{d}f}"
    return ("−" if x < 0 and float(s) != 0 else "+" if plus else "") + s


def p(x):
    if x < 0.0001 * 0.95:
        m, e = f"{x:.0e}".split("e")
        return f"{m} × 10^−{abs(int(e))}^"
    if x < 0.001:
        return f"{x:.4f}".rstrip("0")[1:]
    return (f"{x:.3f}" if x < 0.1 else f"{x:.2f}")[1:] if x < 0.995 else "1.0"


V = {}
rh = []
for k, gn in GN.items():
    for c in ("Pz", "Oz"):
        w = [o[c] for o in RR if o["g"] == gn and c in o]
        r = spearmanr([x["O2"] for x in w], [x["rise_odd"] for x in w])[0]
        rh.append(r)
        V[f"rho_{c}_{k}"] = f"{r:.2f}"
        m = C.signflip([x["rise_odd"] for x in w])
        assert m["p"] < 6e-05
        V[f"rise_{c}_{k}"] = f"{50 + 100 * m['mean']:.1f}"
        w2 = [o[c] for o in RS if o["g"] == gn and c in o]
        h = C.holm([C.signflip([x[q] for x in w2])["p"] for q in ("Q16", "Q32", "Q64")])
        assert min(h[:2]) > 0.05
        V[f"Q_{c}_{k}"] = n(np.mean([x["Q64"] for x in w2]), 3, True)
        V[f"Qp_{c}_{k}"] = p(h[2])
    d = F["D|" + G[k]]
    for q in ("D2", "D3"):
        V[f"{q}_{k}"] = (
            f"{100 * d[q]['acc']:.0f} % ({d[q]['k']} of {d[q]['n']}; 95 % CI {100 * d[q]['lo']:.0f}–{100 * d[q]['hi']:.0f} %)"
        )
        V[f"D|{G[k]}|{q}"] = f"{100 * d[q]['acc']:.0f} %"
    V[f"D3lo_{k}"] = f"{100 * d['D3']['lo']:.0f}"
    V[f"D4_{k}"] = f"{100 * d['D4']['mean']:.1f}"
    V[f"mc_{k}"] = p(d["mcnemar"])
    V[f"neg_{k}"] = str(
        sum((r["D"]["O2_resid_zero"] < 0 for r in FIN if r["status"] == "ok" and r["group"] == gn))
    )
    if k != "YA":
        w = [o for o in RS if o["g"] == gn and "R2bg_sur" in o]
        for q in ("01", "1", "sur"):
            for s in ("st", "bg"):
                V[f"R2_{q}{s}_{k}"] = f"{np.mean([o[f'R2{s}_{q}'] for o in w]):.2f}"
        b = np.array(
            [
                np.mean(r["F_Cz"]["b"])
                for r in FIN
                if r["group"] == gn and r.get("F_Cz", {}).get("n_iv", 0) >= 150
            ]
        )
        se = b.std(ddof=1) / len(b) ** 0.5
        h = T.ppf(0.95, len(b) - 1) * se
        V[f"Fmean_{k}"] = n(b.mean(), 2, True)
        V[f"Fci_{k}"] = f"{n(b.mean() - h, 2)} to {n(b.mean() + h, 2)}"
        V[f"Ftost_{k}"] = p(F[f"F|{G[k]}|Cz"]["tost1"])
assert V["R2_1st_TD"] == V["R2_1st_SIB"]
V["rho_min"], V["rho_max"] = (f"{min(rh):.2f}", f"{max(rh):.2f}")
V["holmC2"] = p(F["C2_holm"]["TD"])
assert abs(F["C2_holm"]["TD"] - F["C2_holm"]["ds006018"]) < 1e-09
ev = ("EP_states", "INSIDEOUT", "ordinal_two_sided", "perm_ent", "SampEn", "spec_ent", "pf_MI")
V["emax_even"] = p(max((MA[g][q]["e"] for g in G.values() for q in ev)))
V["LZ_pmin"] = p(min((MA[g]["LZ76"]["diff_p"] for g in G.values())))
V["TE_pmin"] = p(min((MA[g]["TE_Fz_Pz"]["diff_p"] for g in G.values())))
raw = [json.load(open(f)) for f in glob.glob(B + "MAN/sub-*.json")]
te = []
for gn in GN.values():
    te.append(
        np.median(
            [
                200
                * abs(r["parity"]["f"]["TE_Fz_Pz"] - r["parity"]["r"]["TE_Fz_Pz"])
                / (abs(r["parity"]["f"]["TE_Fz_Pz"]) + abs(r["parity"]["r"]["TE_Fz_Pz"]))
                for r in raw
                if r["group"] == gn and "parity" in r
            ]
        )
    )
V["TE_min"], V["TE_max"] = (f"{min(te):.0f}", f"{max(te):.0f}")
V["NGMP"] = n(PRE["NG|MP"]["O2_A"]["mean"], 3, True)
V["NGD"] = n(PRE["NG|MP"]["O2_Dh"]["mean"], 4)
V["IRMP"] = n(PRE["IR|MP"]["O2_A"]["mean"], 4, True)
V["IRZP"] = n(PRE["IR|ZP"]["O2_A"]["mean"], 4)
V["IRD"] = n(PRE["IR|MP"]["O2_Dh"]["mean"], 4)
V["hwmax"] = f"{max((abs(FP[k]['Dh']['mean']) for k in FP if k.startswith('hw'))):.4f}"
import fin_wave as fw

V["wave_r"] = f"{np.corrcoef(fw.V[:, 1], fw.V[:, 4])[0, 1]:.2f}"
V["b713p"] = p(min((MA[g + "_var"]["Oz_b7_13"]["p"] for g in G.values())))
for g in G.values():
    for q in ("Oz_b7_13", "Oz_b13_30", "Oz_b7_30"):
        V[f"v|{g}|{q}"] = n(MA[g + "_var"][q]["mean"], 4)
hd = "| | Adults | TD children | Siblings |\n|:---|:---|:---|:---|\n"
cell = lambda q: f"{n(q['mean'])} ({q['se']:.4f}) [{p(q['p'])}]"
rows = [
    ("Residual signal", "main"),
    ("No ocular correction, response not subtracted", "no_ICA"),
    ("No artifact mask, response not subtracted", "no_mask"),
    ("Artifact thresholds halved", "half_thr"),
    ("Other decimation grid, response not subtracted", "grid2"),
    ("1–30 Hz filter, response not subtracted", "hp1"),
    ("Only data outside −0.1 to 1.0 s around stimuli", "far"),
    ("0.1–13 Hz filter, response not subtracted", "lp13"),
]
V["TABLE_S1"] = hd + "\n".join(
    (
        f"| {a} | " + " | ".join((cell(MA[g + "_var"][k]) for g in G.values())) + " |"
        for a, k in rows
    )
)
V["TABLE_S2"] = hd + "\n".join(
    (
        f"| {a} | "
        + " | ".join(
            (
                (lambda q: f"{n(q['mean'], d)} ({q['se']:.{d}f}) [{p(q['p'])}]")(
                    F[f"C2|{g}|Pz|resid|zero|{k}|A"]
                )
                for g in G.values()
            )
        )
        + " |"
        for a, k, d in (
            ("O2, 8 ms", "O2", 4),
            ("O2, 16 ms", "O2d2", 4),
            ("O2, 32 ms", "O2d4", 4),
            ("O2, 64 ms", "O2d8", 4),
            ("Skewness of differences", "skew", 3),
        )
    )
)


def q3(c, k, gn):
    v = C.signflip([o[c][k] for o in RR if o["g"] == gn and c in o])
    return f"{n(v['mean'], 4, True)} [{p(v['p'])}]"


V["TABLE_S3"] = hd + "\n".join(
    (
        f"| {c}, {a} | " + " | ".join((q3(c, k, gn) for gn in GN.values())) + " |"
        for c in ("Pz", "Oz")
        for a, k in (
            ("main analysis (uncorrected p)", "Q64"),
            ("1 Hz high-pass", "Q64_1Hz"),
            ("clipped at ±3 SD", "Q64_clip3"),
            ("no ocular correction", "Q64_noICA"),
            ("below 13 Hz", "Q64_lp13"),
            ("first half", "Q64_h1"),
            ("second half", "Q64_h2"),
        )
    )
)
CO = J("CARR_old.json")
RE = J("REST_summary.json")
RF = J("REST_ref.json")
TT = J("tert.json")
PG = {"YA": "YA", "TD": "TD", "SIB": "ASD SIBLING"}
cut, ch, cn, fn, im, imp = ([], [], [], [], [], [])
r_ = lambda a, b: spearmanr(a, b)[0]
for k, gn in PG.items():
    for c in ("Pz", "Oz"):
        w = [x[c] for x in CO if x["g"] == gn and c in x]
        A = lambda q: np.array([x[q] for x in w])
        a, z = (A("O2_same").mean(), C.signflip(A("O2_swap")))
        l = 100 * z["mean"] / a
        cut.append(100 - l)
        V[f"left_{c}_{k}"] = f"{l:.0f}"
        V[f"swap_{c}_{k}"] = n(z["mean"])
        assert C.signflip(A("O2_same") - A("O2_swap"))["p"] < 6e-05
        h = lambda h_, q: np.array([x[h_][q] for x in w])
        v = (r_(h("h1", "O2"), h("h2", "rise")) + r_(h("h2", "O2"), h("h1", "rise"))) / 2
        V[f"ch_{c}_{k}"] = f"{v:.2f}"
        cn.append(r_([x["null"]["h"][0] for x in w], [x["null"]["h"][1] for x in w]))
        fn.append(r_([x["null"]["O2"] for x in w], [x["null"]["rise"] for x in w]))
        q = C.signflip(A("b_im"))
        im.append(q["mean"])
        imp.append(q["p"])
        t = np.array([x["ter"] for x in w])
        d = C.signflip(t[:, 2] - t[:, 0])
        V[f"ter{c}_{k}"] = p(d["p"])
        if c == "Oz":
            V[f"ter1_{k}"], V[f"ter3_{k}"] = (n(t[:, 0].mean()), n(t[:, 2].mean()))
            assert d["p"] <= 0.00021
V["cut_min"], V["cut_max"] = (f"{min(cut):.0f}", f"{max(cut):.0f}")
V["chn_min"], V["chn_max"] = (n(min(cn), 2), n(max(cn), 2))
V["fn_min"], V["fn_max"] = (n(min(fn), 2), n(max(fn), 2))
V["im_min"], V["im_max"] = (n(max(im), 2), n(min(im), 2))
V["im_p"] = p(max(imp))
for c in ("Oz", "Pz"):
    for st in ("eyesclosed", "eyesopen"):
        K = f"{c}|{st}|"
        for q, d in (("P1", 4), ("swap", 4), ("P3", 3), ("P5", 3)):
            V[f"R|{K}{q}"] = n(RE[K + q]["mean"], d, q != "swap" or True)
        V[f"Rp|{K}swap"] = p(RE[K + "swap"]["p"])
        V[f"Rr|{c}|{st}"] = f"{RE[K + 'P4']['mean']:.2f}"
        V[f"Rrise|{c}|{st}"] = f"{50 + 100 * RE[K + 'rise']['mean']:.1f}"
        V[f"Rtp|{c}|{st}"] = p(RE[K + "ter"]["d"]["p"])
        for i in (0, 2):
            V[f"Rt|{c}|{st}|{i}"] = n(RE[K + "ter"]["m"][i])
        d = RE[K + "P6"]
        V[f"P6|{c}|{st}"] = (
            f"{100 * d['acc']:.0f} % ({d['k']} of {d['n']}; 95 % CI {100 * d['lo']:.0f}–{100 * d['hi']:.0f} %)"
        )
        V[f"P6s|{c}|{st}"] = f"{100 * d['acc']:.0f} %"
    for i in (0, 1):
        for q in ("P1", "P2", "P3", "P4", "P5", "P6"):
            V[f"Rh|{c}|{q}|{i}"] = p(RE[f"{c}|holm|{q}"][i])
    for q in ("P7_same", "P7_swap"):
        V[f"R|{c}|{q}"] = n(RE[f"{c}|{q}"]["mean"], 4, True)
        V[f"Rp|{c}|{q}"] = p(RE[f"{c}|{q}"]["p"])
V["P6wrong_EO"] = f"{100 - 100 * RE['Oz|eyesopen|P6']['acc']:.0f}"
V["ref_pmin"] = p(min((x["s"]["p"] for x in RF.values())))
RR_ = {}
for f in glob.glob("results/R1/*.json"):
    r = json.load(open(f))
    RR_[r["s"], r["state"]] = r
EPD = {}
for c in ("Oz", "Pz"):
    ss = sorted({s for s, _ in RR_})
    D = lambda q: np.array(
        [RR_[s, "eyesclosed"]["ch"][c][q] - RR_[s, "eyesopen"]["ch"][c][q] for s in ss]
    )
    EPD[c] = {
        "dEP": C.signflip(D("EP")),
        "dEPfloor": C.signflip(D("EP_floor")),
        "net": C.signflip(D("EP") - D("EP_floor")),
    }
    for q, x in EPD[c].items():
        V[f"E|{c}|{q}"] = n(x["mean"], 5, True)
        V[f"Ep|{c}|{q}"] = p(x["p"])
V["io_ratio"], V["io_ratio_s"] = (
    f"{np.exp(RE['IO_same']['d']['mean']):.1f}",
    f"{np.exp(RE['IO_swap']['d']['mean']):.1f}",
)
for i in range(3):
    V[f"ta{i}"] = "%d of %d" % tuple(TT["YA|Pz"][i])
for k, g in (("TD", "TD"), ("SIB", "ASD SIBLING")):
    x = TT["R2|" + g]
    V[f"real_{k}"], V[f"sur_{k}"], V[f"surp_{k}"] = (f"{x[0]:.2f}", f"{x[1]:.2f}", p(x[2]))
    b = np.array(
        [
            np.mean(r["F_Pz"]["b"])
            for r in FIN
            if r["group"] == g and r.get("F_Pz", {}).get("n_iv", 0) >= 150
        ]
    )
    se = b.std(ddof=1) / len(b) ** 0.5
    h = T.ppf(0.95, len(b) - 1) * se
    V[f"FmeanPz_{k}"] = n(b.mean(), 2, True)
    V[f"FciPz_{k}"] = f"{n(b.mean() - h, 2)} to {n(b.mean() + h, 2)}"
    V[f"FtostPz_{k}"] = p(F[f"F|{G[k]}|Pz"]["tost1"])
rows = [
    ("Residual signal (residual)", "main"),
    ("No ocular correction", "no_ICA"),
    ("No artifact mask", "no_mask"),
    ("Artifact thresholds halved (residual)", "half_thr"),
    ("Other decimation grid", "grid2"),
    ("1–30 Hz filter", "hp1"),
    ("Only data outside −0.1 to 1.0 s around stimuli", "far"),
]
V["TABLE_S1"] = hd + "\n".join(
    (
        f"| {a} | " + " | ".join((cell(MA[g + "_var"][k]) for g in G.values())) + " |"
        for a, k in rows
    )
)
V["TABLE_S2"] = (
    hd
    + "\n".join(
        (
            f"| {a} | " + " | ".join((cell(MA[g + "_var"][k]) for g in G.values())) + " |"
            for a, k in (
                ("Pz, 0.1–13 Hz", "lp13"),
                ("Pz, 7–13 Hz", "b7_13"),
                ("Pz, 13–30 Hz", "b13_30"),
                ("Pz, 7–30 Hz", "b7_30"),
                ("Oz, 7–13 Hz", "Oz_b7_13"),
                ("Oz, 13–30 Hz", "Oz_b13_30"),
                ("Oz, 7–30 Hz", "Oz_b7_30"),
            )
        )
    )
    + "\n"
    + "\n".join(
        (
            f"| {a} | "
            + " | ".join(
                (
                    (lambda q: f"{n(q['mean'], d)} ({q['se']:.{d}f}) [{p(q['p'])}]")(
                        F[f"C2|{g}|Pz|resid|zero|{k}|A"]
                    )
                    for g in G.values()
                )
            )
            + " |"
            for a, k, d in (
                ("Pz, spacing 8 ms", "O2", 4),
                ("Pz, spacing 16 ms", "O2d2", 4),
                ("Pz, spacing 32 ms", "O2d4", 4),
                ("Pz, spacing 64 ms", "O2d8", 4),
                ("Pz, skewness of differences", "skew", 3),
            )
        )
    )
)


def s3(c, k, gn, d):
    q = C.signflip([x[c][k] for x in CO if x["g"] == gn and c in x])
    return f"{n(q['mean'], d)} [{p(q['p'])}]"


V["TABLE_S3"] = hd + "\n".join(
    (
        f"| {c}, {a} | " + " | ".join((s3(c, k, gn, d) for gn in PG.values())) + " |"
        for c in ("Pz", "Oz")
        for a, k, d in (
            ("OA", "O2_same", 4),
            ("OA after shift", "O2_swap", 4),
            ("Re *b*", "b_re", 3),
            ("Im *b*", "b_im", 3),
            ("*K*", "b_K", 3),
        )
    )
)
import sys

if True:
    FU = json.load(open("results/FULL.json"))
    Q = J("REST2_summary.json")
    DL = J("DELAY.json") + 0 * []
    GG = {"YA": "YA", "TD": "TD", "SIB": "ASD SIBLING", "EC": "eyesclosed", "EO": "eyesopen"}
    HO = []

    def fv(k, c, q):
        w = [x[c] for x in FU if x["g"] == GG[k] and c in x]
        a = np.array([x["OA"] for x in w])
        i = np.array([x["inv"] for x in w])
        return (
            {"H": (a - i) / 2, "E": (a + i) / 2, "OA": a}.get(q)
            if q in ("H", "E", "OA")
            else np.array([x[q] for x in w])
        )

    for k in GG:
        for c in ("Pz", "Oz"):
            for q in ("OA", "H", "E", "harm", "rest", "low"):
                x = C.signflip(fv(k, c, q))
                V[f"F|{k}|{c}|{q}"] = n(x["mean"], 4, True)
                V[f"Fp|{k}|{c}|{q}"] = p(x["p"])
            if k in PG:
                HO.append(100 * fv(k, c, "H").mean() / fv(k, c, "OA").mean())
    V["HO_min"], V["HO_max"] = (f"{min(HO):.0f}", f"{max(HO):.0f}")
    pp = []
    for k in PG.values():
        for c in ("Pz", "Oz"):
            A = np.array([x[c]["c"] for x in DL if x["g"] == k and c in x])
            for m, sg in ((4, 1), (8, -1), (12, 1)):
                x = C.signflip(A[:, m])
                assert x["mean"] * sg > 0
                pp.append(x["p"])
    V["dl_p"] = p(max(pp))
    BT = J("BUTT.json")
    bm = lambda q: n(np.mean([x[q][0] for x in BT]), 3, True)
    V["MP_S"], V["BU_S"], V["BN_S"] = (
        bm("skewed 10 Hz | minimum-phase FIR 0.1-30"),
        bm("skewed 10 Hz | Butterworth order 4 (sosfilt 0.1-30)"),
        bm("skewed 10 Hz | Butterworth order 4, 7-25"),
    )
    V["BN_r"] = "−0.88"
    DS = np.array(J("DSURR.json"))
    x = C.signflip(DS[:, 3])
    V["DS_s"], V["DS_p"] = (n(x["mean"], 4, True), p(x["p"]))
    V["DS_ci"] = f"{n(x['mean'] - 1.96 * x['se'], 4)} to {n(x['mean'] + 1.96 * x['se'], 4)}"
    V["DS_d"], V["DS_S"] = (n(DS[:, 1].mean(), 4, True), n(DS[:, 2].mean(), 4, True))
    for k, x in Q.items():
        if isinstance(x, dict) and "mean" in x:
            V["Q|" + k] = n(x["mean"], 2 if k.endswith(("Im", "K")) else 4, True)
    V["Qh0"], V["Qh1"] = (p(Q["Oz|holm"][0]), p(Q["Oz|holm"][1]))
    V["QdH"] = p(Q["Oz|dH"]["p"])
    V["Qp|C"] = p(Q["Oz|C_OA_EO"]["p"])
    x = RE["Oz|eyesclosed|swap"]
    V["Rci|swap|EC"] = f"{n(x['mean'] - 1.96 * x['se'], 4)} to {n(x['mean'] + 1.96 * x['se'], 4)}"
    V["flipR1"] = "21"
    V["rf|mastoids"], V["rf|local"], V["rf|EO|Cz"] = [
        n(RF[q]["o"]["mean"], 4, True)
        for q in ("eyesclosed|mastoids", "eyesclosed|local", "eyesopen|Cz")
    ]
    V["Q2|mastoids"], V["Q2|local"] = [
        n(Q[f"ref|{q}|EyesClosed"]["mean"], 4, True) for q in ("mastoids", "local")
    ]
    eo = [x["Oz"] for x in FU if x["g"] == "eyesopen"]
    hh = np.array([(x["OA"] - x["inv"]) / 2 for x in eo])
    V["EOrho"] = f"{spearmanr(hh, [x['b_im'] for x in eo])[0]:.2f}"
    V["EOrise"] = p(RE["Oz|eyesopen|rise"]["p"])
    V["EOm1"] = n(np.mean([x["Oz"]["c"][8] for x in DL if x["g"] == "eyesopen"]), 4, True)
    V["FzEC"] = (lambda a: n(np.mean(a), 4, True) + f" (n = {len(a)})")(
        [
            c["Fz"]["O2"]
            for c in (json.load(open(f))["ch"] for f in glob.glob("results/R1/*eyesclosed.json"))
            if "O2" in c.get("Fz", {})
        ]
    )
    hd = [("Oz", "EyesClosed"), ("Oz", "EyesOpen"), ("Pz", "EyesClosed"), ("Pz", "EyesOpen")]
    R2P = [json.load(open(f)) for f in glob.glob("results/R2/*.json")]

    def tr(c, t):
        a = np.array(
            [r["ch"][c]["ter"] for r in R2P if r["state"] == t and "ter" in r["ch"].get(c, {})]
        ).mean(0)
        return " / ".join((n(v, 4) for v in a)) + " [" + p(Q[f"{c}|{t}|ter"]["p"]) + "]"

    def ci7(c, t):
        x = Q[f"{c}|{t}|shift"]
        return f"{n(x['mean'], 4)} ({n(x['lo'], 4)} to {n(x['hi'], 4)}) [{p(x['p'])}]"

    mm = lambda c, t, k, d: f"{n(Q[f'{c}|{t}|{k}']['mean'], d)} [{p(Q[f'{c}|{t}|{k}']['p'])}]"
    T7 = [
        ("All >13 Hz delayed 1 s (95 % CI)", ci7),
        ("OA by alpha amplitude, low / middle / high [high − low]", tr),
        ("Im *b*", lambda c, t: mm(c, t, "Im", 3)),
        ("*K*", lambda c, t: mm(c, t, "K", 3)),
        (
            "Rise share, %",
            lambda c, t: f"{50 + 100 * Q[f'{c}|{t}|rise']['mean']:.1f} [{p(Q[f'{c}|{t}|rise']['p'])}]",
        ),
        (
            "OA in one half with rise share in the other, ρ",
            lambda c, t: f"{Q[f'{c}|{t}|half']:.2f}",
        ),
        ("Sign of OA negative", lambda c, t: "%d of %d" % tuple(Q[f"{c}|{t}|sign"][:2])),
        ("Sign of *K* positive", lambda c, t: "%d of %d" % tuple(Q[f"{c}|{t}|Ksign"][:2])),
    ]
    V["TABLE_S7"] = (
        "| | Oz, closed | Oz, open | Pz, closed | Pz, open |\n|:--|:--|:--|:--|:--|\n"
        + "\n".join((f"| {a} | " + " | ".join((f(*h) for h in hd)) + " |" for a, f in T7))
    )
    V["Q2K|EC"], V["Q2K|EO"] = [
        n(Q[f"ref|local|{q}|K"]["mean"], 3) + ", p = " + p(Q[f"ref|local|{q}|K"]["p"])
        for q in ("EyesClosed", "EyesOpen")
    ]
    from scipy.stats import binomtest

    def bi(k, m):
        ci = binomtest(int(k), int(m)).proportion_ci()
        return f"{100 * k / m:.0f} % ({int(k)} of {int(m)}; 95 % CI {100 * ci.low:.0f}–{100 * ci.high:.0f} %)"

    for t in ("EyesClosed", "EyesOpen"):
        V["Q6|" + t] = bi(*Q[f"Oz|{t}|sign"][:2])
        V["K2" + ("EC" if t == "EyesClosed" else "EO")] = (
            f"{100 * Q[f'Oz|{t}|Ksign'][0] / Q[f'Oz|{t}|Ksign'][1]:.0f} %"
        )
    for k in ("EC", "EO"):
        V["K1" + k] = f"{100 * np.mean(fv(k, 'Oz', 'b_K') > 0):.0f} %"
    a = np.concatenate([fv(k, "Oz", "b_K") > 0 for k in PG])
    V["Kt"] = f"{100 * a.mean():.0f} %"
    SM = J("SIM_flip.json")
    V["TABLE_S4"] = (
        "| Signal | OA | *H* | *E* | All >13 Hz delayed 1 s | Below 13 Hz only |\n|:--|:--|:--|:--|:--|:--|\n"
        + "\n".join(
            (
                f"| {q} | "
                + " | ".join((n(np.mean([x[q][i] for x in SM]), 3) for i in (0, 2, 3, 4, 5)))
                + " |"
                for q in SM[0]
            )
        )
    )
    h5 = "| | R1, closed | R1, open | R2, closed | R2, open |\n|:--|:--|:--|:--|:--|\n"
    f1 = lambda k, c, q: f"{V[f'F|{k}|{c}|{q}']} [{V[f'Fp|{k}|{c}|{q}']}]"
    f2 = lambda t, c, q: f"{V[f'Q|{c}|{t}|{q}']} [{p(Q[f'{c}|{t}|{q}']['p'])}]"
    V["TABLE_S5"] = h5 + "\n".join(
        (
            f"| {c}, {a} | {f1('EC', c, q1)} | {f1('EO', c, q1)} | {f2('EyesClosed', c, q2)} | {f2('EyesOpen', c, q2)} |"
            for c in ("Oz", "Pz")
            for a, q1, q2 in (
                ("OA", "OA", "OA"),
                ("*H*", "H", "H"),
                ("*E*", "E", "E"),
                ("harmonic band delayed", "harm", "delay harm band"),
                ("other >13 Hz delayed", "rest", "delay rest"),
                ("below 13 Hz only", "low", "low only"),
            )
        )
    )
    r1 = lambda t, q: f"{n(RF[t + '|' + q]['o']['mean'], 4)} [{p(RF[t + '|' + q]['o']['p'])}]"
    r2_ = lambda t, q: f"{n(Q[f'ref|{q}|{t}']['mean'], 4)} [{p(Q[f'ref|{q}|{t}']['p'])}]"
    V["TABLE_S6"] = h5 + "\n".join(
        (
            f"| {a} | {r1('eyesclosed', q)} | {r1('eyesopen', q)} | {r2_('EyesClosed', q)} | {r2_('EyesOpen', q)} |"
            for a, q in (
                ("Mastoids", "mastoids"),
                ("Average", "average"),
                ("Cz", "Cz"),
                ("T7, T8", "T7T8"),
                ("Local", "local"),
            )
        )
    )


def sub(m):
    k = m.group(1)
    if k in V:
        return V[k]
    path, d = k.rsplit(":", 1)
    return n(F[path]["mean"], int(d))
