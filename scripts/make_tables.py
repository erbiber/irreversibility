import csv, json, os, re
from values_4 import *

T = {
    "Table_2": "TAB1",
    "Table_3": "TAB2",
    "Table_S1": "TABLE_S1",
    "Table_S2": "TABLE_S2",
    "Table_S3": "TABLE_S3",
    "Table_S4": "TABLE_EP",
    "Table_S5": "TABLE_CLO",
    "Table_S6": "TABLE_S4",
    "Table_S8": "TABLE_FLIP",
    "Table_S9": "TABLE_WIDE",
    "Table_S10": "TABLE_S5",
    "Table_S11": "TABLE_S6",
    "Table_S12": "TABLE_S7",
    "Table_S13": "TABLE_BIN",
    "Table_S14": "TABLE_LOC",
    "Table_S15": "TABLE_S8",
    "Table_S16": "TABLE_P4",
    "Table_S17": "TABLE_FAST",
    "Table_S18": "TABLE_AUX",
}
f2 = lambda x: f"{x:.2f}".replace("-", "−")
WS = J("W12_sim.json")
V["TABLE_WIDTH"] = (
    "| | Width of alpha, Hz | 2f inverted | 2f − 5 Hz inverted | 2f + 5 Hz inverted | f ± 2 Hz inverted | f ± 3 Hz inverted |\n|--|\n"
    + "\n".join(
        (
            "| Simulation | "
            + f"{WS[str(x[0])]:.1f} | "
            + " | ".join((f2(q) for q in x[1:]))
            + " |"
            for x in J("W11.json")
        )
    )
    + "\n"
    + V["WIDTH_ROWS"]
)
T["Table_S7"] = "TABLE_WIDTH"
clean = lambda c: re.sub("\\\\?[*^~]", "", c).replace("\\", "").strip()
os.makedirs("results/tables", exist_ok=True)
for name, key in T.items():
    rows = [
        (
            [clean(c) for c in l.strip().strip("|").split("|")]
            if not l.startswith("| |")
            else [""] + [clean(c) for c in l.strip()[3:].strip("|").split("|")]
        )
        for l in V[key].split("\n")
        if l.strip() and (not re.fullmatch("[|:\\- ]+", l))
    ]
    csv.writer(open(f"results/tables/{name}.csv", "w", newline="", encoding="utf-8-sig")).writerows(
        rows
    )
json.dump(
    {
        k: v
        for k, v in sorted(V.items())
        if isinstance(v, str) and (not k.startswith(("TAB", "WIDTH")))
    },
    open("results/values.json", "w"),
    indent=0,
    ensure_ascii=False,
)
