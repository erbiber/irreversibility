import json, os, pandas as pd

g = {s: "YA" for s in open("scripts/ds006018_subjects.txt").read().split()}
p = pd.read_csv("data/ds006777/participants.tsv", sep="\t").set_index("participant_id")["group"]
g.update({s: p[s] for s in open("scripts/ds006777_subjects.txt").read().split()})
os.makedirs("results", exist_ok=True)
json.dump(g, open("results/FIN_groups.json", "w"))
