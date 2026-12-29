# irreversibility

Code and results for "Irreversibility is not orientation: alpha harmonics and the choice of reference shape the sign of time asymmetry in EEG" (E. Biber, manuscript).

## Contents
- `scripts/` – analysis code (Python) and three shell scripts
- `results/` – per-recording results, group results, tables (CSV), figures; `results/INDEX.csv` lists which script writes which file
- `rules/` – decision rules as written before or during the analyses, with SHA-256 hashes (`rules/SHA256SUMS`)

## Tables and figures from the archived results (about 1 minute, no EEG data needed)
```
python -m pip install -r scripts/requirements.txt
python scripts/make_tables.py
python scripts/figures_main.py
python scripts/figure_3.py
python scripts/figure_6.py
python scripts/figure_S3.py
```
The CSV tables should be identical to those in `results/tables`. Figures can differ slightly between systems because of fonts.

## Everything from the raw EEG
```
bash scripts/download_data.sh
bash scripts/run_all.sh
```
Run both from the repository root. Tested on Linux with Python 3.13, 2 CPU cores and 16 GB of memory. The analysis took about an hour and a half. The raw data need about 21 GB and the intermediate files about 10 GB.

## Data (OpenNeuro)
| Dataset | Version | Used here |
|---|---|---|
| ds006018 | 1.2.2 | 98 adults, visual oddball task |
| ds006777 | 1.0.0 | 38 typically developing children and 28 siblings, first run |
| ds004148 | 1.0.0 | R1: 60 participants, session 1, eyes open and closed |
| ds005385 | 1.0.3 | R2: 100 participants; R3: 82 further participants; session 1, before the tasks |

The subject lists are in `scripts/*_subjects.txt`.

## Names in the results
`FIN`, `MAN`: task data; `R1`, `R2`, `R3`: resting samples. Groups: `YA` adults, `TD` typically developing children, `ASD SIBLING` unaffected siblings. `oa` or `O2` is the ordinal asymmetry as a fraction (the paper gives percentage points). `carr.irr` is an older transition measure that does not compare mirrored patterns; the paper uses `v6a.epm`.
