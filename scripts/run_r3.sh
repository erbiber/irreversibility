#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MNE_LOGGING_LEVEL=ERROR
mkdir -p r3/data r3/results/R2 r3/derived results/R3/R2
ln -sfn "$PWD/data/ds005385" r3/data/ds005385
rm -rf r3/scripts
cp -r scripts r3/scripts
cp scripts/ds005385_r3_subjects.txt r3/scripts/ds005385_subjects.txt
(cd r3 && for s in rest2_run delay2 ext5 v5a v6a v6c; do python3 "scripts/$s.py"; done)
cp r3/results/*.json results/R3/
cp r3/results/R2/* results/R3/R2/
