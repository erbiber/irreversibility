#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MNE_LOGGING_LEVEL=ERROR
mkdir -p derived results/checks
r() { echo "$*"; python3 "scripts/$1.py" "${@:2}"; }
r groups
r fin_prep 18 0 1
r fin_prep 77 0 1
r fin_precheck
r fin_run 18 0 1
r fin_run 77 0 1
r fin_summary
r fin_posthoc
r fin_rescue
r fin_rescue2
r man_analyses 0 1
r man_mi
r man_summary
r man_extra
r carr_old
r extra2
r rest_run
r rest_ref
r rest_summary
r rest2_run
r rest2_summary
r ext5
r delay
r delay2
r delay_prediction
r extra3
r extra4
r stress
r third
r skewtask
r fb_precheck
r sim5
r sim6
r v5a
r v5b
r v5e
r v5f
r v6a
r v6b
r v6c
r src1
r src2
r src3
r src4
r srcD
r srcE
r srcG
r rv10
r w11
r w12
r w13
r clo
r clo2
for c in src_sum srcF clos clo_ver v5s v6s rv10s chkS10 fin_verify; do python3 "scripts/$c.py" > "results/checks/$c.txt"; done
r make_tables
r figures_main
r figure_S3
r figure_3
r graphical_abstract
