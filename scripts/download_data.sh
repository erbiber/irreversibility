#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export U=https://s3.amazonaws.com/openneuro.org
get() { [ -s "$2" ] || { mkdir -p "$(dirname "$2")" && curl -sS -f --retry 4 -o "$2.part" "$U/$1" && mv "$2.part" "$2"; }; }
export -f get
{
  for d in ds006018 ds006777; do echo "$d/participants.tsv data/$d/participants.tsv"; done
  while read -r s; do
    for e in eeg.eeg eeg.vhdr eeg.vmrk; do f="$s/eeg/${s}_task-visualoddball_$e"; echo "ds006018/$f data/ds006018/$f"; done
  done < scripts/ds006018_subjects.txt
  while read -r s; do
    for e in eeg.bdf events.tsv; do f="$s/eeg/${s}_task-AVSRT_run-01_$e"; echo "ds006777/$f data/ds006777/$f"; done
  done < scripts/ds006777_subjects.txt
  for i in $(seq -w 1 60); do for t in eyesopen eyesclosed; do for e in eeg vhdr vmrk; do
    f="sub-${i}_ses-session1_task-${t}_eeg.$e"; echo "ds004148/sub-$i/ses-session1/eeg/$f data/ds004148/$f"
  done; done; done
  while read -r s; do for t in EyesClosed EyesOpen; do
    f="${s}_ses-1_task-${t}_acq-pre_eeg.edf"; echo "ds005385/$s/ses-1/eeg/$f data/ds005385/$f"
  done; done < scripts/ds005385_subjects.txt
} | xargs -P 6 -L 1 bash -c 'get "$0" "$1"'
