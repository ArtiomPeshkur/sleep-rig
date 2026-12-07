#!/usr/bin/env bash
# Sleep-EDF Expanded, Sleep Cassette subjects 0-9, from PhysioNet's AWS open-data mirror.
set -euo pipefail
out=${1:-data/sedf}; mkdir -p "$out"
base=https://physionet-open.s3.amazonaws.com
curl -sS "$base/?prefix=sleep-edfx/1.0.0/sleep-cassette/SC40&max-keys=1000" \
  | grep -o '<Key>[^<]*</Key>' | sed 's/<[^>]*>//g' \
  | while read -r k; do f="$out/$(basename "$k")"; [ -s "$f" ] || curl -sSf -o "$f" "$base/$k"; done
ls "$out" | wc -l
