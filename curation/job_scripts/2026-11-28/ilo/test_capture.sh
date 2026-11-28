#!/bin/bash
# One 600 s daytime test capture per candidate Ilocano station, in parallel, into a new root.
# Usage (dwnd): test_capture.sh OUTPUT_ROOT station [station...]
# Network/CPU only. Run detached: setsid nohup test_capture.sh ... > OUTPUT_ROOT/launch.log 2>&1 &
set -u
OUT=$1; shift
REPO=$HOME/chika-curation/repo
mkdir -p "$OUT"
git -C "$REPO" rev-parse --short HEAD > "$OUT/REPO_COMMIT"
for s in "$@"; do
  (cd "$REPO" && nice -n 15 python3 -m curation.acquire_radio --station "$s" \
     --stations-file "$REPO/curation/ilo_radio_stations.json" \
     --seconds 600 --output "$OUT" --min-free-gib 200 > "$OUT/$s.log" 2>&1; echo "$s exit $?" >> "$OUT/exits.txt") &
done
wait
echo ALL_EXITED >> "$OUT/exits.txt"
