#!/bin/bash
# acquire-ilo-rss-v2 on dwnd: discover the Ilocano feeds, exclude episodes already acquired (Mac ledger export,
# restored-ilo-rss-v1, acquire-ilo-rss-v1), download up to MAX_HOURS, then prepare/VAD/audit/freeze.
# Network + CPU only, nice 15. Restartable: discover keeps exclusions, download resumes, processing reuses windows.
# Usage: setsid nohup acquire_v2.sh MAX_HOURS > OUT/acquire-ilo-rss-v2/job.log 2>&1 < /dev/null &
set -euo pipefail
MAX_HOURS=${1:-250}
HOME_C=$HOME/chika-curation; REPO=$HOME_C/repo; OUT=$HOME_C/curation/outputs; HERE=$REPO/curation/job_scripts/2026-11-28/ilo
ROOT=$OUT/acquire-ilo-rss-v2; PY=$HOME_C/.venv-compute/bin/python
mkdir -p "$ROOT"; git -C "$REPO" rev-parse --short HEAD > "$ROOT/REPO_COMMIT"
cd "$REPO"
echo "$(date -u +%FT%TZ) discover"
nice -n 15 python3 -m curation.collect discover --sources curation/ilocano_sources_2026-11-28.json --root "$ROOT" > "$ROOT/discover.log"
echo "$(date -u +%FT%TZ) exclude"
python3 "$HERE/rss_exclude.py" --root "$ROOT" --ledger "$OUT/restored-ilo-rss-v1/state.sqlite" \
  --ledger "$OUT/acquire-ilo-rss-v1/state.sqlite" --items "$ROOT/mac_ledger_items.json" --apply | tee "$ROOT/exclude.json"
echo "$(date -u +%FT%TZ) download max_hours=$MAX_HOURS"
nice -n 15 python3 -u -m curation.collect download --root "$ROOT" --max-hours "$MAX_HOURS" --min-free-gib 200 \
  --max-attempts 3 --delay 2 > "$ROOT/download.log" 2>&1
echo "$(date -u +%FT%TZ) process"
"$PY" "$HERE/process_rss.py" ilo acquire-ilo-rss-v2 remote-ilo-processing-rss-v2 remote-ilo-asr-rss-v2
echo "$(date -u +%FT%TZ) ALL_DONE"
