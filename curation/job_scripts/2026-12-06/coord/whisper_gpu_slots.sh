#!/usr/bin/env bash
# One-hour GPU slots of whisper_pool.py on dwnd-01, for use ONLY with the owner's explicit OK for batch ASR on the
# GB10 (it is reserved for TTS). Each slot is its own gpu_job.sh call: it takes ~/work/chika-moss/gpu.lock, runs up
# to SLOT_SECONDS, stops at a chunk boundary and releases the lock, then waits GAP_SECONDS so TTS and other queued
# jobs get a turn. Ends when the run is complete, when the STOP file exists, or after MAX_SLOTS.
#
#   GB10_OK=YYYY-MM-DD whisper_gpu_slots.sh <pool> <tag> <language> <model args...>
#   e.g. GB10_OK=2026-12-07 whisper_gpu_slots.sh remote-ilo-asr-rss-v1 pub-gpu ilo \
#          --model sapinsapin/whisper-large-v3-pld-ilo-norm --revision 00f3c4812849d7abfc0bb3519741b466457368ab
# Post a board note (agent_sync.py note) before starting. Stop: touch <pool>/asr-<tag>/STOP
set -euo pipefail
: "${GB10_OK:?set GB10_OK to the date the owner gave the OK for batch ASR on the GB10}"
pool="$1"; tag="$2"; lang="$3"; shift 3
SLOT_SECONDS="${SLOT_SECONDS:-3300}"; GAP_SECONDS="${GAP_SECONDS:-120}"; MAX_SLOTS="${MAX_SLOTS:-200}"
DECLARED_GIB="${DECLARED_GIB:-12}"; BATCH="${BATCH:-16}"
repo="$HOME/chika-curation/repo"; py="$HOME/chika-curation/.venv-batchasr/bin/python"
out="$HOME/chika-curation/curation/outputs/$pool/asr-$tag"
cd "$repo"
export HF_HUB_OFFLINE=1
for slot in $(seq 1 "$MAX_SLOTS"); do
  [ -e "$out/STOP" ] && { echo "slots: STOP file, ending"; exit 0; }
  echo "slots: slot $slot starts $(date -u +%FT%TZ)"
  "$HOME/work/chika-moss/gpu/gpu_job.sh" "$DECLARED_GIB" nice -n 10 "$py" \
    curation/job_scripts/2026-12-06/coord/whisper_pool.py run --pool "$pool" --tag "$tag" --language "$lang" \
    --device cuda --gb10-ok "$GB10_OK" --batch-size "$BATCH" --chunk-rows 256 --max-seconds "$SLOT_SECONDS" "$@" \
    | tee "$out.last-slot.json"
  grep -q '"status": "complete"' "$out.last-slot.json" && { echo "slots: complete"; exit 0; }
  sleep "$GAP_SECONDS"
done
echo "slots: MAX_SLOTS reached"
