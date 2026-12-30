#!/usr/bin/env bash
# GPU queue of Whisper drafts on dwnd-01: whisper_gpu_slots.sh runs, one pool after another.
# Owner's OK on 2026-12-20 ("GB10 one-hour slots"): batch ASR on the GB10 in one-hour slots, TTS keeps priority.
# Every slot goes through ~/work/chika-moss/gpu/gpu_job.sh (exclusive ~/work/chika-moss/gpu.lock), stops at a chunk
# boundary after SLOT_SECONDS, releases the lock and waits GAP_SECONDS, so a queued TTS job gets the GPU in between.
#
# The GPU takes only languages that no CPU lane has (see lane.sh), so the GPU and the CPU never share a pool: a pool's
# run input is frozen when its run starts, and two runs on one pool would decode the same clips.
# Steps are "<lang>:<pool>:<tag>"; the model comes from MODEL_<lang>. STEPS="..." replaces the default list.
#
#   cd ~/chika-curation/repo && Q=~/chika-curation/curation/outputs/whisper-gpu-queue-2026-12-20 && mkdir -p $Q && \
#   GB10_OK=2026-12-20 setsid nohup curation/job_scripts/2026-12-06/coord/whisper_gpu_plan.sh >> $Q/queue.log 2>&1 < /dev/null &
# Stop: touch <queue dir>/STOP (the running slot ends at its next chunk boundary). Restart: the same command; a
# finished step is skipped and a paused one resumes.
set -uo pipefail
: "${GB10_OK:?set GB10_OK to the date the owner gave the OK for batch ASR on the GB10}"
here="$(cd "$(dirname "$0")" && pwd)"
outputs="$HOME/chika-curation/curation/outputs"
Q="${QDIR:-$outputs/whisper-gpu-queue-2026-12-20}"
SLOTS="${SLOTS:-$here/whisper_gpu_slots.sh}"
export MODEL_hil="--model sapinsapin/whisper-large-v3-pld-hil-norm --revision 7a695b0f737b3e7cec482c29f0d12c2126cb4f4c"
export MODEL_fil="--model sapinsapin/whisper-large-v3-pld-fil-norm --revision ee5b4f0cd1af616b38f742ae05b644d6783b52fe"
export MODEL_bik="--model sapinsapin/whisper-large-v3-pld-bcl-norm --revision a35847d1db75e5c72409be4cc7f8b03775b45fb7"
# Clips under 1 s are left out, as on the CPU lanes (under 4 % of pool hours, mostly not words).
EXTRA="${EXTRA:---min-seconds 1}"
# hil and fil finished on 2026-12-21 and 12-22 (skipped on rerun); Bikol added 2026-12-30 after its model was cached.
default_steps="hil:remote-hil-asr-rss-v1:pub-gpu-a fil:remote-fil-asr-rss-v1:pub-gpu-a"
default_steps+=" bik:remote-bik-asr-rss-v1:pub-gpu-a bik:remote-bik-asr-dzgb-v1:pub-gpu-a bik:remote-bik-asr-v5-v1:pub-gpu-a"
read -r -a steps <<<"${STEPS:-$default_steps}"  # one line: read stops at the first newline
mkdir -p "$Q"
for step in "${steps[@]}"; do
  IFS=: read -r lang pool tag <<<"$step"
  out="$outputs/$pool/asr-$tag"
  if [ -e "$out/summary.json" ]; then echo "gpu queue: $step already complete"; continue; fi
  model_var="MODEL_$lang"; model="${!model_var:?set MODEL_$lang}"
  log="$Q/$pool.$tag.log"
  while :; do
    [ -e "$Q/STOP" ] && { echo "gpu queue: STOP, ending before $step"; exit 0; }
    mkdir -p "$out"; rm -f "$out/STOP"
    echo "gpu queue: $step starts $(date -u +%FT%TZ)"
    echo "$step" > "$Q/current"
    ( while sleep 30; do [ -e "$Q/STOP" ] && touch "$out/STOP"; done ) &
    watcher=$!
    # shellcheck disable=SC2086
    GB10_OK="$GB10_OK" "$SLOTS" "$pool" "$tag" "$lang" $model $EXTRA >> "$log" 2>&1
    rc=$?
    kill "$watcher" 2>/dev/null; wait "$watcher" 2>/dev/null
    echo "gpu queue: $step ended rc=$rc $(date -u +%FT%TZ) $(tail -n 1 "$log" | cut -c1-200)"
    [ -e "$Q/STOP" ] && { echo "gpu queue: STOP, ending"; exit 0; }
    if [ "$rc" -ne 0 ] && tail -n 20 "$log" | grep -qE "gpu_job: refused|MemAvailable below floor"; then
      echo "gpu queue: $step waits 10 minutes for memory"; sleep 600; continue  # other jobs come and go
    fi
    break
  done
  if [ "$rc" -ne 0 ]; then
    if tail -n 20 "$log" | grep -q "nothing to transcribe"; then echo "gpu queue: $step had nothing left"; continue; fi
    echo "gpu queue: stopping on failure"; exit "$rc"
  fi
  [ -e "$out/summary.json" ] || { echo "gpu queue: $step not complete (MAX_SLOTS reached?), ending"; exit 0; }
done
echo "gpu queue: all steps done $(date -u +%FT%TZ)"
