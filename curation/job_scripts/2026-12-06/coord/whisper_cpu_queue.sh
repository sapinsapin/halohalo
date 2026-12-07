#!/usr/bin/env bash
# CPU-only queue of whisper_pool.py runs on dwnd-01: no GPU, no GPU lock, nice 19, one run at a time.
# Steps run one after another; each is "<lang>:<pool>:<tag>:<min_seconds>". The model for a language comes from the
# environment: MODEL_<lang> (e.g. "--checkpoint DIR" or "--model ID --revision SHA") and optional EXTRA_<lang>
# (e.g. "--exclude-sources a,b"). CORES pins the run (taskset list): dwnd-01 has 10 fast cores (5-9,15-19) and 10
# slow ones, and a thread pool that straddles both runs at the speed of the slow ones.
# A finished step is skipped. Stop: touch <queue dir>/STOP (the running step pauses at its next chunk boundary).
# A step that ends because MemAvailable is under asr_batch's floor is retried every 10 minutes: other sessions' jobs
# on this box come and go, and the queue should outlast them rather than stop.
#
#   MODEL_ceb=... MODEL_ilo=... CORES=5-8,15-18 whisper_cpu_queue.sh <threads> <queue dir> <lang:pool:tag:min_seconds>...
set -uo pipefail
threads="$1"; qdir="$2"; shift 2
repo="$HOME/chika-curation/repo"; py="$HOME/chika-curation/.venv-batchasr/bin/python"
outputs="$HOME/chika-curation/curation/outputs"
mkdir -p "$qdir"; cd "$repo"
export HF_HUB_OFFLINE=1
pin=(); [ -n "${CORES:-}" ] && pin=(taskset -c "$CORES")
for step in "$@"; do
  IFS=: read -r lang pool tag minsec <<<"$step"
  [ -e "$qdir/STOP" ] && { echo "queue: STOP, ending before $step"; exit 0; }
  model_var="MODEL_$lang"; extra_var="EXTRA_$lang"
  model_args="${!model_var:?set MODEL_$lang}"; extra="${!extra_var:-}"
  out="$outputs/$pool/asr-$tag"
  if [ -e "$out/summary.json" ]; then echo "queue: $step already complete"; continue; fi
  while :; do
    [ -e "$qdir/STOP" ] && { echo "queue: STOP, ending before $step"; exit 0; }
    mkdir -p "$out"; rm -f "$out/STOP"
    echo "queue: $step starts $(date -u +%FT%TZ)"
    # shellcheck disable=SC2086
    nice -n 19 "${pin[@]}" "$py" curation/job_scripts/2026-12-06/coord/whisper_pool.py run --pool "$pool" --tag "$tag" \
        --language "$lang" --device cpu --threads "$threads" --batch-size 8 --chunk-rows 64 --min-seconds "$minsec" \
        $model_args $extra > "$qdir/$pool.$tag.json" 2>> "$qdir/$pool.$tag.log" &
    pid=$!
    echo "$pid $step" > "$qdir/current"
    while kill -0 "$pid" 2>/dev/null; do
      [ -e "$qdir/STOP" ] && touch "$out/STOP"
      sleep 30
    done
    wait "$pid"; rc=$?
    echo "queue: $step ended rc=$rc $(date -u +%FT%TZ) $(tr -d '\n ' < "$qdir/$pool.$tag.json" | cut -c1-220)"
    if [ "$rc" -ne 0 ] && tail -n 5 "$qdir/$pool.$tag.log" | grep -q "MemAvailable below floor"; then
      echo "queue: $step waits 10 minutes for memory"; sleep 600; continue
    fi
    break
  done
  if [ "$rc" -ne 0 ]; then
    if grep -q "nothing to transcribe" "$qdir/$pool.$tag.log"; then
      echo "queue: $step had nothing left"; rm -f "$out/checkpoint.json"; rmdir "$out" 2>/dev/null; continue
    fi
    echo "queue: stopping on failure"; exit "$rc"
  fi
  grep -q '"status": "paused"' "$qdir/$pool.$tag.json" && { echo "queue: paused, ending"; exit 0; }
done
echo "queue: all steps done $(date -u +%FT%TZ)"
