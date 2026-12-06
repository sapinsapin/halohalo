#!/usr/bin/env bash
# The 2026-12-06 CPU plan for Cebuano and Ilocano on dwnd-01: longest clips first (tier a: 6 s and longer, then
# tier b: 3 s and longer, then tier c: 1 s and longer), alternating languages so both move. Clips under 1 s are
# left out (under 2 % of pool hours and mostly not words). Sources that Gemini labels as mostly another language
# are left out (bisaya-banter is ~5 % Cebuano, subtle-ilokano-traits ~40 % Ilocano).
# Models: Cebuano = whisper-sota round 3 checkpoint (better than the published model on its test set and FLEURS);
# Ilocano = the published fine-tune (round 1 did not beat it).
#
#   setsid nohup curation/job_scripts/2026-12-06/coord/whisper_cpu_plan.sh >> $Q/queue.log 2>&1 < /dev/null &
#   with Q=~/chika-curation/curation/outputs/whisper-cpu-queue-2026-12-06.   Stop: touch $Q/STOP
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export MODEL_ceb="--checkpoint $HOME/work/whisper-sota/runs/r3-ceb/sweep/sweep-20261204T095122/best"
export MODEL_ilo="--model sapinsapin/whisper-large-v3-pld-ilo-norm --revision 00f3c4812849d7abfc0bb3519741b466457368ab"
export EXTRA_ceb="--exclude-sources bisaya-banter"
export EXTRA_ilo="--exclude-sources subtle-ilokano-traits"
export CORES="${CORES:-5-8,15-18}"
Q="$HOME/chika-curation/curation/outputs/whisper-cpu-queue-2026-12-06"
steps=()
for tier in a:6 b:3 c:1; do
  t="${tier%%:*}"; s="${tier##*:}"
  steps+=(
    "ceb:remote-ceb-asr-v5-v1:r3-cpu-$t:$s"      "ilo:remote-ilo-asr-v5-v1:pub-cpu-$t:$s"
    "ceb:remote-ceb-asr-rss-v1:r3-cpu-$t:$s"     "ilo:remote-ilo-asr-rss-v1:pub-cpu-$t:$s"
    "ceb:remote-ceb-asr-rss-new-v1:r3-cpu-$t:$s" "ilo:remote-ilo-asr-mac-archive-v1:pub-cpu-$t:$s"
    "ceb:remote-ceb-asr-radio-v1:r3-cpu-$t:$s"   "ilo:remote-ilo-asr-rss-new-v1:pub-cpu-$t:$s"
    "ceb:remote-ceb-asr-mac-archive-v1:r3-cpu-$t:$s" "ilo:remote-ilo-asr-rss-v2:pub-cpu-$t:$s"
  )
done
exec "$here/whisper_cpu_queue.sh" 8 "$Q" "${steps[@]}"
