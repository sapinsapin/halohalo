#!/usr/bin/env bash
# The CPU plan for Cebuano and Ilocano on dwnd-01 (2026-12-06, bfloat16 since 2026-12-07): longest clips first
# (tier a: 6 s and longer, then tier b: 3 s and longer, then tier c: 1 s and longer), alternating languages so both
# move. Clips under 1 s are left out (under 2 % of pool hours and mostly not words). Sources that Gemini labels as
# mostly another language are left out (bisaya-banter is ~5 % Cebuano, subtle-ilokano-traits ~40 % Ilocano).
# Models: Cebuano = whisper-sota round 3 checkpoint (better than the published model on its test set and FLEURS);
# Ilocano and Kapampangan = the published fine-tunes (round 1 did not beat them).
# All steps use --cpu-autocast bfloat16 (2.7x faster than float32 on this CPU; 16-clip check: 12 identical drafts,
# character agreement with float32 0.988). Tags are <model>-bf16-<tier>; the float32 runs of 2026-12-06
# (r3-cpu-a, pub-cpu-a) stay where they are and their clips are skipped.
# The first step is the small Kapampangan archive pool, the second draft beside the finished Gemini lane.
#
#   setsid nohup curation/job_scripts/2026-12-06/coord/whisper_cpu_plan.sh >> $Q/queue.log 2>&1 < /dev/null &
#   with Q=~/chika-curation/curation/outputs/whisper-cpu-queue-2026-12-06.   Stop: touch $Q/STOP
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export MODEL_ceb="--checkpoint $HOME/work/whisper-sota/runs/r3-ceb/sweep/sweep-20261204T095122/best"
export MODEL_ilo="--model sapinsapin/whisper-large-v3-pld-ilo-norm --revision 00f3c4812849d7abfc0bb3519741b466457368ab"
export MODEL_pam="--model sapinsapin/whisper-large-v3-pld-pam-norm --revision adbd714c4f2a8dd69e6d5ebb5972880d99588288"
export EXTRA_ceb="--exclude-sources bisaya-banter --cpu-autocast bfloat16"
export EXTRA_ilo="--exclude-sources subtle-ilokano-traits --cpu-autocast bfloat16"
export EXTRA_pam="--cpu-autocast bfloat16"
# Eight threads may use all ten fast cores: a normal-priority job of another session that lands on a core this
# nice-19 run is pinned to stalls every thread at the next barrier, so leave the scheduler two cores of slack.
export CORES="${CORES:-5-9,15-19}"
Q="$HOME/chika-curation/curation/outputs/whisper-cpu-queue-2026-12-06"
steps=("pam:remote-pam-asr-archive-v1:pub-bf16-a:1")
for tier in a:6 b:3 c:1; do
  t="${tier%%:*}"; s="${tier##*:}"
  steps+=(
    "ceb:remote-ceb-asr-v5-v1:r3-bf16-$t:$s"      "ilo:remote-ilo-asr-v5-v1:pub-bf16-$t:$s"
    "ceb:remote-ceb-asr-rss-v1:r3-bf16-$t:$s"     "ilo:remote-ilo-asr-rss-v1:pub-bf16-$t:$s"
    "ceb:remote-ceb-asr-rss-new-v1:r3-bf16-$t:$s" "ilo:remote-ilo-asr-mac-archive-v1:pub-bf16-$t:$s"
    "ceb:remote-ceb-asr-radio-v1:r3-bf16-$t:$s"   "ilo:remote-ilo-asr-rss-new-v1:pub-bf16-$t:$s"
    "ceb:remote-ceb-asr-mac-archive-v1:r3-bf16-$t:$s" "ilo:remote-ilo-asr-rss-v2:pub-bf16-$t:$s"
  )
done
exec "$here/whisper_cpu_queue.sh" 8 "$Q" "${steps[@]}"
