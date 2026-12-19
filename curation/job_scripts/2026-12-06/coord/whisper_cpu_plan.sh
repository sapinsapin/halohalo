#!/usr/bin/env bash
# The CPU plan for Cebuano and Ilocano on dwnd-01 (2026-12-06): longest clips first (tier a: 6 s and longer, then
# tier b: 3 s and longer, then tier c: 1 s and longer). Clips under 1 s are left out (under 2 % of pool hours and
# mostly not words). Sources that Gemini labels as mostly another language are left out (bisaya-banter is ~5 %
# Cebuano, subtle-ilokano-traits ~40 % Ilocano).
# Models: Cebuano = whisper-sota round 3 checkpoint (better than the published model on its test set and FLEURS);
# Ilocano and Kapampangan = the published fine-tunes (round 1 did not beat them).
# Mode since 2026-12-07 10:00 UTC: --cpu-autocast bfloat16-linear (48-clip check: 2.1x faster than float32, 1.23x
# faster than plain bfloat16 autocast, 40 of 48 drafts identical to float32, character agreement 0.997). Tags are
# <model>-bf16lin-<tier>. Earlier runs stay where they are and their clips are skipped: float32 (r3-cpu-a,
# pub-cpu-a, 2026-12-06) and bfloat16 autocast (r3-bf16-a, and the finished Kapampangan pub-bf16-a).
#
# Two lanes, one language each so they never meet on a step (Q=~/chika-curation/curation/outputs):
#   fast cores:  ONLY=ceb setsid nohup .../whisper_cpu_plan.sh >> $Q/whisper-cpu-queue-2026-12-06/queue.log 2>&1 < /dev/null &
#   slow cores:  ONLY=ilo CORES=0-4,10-14 THREADS=10 QDIR=$Q/whisper-cpu-queue-2026-12-06-slow \
#                setsid nohup .../whisper_cpu_plan.sh >> $Q/whisper-cpu-queue-2026-12-06-slow/queue.log 2>&1 < /dev/null &
# Without ONLY it is one lane that alternates the two languages. Stop a lane: touch <its queue dir>/STOP
# STEPS="<lang:pool:tag:min_seconds> ..." replaces the list below with an explicit one (2026-12-19, after Cebuano passed
# 500 h): give each lane a set of steps the other lane does not have. Two lanes must never share a step: asr_batch takes
# a non-blocking run lock, so the second one fails, and its input selection can change the first one's input.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export MODEL_ceb="--checkpoint $HOME/work/whisper-sota/runs/r3-ceb/sweep/sweep-20261204T095122/best"
export MODEL_ilo="--model sapinsapin/whisper-large-v3-pld-ilo-norm --revision 00f3c4812849d7abfc0bb3519741b466457368ab"
export MODEL_pam="--model sapinsapin/whisper-large-v3-pld-pam-norm --revision adbd714c4f2a8dd69e6d5ebb5972880d99588288"
export EXTRA_ceb="--exclude-sources bisaya-banter --cpu-autocast bfloat16-linear"
export EXTRA_ilo="--exclude-sources subtle-ilokano-traits --cpu-autocast bfloat16-linear"
export EXTRA_pam="--cpu-autocast bfloat16"  # the finished pub-bf16-a step, kept as it ran
# Eight threads may use all ten fast cores: a normal-priority job of another session that lands on a core this
# nice-19 run is pinned to stalls every thread at the next barrier, so leave the scheduler two cores of slack.
export CORES="${CORES:-5-9,15-19}"
Q="${QDIR:-$HOME/chika-curation/curation/outputs/whisper-cpu-queue-2026-12-06}"
steps=("pam:remote-pam-asr-archive-v1:pub-bf16-a:1")
for tier in a:6 b:3 c:1; do
  t="${tier%%:*}"; s="${tier##*:}"
  steps+=(
    "ceb:remote-ceb-asr-v5-v1:r3-bf16lin-$t:$s"      "ilo:remote-ilo-asr-v5-v1:pub-bf16lin-$t:$s"
    "ceb:remote-ceb-asr-rss-v1:r3-bf16lin-$t:$s"     "ilo:remote-ilo-asr-rss-v1:pub-bf16lin-$t:$s"
    "ceb:remote-ceb-asr-rss-new-v1:r3-bf16lin-$t:$s" "ilo:remote-ilo-asr-mac-archive-v1:pub-bf16lin-$t:$s"
    "ceb:remote-ceb-asr-radio-v1:r3-bf16lin-$t:$s"   "ilo:remote-ilo-asr-rss-new-v1:pub-bf16lin-$t:$s"
    "ceb:remote-ceb-asr-mac-archive-v1:r3-bf16lin-$t:$s" "ilo:remote-ilo-asr-rss-v2:pub-bf16lin-$t:$s"
  )
done
if [ -n "${STEPS:-}" ]; then read -r -a steps <<<"$STEPS"; fi
if [ -n "${ONLY:-}" ]; then  # one language only, so two lanes never meet on a step
  kept=(); for s in "${steps[@]}"; do [[ "$s" == "$ONLY:"* ]] && kept+=("$s"); done; steps=("${kept[@]}")
fi
exec "$here/whisper_cpu_queue.sh" "${THREADS:-8}" "$Q" "${steps[@]}"
