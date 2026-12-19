#!/bin/bash
# Start one CPU lane of the Whisper draft plan on dwnd-01, detached:  lane.sh fast|slow
# ~/chika-curation/lane.sh on dwnd calls this file. Restart both lanes after any dwnd reboot (nothing else does).
# Stop a lane: touch <its queue dir>/STOP (the running step pauses at its next chunk boundary and resumes on restart).
#
# 2026-12-19: Cebuano passed 500 h (ledger 504.9 h), so both lanes now draft Ilocano, each on its own step list (STEPS);
# the two lists never share a step. The fast lane ends with the last Cebuano tier-c steps for margin.
# Before 2026-12-19: fast = ONLY=ceb, slow = ONLY=ilo (whisper_cpu_plan.sh default order).
O=$HOME/chika-curation/curation/outputs
cd "$HOME/chika-curation/repo" || exit 1
case "$1" in
  slow)
    export CORES=0-4,10-14 THREADS=10 QDIR=$O/whisper-cpu-queue-2026-12-06-slow
    export STEPS="ilo:remote-ilo-asr-rss-v1:pub-bf16lin-b:3 ilo:remote-ilo-asr-mac-archive-v1:pub-bf16lin-b:3
      ilo:remote-ilo-asr-v5-v1:pub-bf16lin-c:1 ilo:remote-ilo-asr-rss-v1:pub-bf16lin-c:1
      ilo:remote-ilo-asr-mac-archive-v1:pub-bf16lin-c:1" ;;
  fast)
    export QDIR=$O/whisper-cpu-queue-2026-12-06
    export STEPS="ilo:remote-ilo-asr-rss-v2:pub-bf16lin-b:3 ilo:remote-ilo-asr-rss-new-v1:pub-bf16lin-b:3
      ilo:remote-ilo-asr-rss-v2:pub-bf16lin-c:1 ilo:remote-ilo-asr-rss-new-v1:pub-bf16lin-c:1
      ceb:remote-ceb-asr-rss-new-v1:r3-bf16lin-c:1 ceb:remote-ceb-asr-radio-v1:r3-bf16lin-c:1
      ceb:remote-ceb-asr-mac-archive-v1:r3-bf16lin-c:1" ;;
  *) echo "usage: lane.sh fast|slow"; exit 2 ;;
esac
STEPS=$(echo $STEPS)  # one line
if ps -eo args | grep -F "$QDIR " | grep -q "[w]hisper_cpu_plan\|[w]hisper_cpu_queue"; then  # trailing space: -slow
  echo "$1 lane already running"; exit 0
fi
mkdir -p "$QDIR"; rm -f "$QDIR/STOP"
setsid nohup curation/job_scripts/2026-12-06/coord/whisper_cpu_plan.sh >> "$QDIR/queue.log" 2>&1 < /dev/null &
disown
echo "started $1 lane"
