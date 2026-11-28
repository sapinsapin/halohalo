#!/usr/bin/env bash
# CPU MMS-LID over the radio probe snippets as they land (dwnd; never the GPU). Resumable: mms_lid.py skips snippets
# already in the output. Exits once every probe slot has a .done marker and a final pass has run.
# usage: probe_lid_loop.sh [PROBE_DIR]   (default ~/chika-curation/curation/outputs/radio-test-pam-2026-11-28)
set -u
P=${1:-$HOME/chika-curation/curation/outputs/radio-test-pam-2026-11-28}
REPO=$HOME/chika-curation/repo
export CUDA_VISIBLE_DEVICES= HF_HOME=$HOME/chika-curation/curation/outputs/pam-source-check-2026-11-28/hf-cache \
  LID_THREADS=6 OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1
slots=$(python3 -c "import sys; sys.path.insert(0,'$REPO/curation/job_scripts/2026-11-28/pam'); import radio_probe_schedule as r; print(len(r.DEFAULT_SLOTS))")
while true; do
  done_n=$(ls "$P"/slots/*.done 2>/dev/null | wc -l)
  if [ -d "$P/snippets" ]; then
    nice -n 15 "$HOME/chika-curation/.venv-batchasr/bin/python" -u "$REPO/curation/job_scripts/2026-11-28/pam/mms_lid.py" \
      "$P/snippets" "$P/mms_lid.jsonl" >> "$P/mms_lid.log" 2>&1
  fi
  echo "$(date -u +%FT%TZ) pass done; slots done $done_n/$slots" >> "$P/probe_lid_loop.log"
  [ "$done_n" -ge "$slots" ] && break
  sleep 1800
done
