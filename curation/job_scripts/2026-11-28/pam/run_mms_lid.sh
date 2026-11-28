#!/usr/bin/env bash
# launched on dwnd: MMS-LID over pam test snippets (CPU only)
set -u
cd ~/chika-curation/repo && git pull -q --ff-only
O=~/chika-curation/curation/outputs/pam-source-check-2026-11-28
mkdir -p $O/lid_in && ln -sfn ~/chika-curation/curation/outputs/radio-test-pam-2026-11-28/snippets $O/lid_in/radio-2026-11-28 && ln -sfn $O/podcast_snippets $O/lid_in/podcasts
export CUDA_VISIBLE_DEVICES= HF_HOME=$O/hf-cache LID_THREADS=6 OMP_NUM_THREADS=6
nice -n 15 ~/chika-curation/.venv-batchasr/bin/python -u curation/job_scripts/2026-11-28/pam/mms_lid.py $O/lid_in $O/mms_lid.jsonl > $O/mms_lid.log 2>&1
echo exit $? >> $O/mms_lid.log
