#!/bin/bash
cd /home/iotim/chika-curation/curation/outputs/rss-backlog-2026-11-22
printf '%s\n' ceb ilo fil | xargs -P 3 -I{} sh -c '/home/iotim/chika-curation/.venv-compute/bin/python -u rss_new.py {} > new-{}.log 2>&1'
echo ALL_EXITED
