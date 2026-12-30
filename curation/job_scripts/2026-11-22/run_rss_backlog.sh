#!/bin/bash
cd $HOME/chika-curation/curation/outputs/rss-backlog-2026-11-22
printf '%s\n' bik ceb ilo hil fil | xargs -P 3 -I{} sh -c '$HOME/chika-curation/.venv-compute/bin/python -u rss_backlog.py {} > {}.log 2>&1'
echo ALL_EXITED
