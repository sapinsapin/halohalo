#!/bin/bash
# New RSS episodes on dwnd, one connection per language. args: lang max_hours max_source_hours
cd $HOME/chika-curation
exec nice -n 15 .venv-compute/bin/python -u -m curation.collect download --root curation/outputs/acquire-$1-rss-v1 --max-hours $2 --max-source-hours $3 --min-free-gib 200 --max-attempts 3 --delay 2
