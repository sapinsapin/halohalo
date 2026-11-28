#!/usr/bin/env bash
# Cut 30 s mono 16 kHz MP3 snippets from radio test captures for the Gemini language check.
# usage: cut_snippets.sh CAPTURE_ROOT SNIPPET_DIR [OFFSETS...]
# CAPTURE_ROOT holds <station>/<stamp>/capture.mka (acquire_radio layout). Output names are <station>__<offset>.mp3, the
# layout curation/job_scripts/2026-11-28/coord/station_lid.py reads. Existing snippets are kept.
set -euo pipefail
root=$1; out=$2; shift 2
offsets=("$@"); [ ${#offsets[@]} -gt 0 ] || offsets=(45 225 405 555)
mkdir -p "$out"
for audio in "$root"/*/*/capture.mka; do
  station=$(basename "$(dirname "$(dirname "$audio")")")
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$audio" 2>/dev/null || echo 0)
  for off in "${offsets[@]}"; do
    dest="$out/${station}__${off}.mp3"
    [ -s "$dest" ] && continue
    if awk -v d="$dur" -v o="$off" 'BEGIN{exit !(d >= o + 30)}'; then
      nice -n 15 ffmpeg -hide_banner -nostdin -loglevel error -ss "$off" -t 30 -i "$audio" -ac 1 -ar 16000 \
        -c:a libmp3lame -b:a 48k "$dest"
    fi
  done
done
ls "$out" | wc -l
