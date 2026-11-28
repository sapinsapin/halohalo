"""Cut one 30 s mono 16 kHz MP3 snippet from the middle of sampled podcast episodes, streaming only that span.

python3 sample_episodes.py SAMPLES.json OUT_DIR
SAMPLES.json is a list of {feed, idx, title, url, duration}. Output names are <feed>-e<idx>__<offset>.mp3, which
pam_lid.py reads. Existing snippets are kept. Network/CPU only.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def seconds(text):
    if not text:
        return 600.0
    total = 0.0
    for part in str(text).split(':'):
        total = total * 60 + float(part)
    return total


def cut(row, out):
    dur = seconds(row.get('duration'))
    if dur < 40:
        return row['feed'], row['idx'], 'too_short'
    off = int(min(max(dur * 0.4, 5), dur - 35))
    dest = out / f"{row['feed']}-e{row['idx']}__{off}.mp3"
    if dest.exists() and dest.stat().st_size:
        return row['feed'], row['idx'], 'exists'
    p = subprocess.run(['nice', '-n', '15', 'ffmpeg', '-hide_banner', '-nostdin', '-loglevel', 'error',
                        '-user_agent', 'curl/8.5.0', '-ss', str(off), '-t', '30', '-i', row['url'],
                        '-ac', '1', '-ar', '16000', '-c:a', 'libmp3lame', '-b:a', '48k', '-y', str(dest)],
                       capture_output=True, text=True, timeout=600)
    return row['feed'], row['idx'], p.returncode, p.stderr[-200:]


def main():
    rows = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        for result in ex.map(lambda r: cut(r, out), rows):
            print(*result, flush=True)


if __name__ == '__main__':
    main()
