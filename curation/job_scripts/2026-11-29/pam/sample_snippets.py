"""Language-check sampling: 30 s audio snippets from a few items per candidate source (no full downloads).

For each inventory in DISC/inventory/<id>.json pick N items spread evenly over the list (seeded by source id), and for
each fetch two 30 s sections (at 35% and 65% of the listed duration) with yt-dlp --download-sections, audio only,
converted to 16 kHz mono mp3 named <source>__<videoid>_<offset>.mp3 under DISC/snippets/<source>/. mms_lid.py from
2026-11-28/pam then reads DISC/snippets. One process, polite sleeps. A sign-in/bot wall is recorded in
DISC/snippet_errors.jsonl and the item is skipped, never worked around.

  python3 sample_snippets.py DISC_DIR [N_PER_SOURCE] [only_id ...]

YTDLP in the environment overrides the yt-dlp path (dwnd's by default); on the Mac, which YouTube does not wall,
use YTDLP=~/.local/bin/yt-dlp.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

YTDLP = os.path.expanduser(os.environ.get('YTDLP', '/home/iotim/chika-curation/.venv-compute/bin/yt-dlp'))


def main():
    disc = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    only = set(sys.argv[3:])
    errs = (disc / 'snippet_errors.jsonl').open('a')
    for inv_path in sorted((disc / 'inventory').glob('*.json')):
        inv = json.loads(inv_path.read_text())
        sid, items = inv['source_id'], inv['items']
        if (only and sid not in only) or not items:
            continue
        step = max(1, len(items) // n)
        picks = items[step // 2::step][:n]
        d = disc / 'snippets' / sid
        d.mkdir(parents=True, exist_ok=True)
        for it in picks:
            for frac in (0.35, 0.65):
                off = int(it['duration'] * frac)
                dest = d / f"{sid}__{it['id']}_{off}.mp3"
                if dest.exists():
                    continue
                tmp = d / f"tmp_{it['id']}_{off}"
                r = subprocess.run([YTDLP, '--no-playlist', '-f', 'bestaudio', '--no-progress', '--no-warnings', '--socket-timeout', '25',
                                    '--retries', '2', '--sleep-requests', '1', '--download-sections', f'*{off}-{off + 30}',
                                    '-o', str(tmp) + '.%(ext)s', 'https://www.youtube.com/watch?v=' + it['id']], capture_output=True, text=True)
                got = list(d.glob(tmp.name + '.*'))
                if r.returncode != 0 or not got:
                    errs.write(json.dumps(dict(source=sid, id=it['id'], offset=off, error=r.stderr.strip()[-300:])) + '\n')
                    errs.flush()
                    print('ERR', sid, it['id'], r.stderr.strip()[-160:], flush=True)
                    for g in got:
                        g.unlink()
                    time.sleep(5)
                    break
                subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', str(got[0]), '-t', '30', '-ac', '1', '-ar', '16000',
                                '-c:a', 'libmp3lame', '-b:a', '48k', str(dest)])
                got[0].unlink()
                print(sid, it['id'], off, (it.get('title') or '')[:70], flush=True)
                time.sleep(4)


if __name__ == '__main__':
    main()
