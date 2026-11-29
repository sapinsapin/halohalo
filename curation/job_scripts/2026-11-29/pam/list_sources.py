"""Metadata-only listing of candidate YouTube channels/playlists (yt-dlp --flat-playlist -J); no media is fetched.

Reads candidates.json (id, url, optional tabs, optional case-insensitive title regex "match"), lists the /videos and
/streams tabs, and writes per source:
  OUT/listing/<id>.<tab>.json   raw flat listing
  OUT/inventory/<id>.json       acquire_inventory input: {source_id, source_url, listed_at, items:[{id,title,duration,live_status}]}
Items under 60 s, without a duration, live or upcoming, or not matching the title regex are left out. A summary goes to
OUT/listing_summary.json. Resumable: existing raw listings are reused.

  python3 list_sources.py OUT_DIR [candidates.json] [only_id ...]
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

YTDLP = '/home/iotim/chika-curation/.venv-compute/bin/yt-dlp'


def main():
    out = Path(sys.argv[1])
    cfg = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name('candidates.json')
    only = set(sys.argv[3:])
    (out / 'listing').mkdir(parents=True, exist_ok=True)
    (out / 'inventory').mkdir(exist_ok=True)
    summary = json.loads((out / 'listing_summary.json').read_text()) if (out / 'listing_summary.json').exists() else {}
    for c in json.loads(cfg.read_text()):
        if only and c['id'] not in only:
            continue
        entries, errors = {}, []
        for tab in c.get('tabs', ['videos', 'streams']):
            raw = out / 'listing' / f"{c['id']}.{tab or 'list'}.json"
            if not raw.exists():
                url = c['url'] + ('/' + tab if tab else '')
                r = subprocess.run([YTDLP, '--flat-playlist', '-J', '--no-warnings', '--sleep-requests', '1', url], capture_output=True, text=True)
                if r.returncode != 0:
                    errors.append(f'{tab}: ' + r.stderr.strip()[-200:])
                    time.sleep(3)
                    continue
                raw.write_text(r.stdout)
                time.sleep(3)
            for e in json.loads(raw.read_text()).get('entries') or []:
                if e and e.get('id') and re.fullmatch(r'[A-Za-z0-9_-]{11}', e['id']):
                    entries.setdefault(e['id'], e)
        rx = re.compile(c['match'], re.I) if c.get('match') else None
        items = [dict(id=e['id'], title=e.get('title'), duration=e.get('duration'), live_status=e.get('live_status'))
                 for e in entries.values()
                 if (e.get('duration') or 0) >= 60 and e.get('live_status') not in ('is_live', 'is_upcoming')
                 and (rx is None or rx.search(e.get('title') or ''))]
        inv = dict(source_id=c['id'], source_url=c['url'], title_filter=c.get('match') or None,
                   listed_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), items=items)
        (out / 'inventory' / (c['id'] + '.json')).write_text(json.dumps(inv, indent=1, ensure_ascii=False))
        summary[c['id']] = dict(url=c['url'], listed=len(entries), listed_hours=round(sum((e.get('duration') or 0) for e in entries.values()) / 3600, 1),
                                kept=len(items), kept_hours=round(sum(i['duration'] for i in items) / 3600, 1), title_filter=c.get('match') or None, errors=errors)
        print(c['id'], summary[c['id']], flush=True)
        (out / 'listing_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
