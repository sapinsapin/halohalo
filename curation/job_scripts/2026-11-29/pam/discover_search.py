"""Metadata-only YouTube search for Kapampangan speech channels (yt-dlp --flat-playlist -J ytsearchN:query).

Writes one JSON per query into OUT/search/ and a channel tally OUT/search_channels.json (hits, summed listed
duration and sample titles per channel). No media is fetched. Resumable: finished queries are skipped.

  python3 discover_search.py OUT_DIR [N_PER_QUERY]
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

YTDLP = '/home/iotim/chika-curation/.venv-compute/bin/yt-dlp'
QUERIES = [
    'Balitang Kapampangan', 'PTV Balitang Kapampangan', 'Kapampangan news', 'CLTV36 Kapampangan', 'CLTV36 news',
    'CLTV36 balita', 'Kapampangan Mass', 'Misa Kapampangan', 'Banal a Misa Kapampangan', 'Homilia Kapampangan',
    'Kapampangan homily', 'Archdiocese of San Fernando Mass Kapampangan', 'Kapampangan sermon', 'Kapampangan preaching',
    'pamangaral Kapampangan', 'Kapampangan Bible study', 'amanung sisuan', 'Kapampangan vlog', 'Kapampangan podcast',
    'Kapampangan talk show', 'Kapampangan interview', 'Kapampangan documentary', 'Kapampangan story kuwentu',
    'Kapampangan drama', 'Kapampangan radio', 'RW 95.1 Pampanga', 'GV 99.1 Pampanga', 'Center for Kapampangan Studies',
    'Holy Angel University Kapampangan', 'Kapampangan language lesson', 'Kapampangan poetry crissotan',
    'Kapampangan comedy', 'Kapampangan reaction', 'mekeni Kapampangan', 'Kapampangan ku pagmaragul ku',
    'Kapampangan teleserye', 'Infomax Kapampangan', 'PEP TV Pampanga', 'Kapampangan Rosario', 'Kapampangan pasyon',
    'Kapampangan prayer pangadi', 'Kapampangan pamisabi', 'ing balen Kapampangan', 'Kapampangan full video',
    'Kapampangan live', 'Kapampangan livestream chika', 'Kapampangan dubbed', 'Kapampangan salita', 'Pampango speaking',
    'Aldo ning Kapampangan', 'Sinukwan festival Kapampangan', 'Kapampangan seminar', 'Kapampangan lecture',
    'Iglesia ni Cristo Kapampangan', 'Jehovah Kapampangan', 'Kapampangan gospel message', 'Dios Kapampangan pamagaral',
    'Kapampangan mayor speech', 'Kapampangan kwento', 'Kapampangan horror story', 'Kapampangan news today',
]


def main():
    out = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    (out / 'search').mkdir(parents=True, exist_ok=True)
    for q in QUERIES:
        dest = out / 'search' / (re.sub(r'[^a-z0-9]+', '-', q.lower()).strip('-') + '.json')
        if dest.exists() and dest.stat().st_size > 2:
            continue
        r = subprocess.run([YTDLP, '--flat-playlist', '-J', '--no-warnings', f'ytsearch{n}:{q}'], capture_output=True, text=True)
        if r.returncode != 0:
            print('FAILED', q, r.stderr[-300:], flush=True)
            dest.write_text('{}')
        else:
            dest.write_text(r.stdout)
            print(q, len(json.loads(r.stdout).get('entries', [])), flush=True)
        time.sleep(3)
    chans = {}
    for f in sorted((out / 'search').glob('*.json')):
        for e in json.loads(f.read_text() or '{}').get('entries') or []:
            c = chans.setdefault(e.get('channel_id') or '?', dict(channel=e.get('channel'), url=e.get('channel_url'), ids=set(), seconds=0, titles=[], queries=set()))
            if e['id'] in c['ids']:
                continue
            c['ids'].add(e['id'])
            c['seconds'] += e.get('duration') or 0
            c['queries'].add(f.stem)
            if len(c['titles']) < 6:
                c['titles'].append(e.get('title'))
    rows = sorted(({'channel_id': k, 'channel': v['channel'], 'url': v['url'], 'hits': len(v['ids']), 'hit_hours': round(v['seconds'] / 3600, 2),
                    'queries': sorted(v['queries']), 'titles': v['titles']} for k, v in chans.items()), key=lambda r: -r['hits'])
    (out / 'search_channels.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    for r in rows[:80]:
        print(r['hits'], r['hit_hours'], r['channel'], r['url'], '|', ' / '.join(t or '' for t in r['titles'][:3])[:160])


if __name__ == '__main__':
    main()
