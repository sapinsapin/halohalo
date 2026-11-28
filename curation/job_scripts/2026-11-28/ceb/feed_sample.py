"""Sample candidate podcast feeds for a language check (run on dwnd; network + ffmpeg, no GPU).

  python3 feed_sample.py --registry curation/source_candidates_2026-11-25.json --language ceb --out /tmp/claude-ceb/feeds

For each feed: fetch the RSS (20 MiB cap), list enclosures, pick --per-feed episodes spread evenly over the feed and
cut a 30 s excerpt starting at --offset seconds straight from the enclosure URL (ffmpeg reads only what it needs) as
ogg/opus. Writes <out>/<feed>__<k>.opus and <out>/feeds.json (episode metadata, listed hours, sample picks).
Nothing is added to any ledger.
"""
import argparse
import json
from pathlib import Path
import subprocess
import urllib.request
import xml.etree.ElementTree as ET

ITUNES = '{http://www.itunes.com/dtds/podcast-1.0.dtd}'
AGENT = 'sapinsapin-chika-curation/1.0 (+https://github.com/sapinsapin/halohalo)'


def seconds(v):
    try:
        t = 0.0
        for part in (v or '').split(':'):
            t = t * 60 + float(part)
        return t or None
    except ValueError:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', type=Path, required=True)
    p.add_argument('--language', default='ceb')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--per-feed', type=int, default=5)
    p.add_argument('--offset', type=int, default=240)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    feeds = [f for f in json.loads(a.registry.read_text())['podcast_feeds'] if f.get('language') == a.language]
    report = []
    for feed in feeds:
        row = {'id': feed['id'], 'url': feed['url']}
        try:
            req = urllib.request.Request(feed['url'], headers={'User-Agent': AGENT})
            body = urllib.request.urlopen(req, timeout=60).read(20 * 2**20 + 1)
            items = []
            for it in ET.fromstring(body).iter('item'):
                enc = next((e for e in it.findall('enclosure') if e.get('url')), None)
                if enc is None:
                    continue
                items.append({'title': it.findtext('title'), 'guid': it.findtext('guid') or enc.get('url'), 'url': enc.get('url'),
                              'seconds': seconds(it.findtext(ITUNES + 'duration')), 'bytes': int(enc.get('length') or 0) or None})
            row['episodes'] = len(items)
            row['listed_hours'] = round(sum(i['seconds'] or 0 for i in items) / 3600, 1)
            row['episodes_without_duration'] = sum(1 for i in items if not i['seconds'])
            row['bytes_hours_128k'] = round(sum(i['bytes'] or 0 for i in items) / 16000 / 3600, 1)
            picks = sorted({round(k * (len(items) - 1) / max(1, a.per_feed - 1)) for k in range(a.per_feed)}) if items else []
            row['samples'] = []
            for k, idx in enumerate(picks):
                it = items[idx]
                off = a.offset if not it['seconds'] or it['seconds'] > a.offset + 60 else max(0, int(it['seconds'] / 3))
                dst = a.out / f"{feed['id']}__{k}.opus"
                rc = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-user_agent', AGENT,
                                     '-ss', str(off), '-t', '30', '-i', it['url'], '-vn', '-ac', '1', '-ar', '16000',
                                     '-c:a', 'libopus', '-b:a', '24k', '-f', 'ogg', str(dst)], timeout=240).returncode
                row['samples'].append({'k': k, 'index': idx, 'title': it['title'], 'offset': off, 'ok': rc == 0 and dst.exists()})
        except Exception as e:
            row['error'] = str(e)[:300]
        report.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'samples'}), flush=True)
    (a.out / 'feeds.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
