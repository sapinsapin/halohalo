"""Kapampangan podcast discovery: iTunes Search API + Spreaker search, then parse each feed for facts.

python3 discover_podcasts.py OUT_DIR
Writes OUT_DIR/search_hits.json (every feed any keyword returned) and OUT_DIR/feeds.json (parsed facts for feeds whose
title/description/author mention a Kapampangan marker). Nothing is downloaded except RSS XML.
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KEYWORDS = [
    'kapampangan', 'capampangan', 'pampanga', 'pampangueno', 'pampangeño', 'amanung sisuan', 'amanung kapampangan',
    'balita kapampangan', 'misa kapampangan', 'sermon kapampangan', 'kapampangan bible', 'kapampangan gospel',
    'kapampangan news', 'kapampangan podcast', 'kapampangan radio', 'kapampangan story', 'kapampangan kuwentu',
    'kapampangan music', 'kapampangan church', 'kapampangan homily', 'angeles city', 'angeles pampanga',
    'san fernando pampanga', 'clark pampanga', 'tarlac', 'mabalacat', 'guagua', 'lubao', 'porac', 'arayat',
    'macabebe', 'mexico pampanga', 'bacolor', 'apalit', 'candaba', 'magalang', 'floridablanca', 'capas tarlac',
    'archdiocese of san fernando', 'holy angel university', 'ing salita ning dios', 'mayap a abak', 'kaluguran',
    'kapampangan language', 'learn kapampangan', 'pamagkalinga', 'sinukwan', 'siuala', 'bible kapampangan',
    'pampanga news', 'cltv36', 'central luzon news', 'kapampangan sermon', 'pampangan', 'pampango',
]
MARKERS = re.compile(r'kapampangan|capampangan|pampang|amanung|sisuan|kaluguran|mayap a|ing salita|angeles city|'
                     r'tarlac|mabalacat|guagua|lubao|porac|arayat|macabebe|bacolor|apalit|candaba|magalang|'
                     r'floridablanca|holy angel|central luzon|sinukwan', re.I)
UA = {'User-Agent': 'chika-curation/0.1 (research dataset discovery)'}


def get(url, timeout=30):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def itunes(term):
    out = []
    for country in ('PH', 'US'):
        q = urllib.parse.urlencode({'term': term, 'media': 'podcast', 'limit': 200, 'country': country})
        try:
            for r in json.loads(get('https://itunes.apple.com/search?' + q))['results']:
                if r.get('feedUrl'):
                    out.append(dict(src='itunes', term=term, title=r.get('collectionName', ''),
                                    author=r.get('artistName', ''), feed=r['feedUrl'],
                                    page=r.get('collectionViewUrl', ''), genre=r.get('primaryGenreName', ''),
                                    count=r.get('trackCount')))
        except Exception as e:
            print('itunes', term, country, e, file=sys.stderr)
        time.sleep(1.5)
    return out


def spreaker(term):
    out = []
    q = urllib.parse.urlencode({'type': 'shows', 'q': term, 'limit': 100})
    try:
        for r in json.loads(get('https://api.spreaker.com/v2/search?' + q))['response']['items']:
            out.append(dict(src='spreaker', term=term, title=r.get('title', ''), author=r.get('author_id', ''),
                            feed=f"https://www.spreaker.com/show/{r['show_id']}/episodes/feed",
                            page=r.get('site_url', ''), genre='', count=None))
    except Exception as e:
        print('spreaker', term, e, file=sys.stderr)
    return out


def duration_s(text):
    if not text:
        return None
    text = text.strip()
    if text.isdigit():
        return int(text)
    parts = text.split(':')
    try:
        s = 0
        for p in parts:
            s = s * 60 + float(p)
        return s
    except ValueError:
        return None


def parse_feed(hit):
    row = dict(hit)
    try:
        root = ET.fromstring(get(hit['feed'], timeout=60))
    except Exception as e:
        row['error'] = str(e)[:200]
        return row
    ns = {'itunes': 'http://www.itunes.com/dtds/podcast-1.0.dtd'}
    ch = root.find('channel')
    if ch is None:
        row['error'] = 'no channel'
        return row
    row['feed_title'] = (ch.findtext('title') or '').strip()
    row['feed_language'] = (ch.findtext('language') or '').strip()
    row['copyright'] = (ch.findtext('copyright') or '').strip()[:200]
    row['description'] = re.sub(r'\s+', ' ', re.sub('<[^>]+>', ' ', ch.findtext('description') or ''))[:400]
    items = ch.findall('item')
    secs, nbytes, known, dates, titles = 0.0, 0, 0, [], []
    for it in items:
        enc = it.find('enclosure')
        if enc is None:
            continue
        d = duration_s(it.findtext('itunes:duration', namespaces=ns))
        if d:
            secs += d
            known += 1
        try:
            nbytes += int(enc.get('length') or 0)
        except ValueError:
            pass
        dates.append(it.findtext('pubDate') or '')
        titles.append((it.findtext('title') or '').strip())
    row.update(episodes=len(items), episodes_with_duration=known, listed_hours=round(secs / 3600, 2),
               bytes_hours_128k=round(nbytes * 8 / 128000 / 3600, 2), first=dates[-1] if dates else '',
               latest=dates[0] if dates else '', sample_titles=titles[:6])
    return row


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    hits = []
    for term in KEYWORDS:
        hits += itunes(term)
        hits += spreaker(term)
    (out / 'search_hits.json').write_text(json.dumps(hits, indent=1, ensure_ascii=False))
    by_feed = {}
    for h in hits:
        by_feed.setdefault(h['feed'], h)
    marked = [h for h in by_feed.values() if MARKERS.search(f"{h['title']} {h['author']}")]
    print(len(hits), 'hits', len(by_feed), 'feeds', len(marked), 'title/author matches', file=sys.stderr)
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(parse_feed, marked))
    (out / 'feeds.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
