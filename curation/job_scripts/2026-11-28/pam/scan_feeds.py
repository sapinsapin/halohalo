"""Second discovery stage: fetch every feed that a Kapampangan keyword returned and count Kapampangan markers in the
whole RSS text (channel and episode titles/descriptions), because directory search matches loosely.

python3 scan_feeds.py SEARCH_HITS.json OUT.json
Only RSS XML is fetched. Output rows are sorted by marker count; facts come from discover_podcasts.parse_feed.
"""
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from discover_podcasts import UA, parse_feed  # noqa: E402

CORE_TERMS = {
    'kapampangan', 'capampangan', 'amanung sisuan', 'amanung kapampangan', 'balita kapampangan', 'misa kapampangan',
    'sermon kapampangan', 'kapampangan bible', 'kapampangan gospel', 'kapampangan news', 'kapampangan podcast',
    'kapampangan radio', 'kapampangan story', 'kapampangan kuwentu', 'kapampangan music', 'kapampangan church',
    'kapampangan homily', 'kapampangan language', 'learn kapampangan', 'bible kapampangan', 'kapampangan sermon',
    'pampangan', 'pampango', 'pampanga news', 'pampanga', 'mayap a abak', 'kaluguran', 'ing salita ning dios',
    'archdiocese of san fernando', 'pampangueno', 'sinukwan', 'siuala', 'cltv36', 'angeles city', 'angeles pampanga',
    'san fernando pampanga', 'clark pampanga', 'mabalacat', 'guagua', 'lubao', 'porac', 'arayat', 'macabebe',
    'mexico pampanga', 'bacolor', 'apalit', 'candaba', 'magalang', 'floridablanca', 'tarlac', 'capas tarlac',
}
# Strong markers: the language name, or function-word bigrams that are Kapampangan and not Tagalog.
STRONG = re.compile(r'kapampangan|capampangan|kapampángan|amanung|pampanga|pampango|kaluguran|ning dios|king dios|'
                    r'apung guinu|apung ginu|mayap a (?:abak|gatpanapun|bengi|aldo)|ing salita|e ku balu|'
                    r'nanu ya|nung nanu|atin ku|ali ku|\bkeng\b|kekami|kekayu|karela', re.I)


def scan(feed):
    try:
        with urllib.request.urlopen(urllib.request.Request(feed, headers=UA), timeout=45) as r:
            text = r.read(8_000_000).decode('utf-8', 'ignore')
    except Exception as e:
        return dict(feed=feed, error=str(e)[:160], markers={})
    counts = {}
    for m in STRONG.finditer(text):
        k = m.group(0).lower()
        counts[k] = counts.get(k, 0) + 1
    return dict(feed=feed, markers=counts, name_hits=sum(v for k, v in counts.items() if 'pampang' in k or 'amanung' in k))


def main():
    hits = json.loads(Path(sys.argv[1]).read_text())
    first = {}
    for h in hits:
        if h['term'] in CORE_TERMS:
            first.setdefault(h['feed'], h)
    print(len(first), 'feeds to scan', file=sys.stderr)
    with ThreadPoolExecutor(12) as ex:
        scanned = list(ex.map(scan, first))
    keep = [s for s in scanned if s.get('name_hits', 0) >= 1 or sum(s['markers'].values()) >= 8]
    with ThreadPoolExecutor(8) as ex:
        facts = list(ex.map(parse_feed, [first[s['feed']] for s in keep]))
    for s, f in zip(keep, facts):
        f.update(markers=s['markers'], name_hits=s['name_hits'])
    facts.sort(key=lambda r: -(r['name_hits'] * 10 + sum(r['markers'].values())))
    Path(sys.argv[2]).write_text(json.dumps(dict(scanned=len(scanned), errors=sum('error' in s for s in scanned),
                                                 kept=facts), indent=1, ensure_ascii=False))
    print(len(keep), 'kept', file=sys.stderr)


if __name__ == '__main__':
    main()
