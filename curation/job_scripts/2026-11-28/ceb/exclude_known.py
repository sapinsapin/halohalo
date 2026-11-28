"""Mark items of a new collect ledger as excluded when their guid or enclosure URL is already in another ledger.

  python3 exclude_known.py --root .../acquire-ceb-rss-v2 --known .../restored-ceb-rss-v1/state.sqlite \
      --known .../acquire-ceb-rss-v1/state.sqlite --known-json mac_ledger_keys.json
--known-json: a JSON list of guid/url strings (for ledgers on another host). collect.discover keeps 'excluded'
items excluded on rediscovery, so `collect download` never fetches them. Only pending/failed items change.
"""
import argparse
import json
from pathlib import Path
import sqlite3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--known', type=Path, action='append', default=[])
    p.add_argument('--known-json', type=Path, action='append', default=[])
    a = p.parse_args()
    keys = set()
    for path in a.known:
        db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
        for guid, url in db.execute('SELECT guid, url FROM items'):
            keys.update(k for k in (guid, url) if k)
        db.close()
    for path in a.known_json:
        keys.update(json.loads(path.read_text()))
    db = sqlite3.connect(a.root / 'state.sqlite', timeout=30)
    rows = db.execute("SELECT id, guid, url FROM items WHERE status IN ('pending','failed')").fetchall()
    hit = [r[0] for r in rows if r[1] in keys or r[2] in keys]
    db.executemany("UPDATE items SET status='excluded', error='already in another Cebuano ledger (guid/url)' WHERE id=?",
                   [(i,) for i in hit])
    db.commit()
    total = db.execute("SELECT count(*), round(sum(estimated_seconds)/3600,1) FROM items WHERE status='pending'").fetchone()
    print(json.dumps({'known_keys': len(keys), 'checked': len(rows), 'excluded_now': len(hit), 'pending_items': total[0],
                      'pending_listed_hours': total[1]}))


if __name__ == '__main__':
    main()
