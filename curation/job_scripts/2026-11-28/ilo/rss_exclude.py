"""Mark items in a new RSS ledger as excluded when the same episode was already acquired in another ledger.

python3 rss_exclude.py --root NEW_ROOT --ledger OTHER/state.sqlite [--ledger ...] [--items mac_items.json] [--apply]

An item matches when its ledger id (sha256(source_id + guid)), its enclosure URL or its guid equals an item that is
downloaded, remote or previously_prepared elsewhere. --items is a JSON list of {id, url, guid, status, root} exported
from a ledger on another host. Only pending/failed items are changed; dry run unless --apply.
"""
import argparse, json, sqlite3
from datetime import datetime, timezone
from pathlib import Path

DONE = ('downloaded', 'remote', 'previously_prepared')
p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--ledger', type=Path, action='append', default=[])
p.add_argument('--items', type=Path)
p.add_argument('--apply', action='store_true')
a = p.parse_args()
seen = {}
for led in a.ledger:
    db = sqlite3.connect(f'file:{led}?mode=ro', uri=True)
    for iid, url, guid, st in db.execute('SELECT id,url,guid,status FROM items'):
        if st in DONE:
            for k in (iid, url, guid):
                if k: seen.setdefault(k, f'{led.parent.name}:{st}')
    db.close()
if a.items:
    for r in json.loads(a.items.read_text()):
        if r['status'] in DONE:
            for k in (r['id'], r.get('url'), r.get('guid')):
                if k: seen.setdefault(k, f"{r['root']}:{r['status']}")
db = sqlite3.connect(a.root / 'state.sqlite', timeout=30)
rows = db.execute("SELECT id,url,guid,status,source_id FROM items").fetchall()
hits, counts = [], {}
for iid, url, guid, st, sid in rows:
    where = seen.get(iid) or seen.get(url) or seen.get(guid)
    if where and st in ('pending', 'failed'):
        hits.append((iid, where)); counts[sid] = counts.get(sid, 0) + 1
if a.apply:
    now = datetime.now(timezone.utc).isoformat()
    for iid, where in hits:
        db.execute("UPDATE items SET status='excluded', error=?, updated_at=? WHERE id=?",
                   (f'already acquired in {where}', now, iid))
        db.execute('INSERT INTO events VALUES(?,?,?,?)', (now, iid, 'excluded_already_acquired', where))
    db.commit()
left = db.execute("SELECT source_id,status,count(*) FROM items GROUP BY 1,2").fetchall()
print(json.dumps({'items': len(rows), 'excluded_now': len(hits), 'by_source': counts, 'applied': a.apply,
                  'ledger_after': left}))
