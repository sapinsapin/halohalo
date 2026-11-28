"""Raw acquired hours per language across hosts, deduped by original SHA256 and episode key.

Generalised from curation/job_scripts/2026-11-28/ilo/ilo_inventory.py (raw hours only).
  python3 inventory_raw.py dump --lang hil --outputs ~/chika-curation/curation/outputs --out dwnd_hil.json
  python3 inventory_raw.py dump --lang hil --outputs curation/outputs --out mac_hil.json      # on the Mac
  python3 inventory_raw.py merge dwnd_hil.json mac_hil.json
Raw = file runtime including music, ads and silence. Ledger rows count when downloaded, remote or previously prepared.
"""
import argparse
import glob
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

TOKENS = {'hil': ('hil', 'hiligaynon'), 'bik': ('bik', 'bikol', 'bcl'), 'fil': ('fil', 'taglish', 'tagalog'),
          'ceb': ('ceb', 'cebuano'), 'ilo': ('ilo', 'ilocano'), 'pam': ('pam', 'kapampangan')}
# Roots whose names do not carry the language (Hiligaynon was the first language).
EXTRA_LEDGERS = {'hil': ('rss',)}


def episode_key(r):
    prov = r.get('provenance') or {}
    if r.get('source_id', '').startswith(('abscbn', 'gma', 'youtube')) or 'youtube.com' in str(prov.get('source_url', '')):
        return 'yt:' + r['recording_id']
    return 'rec:' + r['source_id'] + ':' + r['recording_id']


def dump(lang, out):
    rows = []
    def add(sha, key, duration, source_id, kind, root):
        if duration:
            rows.append(dict(sha=sha, key=key, duration=float(duration), source_id=source_id, kind=kind, root=root))
    toks = TOKENS[lang]
    def ours(name):
        parts = name.lower().replace('_', '-').split('-')
        return any(t in parts or name.lower().startswith(t) for t in toks)
    for db_path in sorted(set(glob.glob(str(out / '*/state.sqlite')) + glob.glob(str(out / '*/*/state.sqlite')))):
        rel = Path(db_path).parent.relative_to(out)
        if not (any(ours(p) for p in rel.parts) or str(rel) in EXTRA_LEDGERS.get(lang, ())):
            continue
        db = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
        try:
            for sid, iid, sha, dur in db.execute("SELECT source_id,id,sha256,duration FROM items WHERE status IN "
                                                 "('downloaded','remote','previously_prepared')"):
                add(sha, 'rss:' + iid, dur, sid, 'rss', str(rel))
        except sqlite3.Error:
            pass
        db.close()
    for m in glob.glob(str(out / f'canonical-{lang}-*/snapshots/*/manifest.jsonl')):
        with open(m) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    add(r.get('audio_sha256'), episode_key(r), r.get('duration'), r.get('source_id'), 'canonical',
                        m.split('/')[-4])
    for st in glob.glob(str(out / f'radio-test-2026-11-28/{lang}/*/*/status.json')) + \
              glob.glob(str(out / f'radio-{lang}-*/*/*/status.json')) + \
              glob.glob(str(out / f'radio-probe-{lang}-*/*/*/status.json')):
        s = json.loads(Path(st).read_text())
        if s.get('state') in ('acquired', 'partial'):
            add(s.get('audio_sha256'), 'radio:' + s['id'], s.get('duration'), s['station'], 'radio', st.split('/')[-4])
    return rows


def merge(files):
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    recs = []
    for f in files:
        for r in json.loads(Path(f).read_text()):
            nodes = [n for n in (('sha:' + r['sha']) if r.get('sha') else None, r.get('key')) if n]
            for n in nodes[1:]:
                parent[find(nodes[0])] = find(n)
            recs.append((nodes[0], r))
    groups = defaultdict(list)
    for node, r in recs:
        groups[find(node)].append(r)
    by_kind = defaultdict(float); by_source = defaultdict(float)
    for g in groups.values():
        best = max(g, key=lambda r: r['duration'])
        by_kind[best['kind']] += best['duration'] / 3600
        by_source[best['source_id']] += best['duration'] / 3600
    total = sum(by_kind.values())
    return dict(raw_acquired_hours=round(total, 2), recordings=len(groups),
                by_kind={k: round(v, 2) for k, v in by_kind.items()},
                top_sources=[(k, round(v, 1)) for k, v in sorted(by_source.items(), key=lambda x: -x[1])[:15]])


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dump'); d.add_argument('--lang', required=True, choices=TOKENS)
    d.add_argument('--outputs', type=Path, required=True); d.add_argument('--out', type=Path, required=True)
    m = sub.add_parser('merge'); m.add_argument('files', nargs='+')
    a = p.parse_args()
    if a.cmd == 'dump':
        rows = dump(a.lang, a.outputs.expanduser())
        a.out.write_text(json.dumps(rows) + '\n')
        print(a.lang, len(rows), 'rows', round(sum(r['duration'] for r in rows) / 3600, 1), 'h before dedup')
    else:
        print(json.dumps(merge(a.files), indent=1))


if __name__ == '__main__':
    main()
