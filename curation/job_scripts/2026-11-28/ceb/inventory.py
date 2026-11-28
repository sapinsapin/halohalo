"""Cebuano hours inventory: raw acquired, VAD-retained and transcribed, deduplicated. Read-only, standard library.

Run once per host, then merge:
  python3 inventory.py scan --host dwnd --out dwnd.json ROOT...   (roots are output dirs to walk)
  python3 inventory.py merge --out merged.json dwnd.json mac.json

Raw recordings come from collect ledgers (state.sqlite items), archive/radio receipts (*.json or status.json with a
downloaded/acquired state) and canonical import snapshots (snapshots/*/manifest.jsonl). They are deduplicated by
episode key (RSS item id = recording_id, YouTube id, radio station:stamp) and then by original file SHA-256.
VAD hours come from vad/manifest.jsonl pools: per original recording the largest pool is kept, so two VAD runs of
the same recording count once. Transcribed hours are rows with a nonempty sentence in the given transcript
manifests, deduplicated by clip audio_sha256. All hours are file runtime (raw) or padded candidate duration (VAD),
not verified speech.
"""
import argparse
import glob
import json
import os
from pathlib import Path
import sqlite3
import sys

RAW_OK = {'downloaded', 'remote', 'previously_prepared'}


def rss_ledger(path, out):
    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    try:
        langs = {r['id']: r['language'] for r in db.execute('SELECT id, language FROM sources')}
        for r in db.execute('SELECT id, source_id, url, guid, status, sha256, duration, estimated_seconds FROM items'):
            if r['status'] not in RAW_OK:
                continue
            if langs.get(r['source_id'], 'ceb') != 'ceb':
                continue
            out.append(dict(key='rss:' + r['id'], sha256=r['sha256'], hours=(r['duration'] or r['estimated_seconds'] or 0) / 3600,
                            source_id=r['source_id'], kind='rss', root=str(Path(path).parent), status=r['status'],
                            guid=r['guid'], url=r['url'], measured=r['duration'] is not None))
    finally:
        db.close()


def receipt(path, out):
    try:
        d = json.loads(Path(path).read_text())
    except (ValueError, OSError):
        return
    if not isinstance(d, dict):
        return
    state = d.get('status') or d.get('state')
    lang = d.get('language') or d.get('candidate_language')
    if state not in ('downloaded', 'acquired', 'partial') or lang != 'ceb':
        return
    dur = d.get('duration')
    if not dur:
        return
    if d.get('source_kind') == 'live_radio' or 'station' in d:
        key, kind = 'radio:' + d['id'], 'radio'
    else:
        key, kind = 'yt:' + str(d['id']), d.get('source_kind', 'archive')
    out.append(dict(key=key, sha256=d.get('audio_sha256'), hours=float(dur) / 3600, source_id=d.get('source_id') or d.get('station'),
                    kind=kind, root=str(Path(path).parent), status=state, measured=True))


def canonical(path, out):
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('language') != 'ceb':
            continue
        rid = str(r['recording_id'])
        key = ('rss:' + rid) if len(rid) == 32 and all(c in '0123456789abcdef' for c in rid) else ('yt:' + rid)
        out.append(dict(key=key, sha256=r.get('audio_sha256'), hours=float(r['duration']) / 3600, source_id=r['source_id'],
                        kind='canonical', root=str(Path(path).parent), status='imported', measured=True))


def vad_pool(path):
    rows = hours = 0
    per_rec = {}
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('language') not in ('ceb', None):
            continue
        rows += 1
        h = float(r['duration']) / 3600
        hours += h
        prov = r.get('provenance') or {}
        rec = prov.get('original_audio_sha256') or r.get('recording_id')
        per_rec[rec] = per_rec.get(rec, 0) + h
    return dict(path=str(path), rows=rows, hours=hours, per_recording=per_rec)


def transcripts(path):
    clips = {}
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('language') not in ('ceb', None):
            continue
        text = (r.get('sentence') or '').strip()
        clips[r['audio_sha256']] = dict(hours=float(r['duration']) / 3600, nonempty=bool(text),
                                        lid=(r.get('lid') or {}).get('matches_expected'))
    return dict(path=str(path), clips=clips)


def scan(args):
    raw, vads, trans = [], [], []
    for root in args.roots:
        root = Path(root)
        for p in root.rglob('state.sqlite'):
            if 'hf-cache' in p.parts:
                continue
            try:
                rss_ledger(p, raw)
            except sqlite3.DatabaseError:
                pass
        for p in root.rglob('*.json'):
            n = p.name
            if n.endswith('.info.json') or 'hf-cache' in p.parts or 'feeds' in p.parts:
                continue
            if p.stat().st_size > 2_000_000:
                continue
            receipt(p, raw)
        for p in root.glob('snapshots/*/manifest.jsonl'):
            canonical(p, raw)
        for p in root.rglob('vad/manifest.jsonl'):
            vads.append(vad_pool(p))
    for t in args.transcripts:
        trans.append(transcripts(t))
    Path(args.out).write_text(json.dumps(dict(host=args.host, raw=raw, vad=vads, transcripts=trans)))
    print(json.dumps(dict(host=args.host, raw=len(raw), vad=len(vads), transcripts=len(trans))))


def merge(args):
    raw, vads, trans = [], [], []
    for f in args.inputs:
        d = json.loads(Path(f).read_text())
        for r in d['raw']:
            r['host'] = d['host']
        raw += d['raw']
        vads += d['vad']
        trans += d['transcripts']
    # Raw: first by episode key, then by file hash. Prefer measured ledger rows over canonical copies.
    rank = {'rss': 0, 'youtube': 0, 'radio': 0, 'archive': 0, 'canonical': 1}
    raw.sort(key=lambda r: (rank.get(r['kind'], 0), not r['measured']))
    by_key, seen_sha = {}, {}
    dup_sha = 0
    for r in raw:
        if r['key'] in by_key:
            continue
        if r['sha256'] and r['sha256'] in seen_sha:
            dup_sha += 1
            continue
        by_key[r['key']] = r
        if r['sha256']:
            seen_sha[r['sha256']] = r['key']
    by_source = {}
    for r in by_key.values():
        s = by_source.setdefault(r['source_id'], dict(source_id=r['source_id'], kind=r['kind'], recordings=0, raw_hours=0.0, hosts=set()))
        s['recordings'] += 1
        s['raw_hours'] += r['hours']
        s['hosts'].add(r['host'])
    # VAD: per original recording keep the largest pool contribution.
    best = {}
    for v in vads:
        for rec, h in v['per_recording'].items():
            if h > best.get(rec, (0, ''))[0]:
                best[rec] = (h, v['path'])
    vad_hours = sum(h for h, _ in best.values())
    # Transcripts: dedupe by clip hash; a nonempty transcript anywhere wins.
    clips = {}
    for t in trans:
        for sha, c in t['clips'].items():
            prev = clips.get(sha)
            if prev is None or (c['nonempty'] and not prev['nonempty']):
                clips[sha] = dict(c, path=t['path'])
    per_manifest = {}
    for sha, c in clips.items():
        m = per_manifest.setdefault(c['path'], dict(rows=0, hours=0.0, nonempty_hours=0.0, lid_match_hours=0.0))
        m['rows'] += 1
        m['hours'] += c['hours']
        if c['nonempty']:
            m['nonempty_hours'] += c['hours']
        if c['lid']:
            m['lid_match_hours'] += c['hours']
    out = dict(
        raw_recordings=len(by_key), raw_hours=round(sum(r['hours'] for r in by_key.values()), 2),
        raw_dropped_same_sha=dup_sha,
        raw_by_source=sorted(({**s, 'raw_hours': round(s['raw_hours'], 2), 'hosts': sorted(s['hosts'])} for s in by_source.values()),
                             key=lambda s: -s['raw_hours']),
        vad_recordings=len(best), vad_padded_hours=round(vad_hours, 2),
        vad_pools=[dict(path=v['path'], rows=v['rows'], hours=round(v['hours'], 2)) for v in vads],
        transcribed_clips=sum(1 for c in clips.values() if c['nonempty']),
        transcribed_hours=round(sum(c['hours'] for c in clips.values() if c['nonempty']), 2),
        transcribed_by_manifest={k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in per_manifest.items()},
        keys=sorted(by_key),
        guids=sorted({r.get('guid') for r in by_key.values() if r.get('guid')} | {r.get('url') for r in by_key.values() if r.get('url')}),
    )
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ('keys', 'guids', 'raw_by_source')}, indent=1))
    for s in out['raw_by_source']:
        print(s)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('scan')
    s.add_argument('--host', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--transcripts', action='append', default=[])
    s.add_argument('roots', nargs='+')
    m = sub.add_parser('merge')
    m.add_argument('--out', required=True)
    m.add_argument('inputs', nargs='+')
    a = p.parse_args()
    scan(a) if a.cmd == 'scan' else merge(a)


if __name__ == '__main__':
    main()
