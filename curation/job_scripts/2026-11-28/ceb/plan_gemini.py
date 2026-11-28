"""Freeze the Gemini transcription plan for a Cebuano clip pool (run on dwnd; writes only into --work).

  python3 plan_gemini.py --pool .../remote-ceb-asr-rss-v1/input.jsonl --work .../remote-ceb-gemini-rss-v1 \
      --exclude .../antigravity-gemini-mac-pending-v1/chika_manifests/ceb.jsonl --exclude .../ceb_queue.jsonl ...

Drops rows whose id, audio_sha256 or recording already appears in any --exclude manifest (Antigravity's queue and
outputs, published configs). Order: deterministic hash shuffle inside priority tiers, so partial progress is a
uniform sample of each tier and every request mixes recordings. Tiers come from the per-show Cebuano share measured
by Antigravity's LID on 2026-11-28 (--low-priority shows go last). Chunks of --chunk ids.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--exclude', type=Path, action='append', default=[])
    p.add_argument('--chunk', type=int, default=1000)
    p.add_argument('--mid-priority', default='kasikas,wanbats-ra-besh')
    p.add_argument('--low-priority', default='bisaya-banter')
    p.add_argument('--remote-host', default='dwnd')
    a = p.parse_args()
    plan_path = a.work / 'plan.json'
    if plan_path.exists():
        raise SystemExit(f'{plan_path} exists; plans are frozen')
    ids, shas, recs = set(), set(), set()
    for path in a.exclude:
        for line in path.open():
            if not line.strip():
                continue
            r = json.loads(line)
            ids.add(r.get('id'))
            shas.add(r.get('audio_sha256'))
            if r.get('recording_id'):
                recs.add((r.get('source_id'), r['recording_id']))
    mid, low = set(a.mid_priority.split(',')), set(a.low_priority.split(','))
    rows, dropped = [], {'id': 0, 'sha': 0, 'recording': 0}
    for line in a.pool.open():
        r = json.loads(line)
        if r['id'] in ids:
            dropped['id'] += 1
        elif r['audio_sha256'] in shas:
            dropped['sha'] += 1
        elif (r['source_id'], r['recording_id']) in recs:
            dropped['recording'] += 1
        else:
            tier = 2 if r['source_id'] in low else 1 if r['source_id'] in mid else 0
            rows.append((tier, hashlib.sha256(('ceb-gemini-v1' + r['id']).encode()).hexdigest(), r['id'], r['duration'], r['source_id']))
    rows.sort()
    order = [r[2] for r in rows]
    chunks = [order[k:k + a.chunk] for k in range(0, len(order), a.chunk)]
    tiers = {}
    for t, _, _, d, s in rows:
        x = tiers.setdefault(str(t), {'rows': 0, 'hours': 0.0, 'sources': set()})
        x['rows'] += 1
        x['hours'] += d / 3600
        x['sources'].add(s)
    a.work.mkdir(parents=True, exist_ok=True)
    plan = {
        'pool': str(a.pool.resolve()), 'pool_sha256': hashlib.sha256(a.pool.read_bytes()).hexdigest(),
        'excludes': {str(x): hashlib.sha256(x.read_bytes()).hexdigest() for x in a.exclude},
        'dropped': dropped, 'rows': len(order), 'hours': round(sum(r[3] for r in rows) / 3600, 3),
        'tiers': {k: {'rows': v['rows'], 'hours': round(v['hours'], 3), 'sources': sorted(v['sources'])} for k, v in tiers.items()},
        'chunk_size': a.chunk, 'remote_host': a.remote_host, 'remote_work': str(a.work.resolve()),
        'encoding': 'ogg/opus mono 16 kHz 24 kb/s (application voip) transcoded from the clip FLAC for the request only; '
                    'rows stay bound to the FLAC audio_sha256',
        'chunks': chunks,
    }
    plan_path.write_text(json.dumps(plan))
    print(json.dumps({k: v for k, v in plan.items() if k != 'chunks'}, indent=1), len(chunks), 'chunks')


if __name__ == '__main__':
    main()
