"""Freeze the Gemini transcription plan for a Kapampangan clip pool (run on dwnd; writes only into --work).

Copy of job_scripts/2026-11-28/ilo/plan_gemini.py (claude-ilo, itself from claude-ceb), used unchanged for pam except the
shuffle salt and examples. Original note: tiers by clip duration instead of show
(>= 2 s first, then 1-2 s, then < 1 s), and the plan carries per-id durations for duration-aware request grouping.

  python3 plan_gemini.py --pool .../remote-pam-asr-rss-v1/input.jsonl --work .../remote-pam-gemini-rss-v1 \
      --exclude .../antigravity-gemini-mac-pending-v1/chika_manifests/ilo.jsonl --exclude .../ilo_queue.jsonl ...

Drops rows whose id, audio_sha256 or recording already appears in any --exclude manifest (Antigravity's queue and
outputs, published configs). Order: deterministic hash shuffle inside priority tiers, so partial progress is a
uniform sample of each tier and every request mixes recordings. Chunks of --chunk ids.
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
            d = float(r['duration'])
            tier = 0 if d >= 2 else 1 if d >= 1 else 2
            rows.append((tier, hashlib.sha256(('pam-gemini-v1' + r['id']).encode()).hexdigest(), r['id'], d, r['source_id']))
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
        'tier_rule': '0: duration >= 2 s, 1: 1-2 s, 2: < 1 s',
        'chunks': chunks,
        'durations': {r[2]: r[3] for r in rows},
    }
    plan_path.write_text(json.dumps(plan))
    print(json.dumps({k: v for k, v in plan.items() if k not in ('chunks', 'durations')}, indent=1), len(chunks), 'chunks')


if __name__ == '__main__':
    main()
