"""Transcribed-hours ledger per language, across every transcriber. Read-only, standard library, aggregates only.

The 500 h goal is "hours of clips that carry a nonempty machine draft". This script is the check for it: it reads the
frozen ASR pools and every transcript source on this host, joins them by clip audio SHA-256 (so a clip transcribed by
two engines counts once) and prints hours per language, per pool and per engine.

Transcript sources read for language L, all under OUTPUTS:
  whisper   remote-L-asr-*/asr*/chunks/chunk-*.jsonl      (curation.asr_batch output, finished or still running)
            remote-L-asr-*-merge-v1/manifest.jsonl         (earlier merged batch runs)
  gemini    remote-L-gemini-*/mac/results/*.jsonl          (Mac API workers and Antigravity, joined to the pool by id)
            antigravity-gemini-mac-pending-v1/chika_manifests/L.jsonl
Engines are reported as whisper:<model tail>@<revision 8>, gemini-api and antigravity-native.
A Whisper row flagged ``asr_decode.repetition_unresolved`` (the decoder got stuck repeating) is not a transcript: it
is reported as ``whisper_flagged_loop_hours`` and counts only if another engine drafted the clip.

Usage (dwnd):  python3 transcribed_ledger.py --languages ceb,ilo,pam [--json OUT.json] [--target 500]
"""
import argparse
import glob
import json
import os
from collections import defaultdict


def rows(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    pass  # a torn last line of a file still being written


def whisper_engine(row):
    c = (row.get('provenance') or {}).get('asr_config') or {}
    if not c:
        return 'whisper:unknown'
    model = str(c.get('model', '?')).rstrip('/').split('/')[-1]
    if model == 'best':  # local checkpoint .../runs/<round>/sweep/<id>/best
        parts = str(c.get('model')).rstrip('/').split('/')
        model = next((p for p in parts if p.startswith('r') and '-' in p and p[1:2].isdigit()), 'local') + '-best'
    return f"whisper:{model}@{str(c.get('revision') or '').split(':')[-1][:8]}"


def ledger(outputs, lang):
    clips = {}      # audio_sha256 -> {'h': hours, 'pools': set, 'engines': set}
    by_id = {}      # pool row id -> audio_sha256
    pools = {}
    for path in sorted(glob.glob(f'{outputs}/remote-{lang}-asr-*/input.jsonl')):
        name = path.split('/')[-2]
        n = over = 0
        hours = 0.0
        for r in rows(path):
            d = float(r['duration'])
            n += 1
            hours += d / 3600
            over += d > 30
            c = clips.setdefault(r['audio_sha256'], {'h': d / 3600, 'pools': set(), 'engines': set()})
            c['pools'].add(name)
            by_id[r['id']] = r['audio_sha256']
        pools[name] = {'rows': n, 'hours': round(hours, 3), 'rows_over_30s': over}

    def mark(sha, engine, duration=None):
        c = clips.get(sha)
        if c is None:  # transcribed clip that is in no frozen pool on this host (older runs)
            c = clips[sha] = {'h': (duration or 0.0) / 3600, 'pools': {'(no pool)'}, 'engines': set()}
        c['engines'].add(engine)

    files = sorted(set(glob.glob(f'{outputs}/remote-{lang}-asr-*/asr*/chunks/chunk-*.jsonl') +
                       glob.glob(f'{outputs}/remote-{lang}-asr-*-merge-v1/manifest.jsonl') +
                       glob.glob(f'{outputs}/remote-{lang}-asr-*/asr*/manifest.jsonl')))
    flagged = {}
    for path in files:
        for r in rows(path):
            if not (r.get('sentence') or '').strip():
                continue
            if ((r.get('provenance') or {}).get('asr_decode') or {}).get('repetition_unresolved'):
                flagged[r['audio_sha256']] = float(r['duration']) / 3600
            else:
                mark(r['audio_sha256'], whisper_engine(r), float(r['duration']))
    for path in sorted(glob.glob(f'{outputs}/antigravity-gemini-mac-pending-v1/chika_manifests/{lang}.jsonl')):
        for r in rows(path):
            if (r.get('sentence') or '').strip() and r.get('audio_sha256'):
                mark(r['audio_sha256'], 'antigravity-native', float(r.get('duration') or 0))
    for path in sorted(glob.glob(f'{outputs}/remote-{lang}-gemini-*/mac/results/*.jsonl')):
        for r in rows(path):
            sha = by_id.get(r.get('id'))
            if sha and (r.get('hypothesis') or '').strip():
                mark(sha, 'antigravity-native' if r.get('source') == 'antigravity-read-file' else 'gemini-api')

    per_engine, per_pool = defaultdict(float), defaultdict(lambda: [0.0, 0.0])
    total = done = both = 0.0
    for c in clips.values():
        total += c['h']
        kinds = {e.split(':')[0].split('-')[0] for e in c['engines']}  # whisper / gemini / antigravity
        if c['engines']:
            done += c['h']
            both += c['h'] if 'whisper' in kinds and kinds - {'whisper'} else 0.0
        for e in c['engines']:
            per_engine[e] += c['h']
        for p in c['pools']:
            per_pool[p][0] += c['h']
            per_pool[p][1] += c['h'] if c['engines'] else 0.0
    for name, (h, t) in per_pool.items():
        pools.setdefault(name, {})
        pools[name].update(unique_hours=round(h, 3), transcribed_hours=round(t, 3), open_hours=round(h - t, 3))
    stuck = sum(h for sha, h in flagged.items() if not clips.get(sha, {}).get('engines'))
    return {'language': lang, 'clip_hours_in_pools_or_transcribed': round(total, 3), 'transcribed_hours': round(done, 3),
            'open_hours': round(total - done, 3), 'whisper_and_gemini_hours': round(both, 3),
            'whisper_flagged_loop_hours': round(stuck, 3),
            'per_engine_hours': {k: round(v, 3) for k, v in sorted(per_engine.items())}, 'pools': pools,
            'definition': 'clip hours with a nonempty machine draft, one count per clip audio SHA-256; drafts, not verified'}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--outputs', default=os.path.expanduser('~/chika-curation/curation/outputs'))
    p.add_argument('--languages', default='ceb,ilo,pam')
    p.add_argument('--target', type=float, default=500.0)
    p.add_argument('--json')
    a = p.parse_args()
    out = []
    for lang in a.languages.split(','):
        r = ledger(a.outputs, lang)
        r['target_hours'] = a.target
        r['gap_to_target'] = round(max(0.0, a.target - r['transcribed_hours']), 3)
        r['reachable_from_frozen_pools'] = r['clip_hours_in_pools_or_transcribed'] >= a.target
        out.append(r)
        print(f"{lang}: transcribed {r['transcribed_hours']:.1f} h of {r['clip_hours_in_pools_or_transcribed']:.1f} h in pools; "
              f"gap to {a.target:.0f} h = {r['gap_to_target']:.1f}; open {r['open_hours']:.1f} h; "
              f"two-engine overlap {r['whisper_and_gemini_hours']:.1f} h; Whisper loops not counted "
              f"{r['whisper_flagged_loop_hours']:.1f} h")
        for e, h in r['per_engine_hours'].items():
            print(f'    {e:58s} {h:9.2f} h')
        for name, v in sorted(r['pools'].items()):
            print(f"    pool {name:34s} rows {v.get('rows', 0):7d}  {v.get('unique_hours', 0):8.2f} h  "
                  f"done {v.get('transcribed_hours', 0):8.2f}  open {v.get('open_hours', 0):8.2f}")
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(out, f, indent=2)
            f.write('\n')


if __name__ == '__main__':
    main()
