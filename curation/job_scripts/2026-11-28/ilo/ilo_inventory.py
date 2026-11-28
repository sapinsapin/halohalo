"""Ilocano hours inventory on dwnd (read-only): raw acquired, VAD-retained (padded) and transcribed hours.

python3 ilo_inventory.py --output inventory.json [--extra mac_raw.json]

Raw hours: one count per original recording. Recordings are merged when they share an original-audio SHA256 or an
episode key (RSS item id = sha256(source_id + guid), YouTube video id, radio station+start stamp), so the Mac ledger,
its Hub-restored copy and re-imported canonical snapshots count once. VAD-retained and transcribed hours are unions
of [start, end) source intervals per original recording, so overlapping windows and re-selected clips count once.
VAD hours are padded candidate hours. Transcribed = nonempty sentence; engine split whisper vs gemini.
--extra: JSON list of {sha256, duration, source_id, key, root} for Mac-only raw files.
"""
import argparse, glob, json, os, sqlite3, sys
from collections import defaultdict
from pathlib import Path

OUT = Path.home() / 'chika-curation/curation/outputs'


class Union:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def join(self, a, b): self.p[self.find(a)] = self.find(b)


raw = {}            # node -> {duration, source_id, kind, roots}
uf = Union()


def add_raw(sha, key, duration, source_id, kind, root):
    nodes = [n for n in (('sha:' + sha) if sha else None, key) if n]
    if not nodes or not duration:
        return
    for n in nodes[1:]:
        uf.join(nodes[0], n)
    rec = raw.setdefault(nodes[0], dict(duration=0.0, source_id=source_id, kind=kind, roots=set()))
    rec['duration'] = max(rec['duration'], float(duration)); rec['roots'].add(root)


def ledger(path, root):
    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    for sid, iid, sha, dur in db.execute("SELECT source_id,id,sha256,duration FROM items WHERE status IN ('downloaded','remote','previously_prepared')"):
        add_raw(sha, 'rss:' + iid, dur, sid, 'rss', root)
    db.close()


def jsonl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def episode_key(r):
    prov = r.get('provenance') or {}
    if r.get('source_id', '').startswith(('abscbn', 'gma', 'youtube')) or 'youtube.com' in str(prov.get('source_url', '')):
        return 'yt:' + r['recording_id']
    return 'rec:' + r['source_id'] + ':' + r['recording_id']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--extra', type=Path)
    p.add_argument('--gemini-manifests', nargs='*', default=[])
    a = p.parse_args()
    # ---- raw recordings
    for d in sorted(OUT.glob('*')):
        if (d / 'state.sqlite').exists() and ('ilo' in d.name or 'ilocano' in d.name):
            ledger(d / 'state.sqlite', d.name)
    for m in glob.glob(str(OUT / 'canonical-ilo-*/snapshots/*/manifest.jsonl')):
        for r in jsonl(m):
            add_raw(r['audio_sha256'], episode_key(r), r['duration'], r['source_id'], 'canonical', m.split('/')[-4])
    for side in glob.glob(str(OUT / 'ilocano-next*/*.json')):
        try:
            r = json.loads(Path(side).read_text())
        except ValueError:
            continue
        if r.get('status') == 'downloaded' and r.get('duration'):
            add_raw(r.get('audio_sha256'), 'yt:' + r['id'], r['duration'], r.get('source_id'), 'archive', side.split('/')[-2])
    for st in glob.glob(str(OUT / 'radio-test-2026-11-28/ilo/*/*/status.json')) + \
              glob.glob(str(OUT / 'radio-ilo-*/*/*/status.json')):
        s = json.loads(Path(st).read_text())
        if s.get('state') in ('acquired', 'partial') and s.get('duration'):
            add_raw(s.get('audio_sha256'), 'radio:' + s['id'], s['duration'], s['station'], 'radio', st.split('/')[-4])
    if a.extra:
        for r in json.loads(a.extra.read_text()):
            add_raw(r['sha256'], r.get('key'), r['duration'], r['source_id'], 'mac', r['root'])
    groups = defaultdict(list)
    for node, rec in raw.items():
        groups[uf.find(node)].append(rec)
    rec_of = {n: uf.find(n) for n in raw}
    by_source = defaultdict(lambda: dict(recordings=0, raw_hours=0.0, roots=set()))
    for g, recs in groups.items():
        src = recs[0]['source_id']; s = by_source[src]
        s['recordings'] += 1; s['raw_hours'] += max(r['duration'] for r in recs) / 3600
        for r in recs: s['roots'] |= r['roots']
    # ---- VAD-retained and transcribed intervals per original recording
    vad = defaultdict(list); trans = {'whisper': defaultdict(list), 'gemini': defaultdict(list)}
    vad_files = sorted(set(glob.glob(str(OUT / 'remote-ilo-processing-*/vad/manifest.jsonl')) +
                           glob.glob(str(OUT / 'remote-ilo-vad-full-v1/vad/manifest.jsonl')) +
                           glob.glob(str(OUT / 'mac-pending-2026-11-19/podcasts/ilo/vad/manifest.dwnd.jsonl')) +
                           glob.glob(str(OUT / 'mac-pending-2026-11-19/archive/ilo/vad/manifest.dwnd.jsonl'))))
    def node_for(r):
        sha = (r.get('provenance') or {}).get('original_audio_sha256')
        n = 'sha:' + sha if sha else None
        return rec_of.get(n) or (uf.find(n) if n else None)
    unmatched = defaultdict(float)
    for f in vad_files:
        for r in jsonl(f):
            n = node_for(r)
            if n is None or n not in groups:
                unmatched[f] += r['duration'] / 3600; continue
            vad[n].append((float(r['start']), float(r['end'])))
    whisper = [str(OUT / 'remote-ilo-asr-local-v1-merge-v1/manifest.jsonl')]
    gemini = [str(OUT / 'antigravity-gemini-mac-pending-v1/chika_manifests/ilo.jsonl')] + a.gemini_manifests
    for kind, files in (('whisper', whisper), ('gemini', gemini)):
        for f in files:
            if not os.path.exists(f):
                continue
            for r in jsonl(f):
                if not (r.get('sentence') or '').strip():
                    continue
                n = node_for(r)
                if n is None or n not in groups:
                    unmatched[f] += r['duration'] / 3600; continue
                trans[kind][n].append((float(r['start']), float(r['end'])))
    def union_h(iv):
        tot = 0.0
        for lst in iv.values():
            lst.sort(); cs, ce = None, None
            for s, e in lst:
                if cs is None or s > ce:
                    if cs is not None: tot += ce - cs
                    cs, ce = s, e
                else:
                    ce = max(ce, e)
            if cs is not None: tot += ce - cs
        return tot / 3600
    allt = defaultdict(list)
    for kind in trans:
        for n, lst in trans[kind].items(): allt[n] += lst
    src_of = {g: recs[0]['source_id'] for g, recs in groups.items()}
    for name, iv in (('vad_hours', vad), ('transcribed_hours', allt)):
        per = defaultdict(lambda: defaultdict(list))
        for n, lst in iv.items(): per[src_of[n]][n] = lst
        for src, d in per.items(): by_source[src][name] = round(union_h(d), 3)
    total_raw = sum(max(r['duration'] for r in recs) for recs in groups.values()) / 3600
    result = dict(
        language='ilo', host='dwnd-01',
        raw_acquired_hours=round(total_raw, 3), recordings=len(groups),
        vad_retained_padded_hours=round(union_h(vad), 3),
        transcribed_hours=round(union_h(allt), 3),
        transcribed_by_engine={k: round(union_h(v), 3) for k, v in trans.items()},
        by_source=sorted(([{'source_id': k, 'recordings': v['recordings'], 'raw_hours': round(v['raw_hours'], 3),
                            'vad_hours': v.get('vad_hours', 0.0), 'transcribed_hours': v.get('transcribed_hours', 0.0),
                            'roots': sorted(v['roots'])} for k, v in by_source.items()]), key=lambda x: -x['raw_hours']),
        vad_manifests=vad_files, unmatched_hours={k: round(v, 3) for k, v in unmatched.items()},
        notes='Raw = file runtime incl. music/ads/silence, deduped by original sha256 and episode key. VAD = padded '
              'candidate hours (union of intervals). Transcribed = nonempty draft sentence (union of intervals); '
              'machine drafts, not verified.')
    a.output.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('by_source', 'vad_manifests')}, indent=1))
    for s in result['by_source']:
        print(s['source_id'], s['recordings'], s['raw_hours'], s['vad_hours'], s['transcribed_hours'], s['roots'])


if __name__ == '__main__':
    main()
