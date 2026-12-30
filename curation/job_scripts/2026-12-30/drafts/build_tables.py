"""Build the sapinsapin/chika-drafts tables: one Parquet file per language, one row per clip and transcriber version.

Read-only on the outputs folder. Uses the same sources and the same counting rule as transcribed_ledger.py, plus older
runs the ledger does not read (ledger_source=false) and any `native-<lang>-<name>/results*.jsonl` made with
curation.transcribe_batch. Prints counts only, never text. Needs pyarrow; about 3 minutes for all six languages.

  python curation/job_scripts/2026-12-30/drafts/build_tables.py --outputs OUTPUTS --out WORK/hf --languages pam,ceb

The tables hold transcripts of rights-unknown audio: never commit them, never publish them.
--pause-log FILE waits while a task in that shared log has a timed run that it has not reported as ended.
"""
import argparse, glob, hashlib, json, os, re, sys, time
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '2026-12-06', 'coord'))
from transcribed_ledger import rows, whisper_engine  # same reader and engine names as the ledger

DRAFT = pa.schema([
    ('clip_id', pa.string()), ('audio_sha256', pa.string()), ('language', pa.string()), ('source_id', pa.string()),
    ('recording_id', pa.string()), ('start', pa.float64()), ('end', pa.float64()), ('duration', pa.float64()),
    ('transcriber', pa.string()), ('model', pa.string()), ('model_revision', pa.string()), ('prompt_version', pa.string()), ('runs', pa.list_(pa.string())),
    ('transcript', pa.string()), ('translation_en', pa.string()),
    ('lid_primary', pa.string()), ('lid_languages', pa.list_(pa.string())), ('lid_matches_expected', pa.bool_()),
    ('lid_confidence', pa.string()), ('lid_audio_type', pa.string()),
    ('decode_loop', pa.bool_()), ('counts_as_draft', pa.bool_()), ('ledger_source', pa.bool_()),
    ('review_status', pa.string()), ('split', pa.string()),
    ('rights_training', pa.string()), ('rights_commercial', pa.string()), ('rights_redistribution', pa.string()),
    ('source_url', pa.string()), ('created_at', pa.string())])
CLIP = pa.schema([
    ('clip_id', pa.string()), ('audio_sha256', pa.string()), ('language', pa.string()), ('source_id', pa.string()),
    ('recording_id', pa.string()), ('start', pa.float64()), ('end', pa.float64()), ('duration', pa.float64()),
    ('audio_bytes', pa.int64()), ('audio_path', pa.string()), ('pools', pa.list_(pa.string())),
    ('has_draft', pa.bool_()), ('attempted', pa.bool_()), ('in_local_publish_folder', pa.bool_())])


def timed_runs(lines):
    """The tasks whose own last line about a timed run, retest or check does not say it ended ('- HH:MM  TASK  timed run ...')."""
    running = set()
    for line in lines:
        m = re.match(r'- \S+\s+(\S+)\s+timed (?:run|retest|check)s?\b(\s+ended\b)?', line, re.I)
        if m:
            (running.discard if m[2] else running.add)(m[1])
    return running


def wait_quiet(log):
    """Wait while a timed run is on, according to the shared log. Without --pause-log it does not wait."""
    told = False
    while log:  # a wrong path stops the job
        with open(log, encoding='utf-8') as f:
            running = timed_runs(f)
        if not running:
            return
        if not told:
            print('waiting for a timed run of', ', '.join(sorted(running)), flush=True)
            told = True
        time.sleep(30)


def rel(p):
    p = p or ''
    return p.split('curation/outputs/', 1)[1] if 'curation/outputs/' in p else os.path.basename(p)


def meta(r):
    rt = r.get('rights') or {}
    return {'clip_id': r.get('id'), 'audio_sha256': r.get('audio_sha256'), 'source_id': r.get('source_id'),
            'recording_id': r.get('recording_id'), 'start': r.get('start'), 'end': r.get('end'),
            'duration': float(r.get('duration') or 0), 'rights_training': rt.get('training') or 'unknown',
            'rights_commercial': rt.get('commercial') or 'unknown',
            'rights_redistribution': rt.get('redistribution') or 'unknown',
            'source_url': (r.get('provenance') or {}).get('source_url')}


def lid_fields(l):
    l = l or {}
    return {'lid_primary': l.get('primary_language'), 'lid_languages': l.get('languages_spoken') or [],
            'lid_matches_expected': l.get('matches_expected'), 'lid_confidence': l.get('confidence'),
            'lid_audio_type': l.get('audio_type')}


def published(outputs, lang):
    out = set()
    for p in glob.glob(f'{outputs}/*-{lang}-*publish-v1/export/manifest.jsonl') + \
            glob.glob(f'{outputs}/remote-{lang}-asr-*/export/manifest.jsonl'):
        out.update(r.get('audio_sha256') for r in rows(p))
    return out


def build(a, lang):
    o, t0 = a.outputs, time.time()
    clips, by_id, table, stats = {}, {}, {}, Counter()
    for path in sorted(glob.glob(f'{o}/remote-{lang}-asr-*/input.jsonl')):
        wait_quiet(a.pause_log)
        pool = path.split('/')[-2]
        for r in rows(path):
            c = clips.get(r['id'])
            if c is None:
                c = clips[r['id']] = dict(meta(r), language=lang, audio_bytes=r.get('audio_bytes'),
                                          audio_path=rel(r.get('audio_path')), pools=[])
            elif c['audio_sha256'] != r['audio_sha256']:
                stats['clip_id_with_two_hashes'] += 1
            if pool not in c['pools']:
                c['pools'].append(pool)
            by_id[r['id']] = r['audio_sha256']

    def add(m, transcriber, model, revision, run, text, ledger, loop=False, translation=None, lid=None, created=None,
            prompt=None):
        text = (text or '').strip()
        key = (m['clip_id'], m['audio_sha256'], transcriber, model, revision, prompt, hashlib.sha256(text.encode()).digest(), loop)
        row = table.get(key)
        if row is None:
            row = table[key] = dict({k: m[k] for k in m if k not in ('audio_bytes', 'audio_path', 'pools')},
                                    language=lang, transcriber=transcriber, model=model, model_revision=revision, prompt_version=prompt,
                                    runs=[], transcript=text, translation_en=translation, decode_loop=loop,
                                    ledger_source=False, review_status='draft', split='unassigned', created_at=created,
                                    **lid_fields(lid))
        else:
            stats['same_row_in_two_files'] += 1
        if run not in row['runs']:
            row['runs'].append(run)
        row['ledger_source'] |= ledger
        row['counts_as_draft'] = bool(text) and not loop

    def add_asr(path, ledger):
        run = os.path.relpath(path, o).replace('/manifest.jsonl', '')
        run = re.sub(r'/chunks/chunk-[^/]*$', '', run)
        for r in rows(path):
            if not r.get('audio_sha256') or (r.get('asr_status') == 'pending' and not (r.get('sentence') or '').strip()):
                stats['pending_or_no_hash'] += 1
                continue
            for bad, ok in (('review_status', 'draft'), ('split', 'unassigned')):
                if r.get(bad) != ok:
                    stats[f'{bad}={r.get(bad)}'] += 1
            c = (r.get('provenance') or {}).get('asr_config') or {}
            add(meta(r), 'whisper', whisper_engine(r).split(':', 1)[1].split('@')[0], str(c.get('revision') or ''), run,
                r.get('sentence'), ledger,
                bool(((r.get('provenance') or {}).get('asr_decode') or {}).get('repetition_unresolved')))

    led = sorted(set(glob.glob(f'{o}/remote-{lang}-asr-*/asr*/chunks/chunk-*.jsonl') +
                     glob.glob(f'{o}/remote-{lang}-asr-*-merge-v1/manifest.jsonl') +
                     glob.glob(f'{o}/remote-{lang}-asr-*/asr*/manifest.jsonl')))
    for i, p in enumerate(led):
        if i % 200 == 0 or p.endswith('manifest.jsonl'):
            wait_quiet(a.pause_log)
        add_asr(p, True)
    extra = [p for p in glob.glob(f'{o}/remote-{lang}-asr-*/manifest.jsonl') +
             glob.glob(f'{o}/remote-{lang}-asr-*/responses/manifest.jsonl') +
             glob.glob(f'{o}/remote-{lang}-asr-queue-*/*/manifest.jsonl') +
             glob.glob(f'{o}/remote-{lang}-asr-queue-*/*/responses/manifest.jsonl') if p not in set(led)]
    for p in sorted(set(extra)):
        wait_quiet(a.pause_log)
        add_asr(p, False)
    for p in sorted(glob.glob(f'{o}/antigravity-gemini-mac-pending-v1/chika_manifests/{lang}.jsonl')):
        for r in rows(p):
            if r.get('audio_sha256'):
                tr = r.get('translation') or {}
                add(meta(r), 'antigravity-native', (r.get('lid') or {}).get('model') or tr.get('model') or 'unknown', '',
                    'antigravity-gemini-mac-pending-v1/chika_manifests', r.get('sentence'), True, False,
                    tr.get('text'), r.get('lid'), (r.get('lid') or {}).get('created_at'))
    for p in sorted(glob.glob(f'{o}/remote-{lang}-gemini-*/mac/results/*.jsonl')):
        run = os.path.relpath(p, o).split('/')[0]
        for r in rows(p):
            c = clips.get(r.get('id'))
            if c is None:
                stats['gemini_row_not_in_a_pool'] += 1
                continue
            model = r.get('model_version') or r.get('model') or 'unknown'
            native = r.get('source') == 'antigravity-read-file' or model.startswith('antigravity')
            add(c, 'antigravity-native' if native else 'gemini-api', model, '', run, r.get('hypothesis'), True, False,
                r.get('translation_en'), r.get('lid'), r.get('created_at'), r.get('prompt_version'))

    for p in sorted(glob.glob(f'{o}/native-{lang}-*/results*.jsonl')):  # curation.transcribe_batch; not in the ledger yet
        for r in rows(p):
            c = clips.get(r.get('id'))
            if c is None or c['audio_sha256'] != r.get('audio_sha256'):
                stats['native_row_not_in_a_pool'] += 1
                continue
            add(c, r.get('source') or 'native', r.get('model_version') or 'unknown', '', os.path.relpath(p, o).split('/')[0],
                r.get('hypothesis'), False, False, r.get('translation_en'), r.get('lid'), r.get('created_at'))

    # the 250-clip comparison set of November: Gemini's versions, found by clip id; the clips have drafts already
    gold = {'bik': 'bcl'}.get(lang, lang)
    refs = {r['id']: r for r in rows(f'{o}/gold-chika-v1/{gold}/refs.jsonl')} if os.path.isfile(f'{o}/gold-chika-v1/{gold}/refs.jsonl') else {}
    keys = list(meta({}))
    known = {r['clip_id']: {k: r[k] for k in keys} for r in table.values()} if refs else {}
    for p in sorted(glob.glob(f'{o}/gold-chika-v1/gemini/*/{gold}.jsonl')):
        for r in rows(p):
            ref = refs.get(r['id']) or {}
            c = known.get(ref.get('chika_id'))
            if c is None or c['audio_sha256'] != ref['audio_sha256']:
                stats['comparison_row_not_matched'] += 1
                continue
            add(c, 'antigravity-native' if 'antigravity' in p else 'gemini-api', r.get('model_version') or 'unknown', '',
                'gold-chika-v1', r.get('hypothesis'), False, False, r.get('translation_en'), r.get('lid'))

    good = {r['audio_sha256'] for r in table.values() if r['counts_as_draft']}
    tried = {r['audio_sha256'] for r in table.values()}
    pub = published(o, lang)
    for c in clips.values():
        c['has_draft'] = c['audio_sha256'] in good
        c['attempted'] = c['audio_sha256'] in tried
        c['in_local_publish_folder'] = c['audio_sha256'] in pub
    hours = {}
    for c in clips.values():
        hours.setdefault(c['audio_sha256'], c['duration'] / 3600)
    led_h, all_h, per = set(), set(), defaultdict(set)
    for r in table.values():
        hours.setdefault(r['audio_sha256'], r['duration'] / 3600)
        if r['counts_as_draft']:
            all_h.add(r['audio_sha256'])
            per[f"{r['transcriber']}:{r['model']}"].add(r['audio_sha256'])
            if r['ledger_source']:
                led_h.add(r['audio_sha256'])
    H = lambda s: round(sum(hours[x] for x in s), 3)
    wait_quiet(a.pause_log)
    os.makedirs(f'{a.out}/drafts/{lang}', exist_ok=True)
    os.makedirs(f'{a.out}/clips/{lang}', exist_ok=True)
    srt = sorted(table.values(), key=lambda r: (r['source_id'] or '', r['recording_id'] or '', r['start'] or 0, r['transcriber'], r['model']))
    f1, f2 = f'{a.out}/drafts/{lang}/train.parquet', f'{a.out}/clips/{lang}/train.parquet'
    pq.write_table(pa.Table.from_pylist(srt, DRAFT), f1, compression='zstd', row_group_size=20000)
    pq.write_table(pa.Table.from_pylist(list(clips.values()), CLIP), f2, compression='zstd', row_group_size=20000)
    seen, uniq_b, unpub_b, unpub_h = set(), 0, 0, 0.0
    for c in clips.values():
        if c['audio_sha256'] not in seen:
            seen.add(c['audio_sha256']); b = c['audio_bytes'] or 0; uniq_b += b
            if not c['in_local_publish_folder']:
                unpub_b += b; unpub_h += c['duration'] / 3600
    return {'language': lang, 'built_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'draft_rows': len(table),
            'clips_in_pools': len(clips), 'unique_audio_in_pools': len(seen), 'pool_hours': H(seen),
            'clips_with_a_draft_ledger_rule': len(led_h), 'hours_ledger_rule': H(led_h),
            'clips_with_a_draft_all_sources': len(all_h), 'hours_all_sources': H(all_h),
            'hours_per_transcriber': {k: H(v) for k, v in sorted(per.items())},
            'clips_per_transcriber': {k: len(v) for k, v in sorted(per.items())},
            'rows_empty': sum(not r['transcript'] for r in table.values()),
            'rows_decode_loop': sum(r['decode_loop'] for r in table.values()),
            'rows_with_translation': sum(bool(r['translation_en']) for r in table.values()),
            'rows_with_language_check': sum(bool(r['lid_primary']) for r in table.values()),
            'rights': dict(Counter('/'.join((r['rights_training'], r['rights_commercial'], r['rights_redistribution'])) for r in table.values())),
            'audio_gib_in_pools': round(uniq_b / 2**30, 2), 'audio_gib_not_in_publish_folders': round(unpub_b / 2**30, 2),
            'hours_not_in_publish_folders': round(unpub_h, 1), 'notes': dict(stats),
            'files': {os.path.relpath(f, a.out): {'bytes': os.path.getsize(f), 'sha256': hashlib.sha256(open(f, 'rb').read()).hexdigest()} for f in (f1, f2)},
            'seconds': round(time.time() - t0)}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--outputs', required=True); p.add_argument('--out', required=True)
    p.add_argument('--languages', default='pam'); p.add_argument('--pause-log')
    a = p.parse_args()
    for lang in a.languages.split(','):
        s = build(a, lang)
        with open(f'{a.out}/stats-{lang}.json', 'w') as f:
            json.dump(s, f, indent=2)
        print(json.dumps(s, indent=1), flush=True)
