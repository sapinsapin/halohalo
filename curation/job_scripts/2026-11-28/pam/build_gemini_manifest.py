"""Build sapinsapin.speech.v1 manifests from Gemini worker results (run on dwnd from the repo checkout).

Copy of job_scripts/2026-11-28/ilo/build_gemini_manifest.py adapted for Kapampangan (expected language pam).

  cd ~/chika-curation/repo && python3 curation/job_scripts/2026-11-28/pam/build_gemini_manifest.py \
      --work ~/chika-curation/curation/outputs/remote-pam-gemini-rss-v1

Reads <work>/plan.json, the pool it names, and <work>/mac/results/*.jsonl (synced from the Mac worker). Writes a new
snapshot <work>/manifests/<rows>-<sha12>/{manifest.jsonl,summary.json}; earlier snapshots are never rewritten.
Rows keep the pool row (audio, offsets, provenance) and gain sentence, lid and translation, all machine drafts:
review_status draft, split unassigned, rights unknown. Each row is checked with curation.schema.validate plus the
LID record rules (copied from the uncommitted curation/schema.validate_lid_record).
"""
import argparse
import collections
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from curation.schema import validate  # noqa: E402

LID_LANG = {'fil', 'hil', 'ceb', 'bcl', 'bik', 'ilo', 'eng', 'war', 'pag', 'pam', 'tsg', 'other', 'none'}


def check_lid(row):
    lid = row['lid']
    if lid['primary_language'] not in LID_LANG or any(c not in LID_LANG - {'none'} for c in lid['languages_spoken']):
        raise ValueError('bad lid language')
    if (lid['primary_language'] == 'none') != (not lid['languages_spoken']):
        raise ValueError('lid none/spoken mismatch')
    if lid['primary_language'] != 'none' and lid['primary_language'] not in lid['languages_spoken']:
        raise ValueError('primary not in spoken')
    if lid['status'] != 'machine_draft' or not lid.get('model') or lid['audio_sha256'] != row['audio_sha256']:
        raise ValueError('lid status/model/audio binding')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads((a.work / 'plan.json').read_text())
    results = {}
    for f in sorted((a.work / 'mac' / 'results').glob('*.jsonl')):
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue  # torn final line of a killed worker
            results.setdefault(r['id'], r)  # first answer wins; later duplicates are ignored
    pool = {}
    with open(plan['pool']) as f:
        for line in f:
            r = json.loads(line)
            if r['id'] in results:
                pool[r['id']] = r
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    out, stats = [], collections.Counter()
    per_source = collections.defaultdict(lambda: collections.Counter())
    hours = collections.Counter()
    for rid in sorted(results):
        rec, base = results[rid], pool.get(rid)
        if base is None:
            stats['unknown_id'] += 1
            continue
        row = copy.deepcopy(base)
        hyp = ' '.join(rec['hypothesis'].split())
        if hashlib.sha256(hyp.encode()).hexdigest() != rec['source_sentence_sha256']:
            raise ValueError(f'{rid}: hypothesis hash mismatch')
        model = rec['model_version']
        row.update(sentence=hyp, num_words=len(hyp.split()), asr_status='complete' if hyp else 'empty',
                   review_status='draft', split='unassigned')
        lid = dict(rec['lid'], model=model, audio_sha256=row['audio_sha256'], created_at=rec.get('created_at', now))
        row['lid'] = lid
        if hyp:
            spoken = list(lid['languages_spoken'])
            row['languages'] = spoken if 'pam' in spoken else ['pam'] + spoken
            row['translation'] = {'language': 'en', 'text': rec['translation_en'], 'status': 'machine_draft', 'model': model,
                                  'source_sentence_sha256': rec['source_sentence_sha256'], 'created_at': rec.get('created_at', now)}
        row['flags'] = sorted(set(row.get('flags', [])) | {'machine_transcript_unverified'})
        row.setdefault('provenance', {})['transcription'] = {
            'engine': 'gemini-api', 'model': model, 'prompt_version': rec.get('prompt_version'), 'batch_size': rec.get('batch_size'),
            'request': rec.get('request'), 'request_encoding': rec.get('request_encoding'), 'single_pass_lid_translation': True,
            'worker': 'curation/job_scripts/2026-11-28/pam/gemini_pam.py', 'agent': 'claude-pam'}
        validate(row)
        check_lid(row)
        out.append(row)
        d = row['duration'] / 3600
        stats['rows'] += 1
        hours['all'] += d
        if hyp:
            stats['nonempty'] += 1
            hours['nonempty'] += d
        if lid['matches_expected']:
            stats['lid_pam'] += 1
            hours['lid_pam'] += d
        per_source[row['source_id']]['rows'] += 1
        per_source[row['source_id']]['lid_pam'] += int(lid['matches_expected'])
        per_source[row['source_id']]['primary_' + lid['primary_language']] += 1
    body = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
    digest = hashlib.sha256(body.encode()).hexdigest()
    snap = a.work / 'manifests' / f'{len(out):06d}-{digest[:12]}'
    if snap.exists():
        print(f'{snap} exists (no new results)')
        return
    snap.mkdir(parents=True)
    (snap / 'manifest.jsonl').write_text(body)
    summary = {'built_at': now, 'manifest_sha256': digest, 'plan_rows': plan['rows'], 'plan_hours': plan['hours'],
               **stats, 'hours': {k: round(v, 3) for k, v in hours.items()},
               'lid_pam_pct_rows': round(100 * stats['lid_pam'] / max(1, stats['rows']), 1),
               'per_source': {k: dict(v) for k, v in sorted(per_source.items())},
               'status': 'machine drafts; review_status draft; rights unknown; not audio verified; do not publish without '
                         'the usual hash checks against published pam configs'}
    (snap / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
