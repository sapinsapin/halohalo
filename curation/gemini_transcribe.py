"""Single-pass Gemini audio transcription, audio-native LID, and English translation for Chika clips.

Produces one structured JSON record per audio clip containing:
  - `hypothesis`: verbatim transcript in the language(s) actually spoken (never translated)
  - `lid`: audio-grounded language identification (`primary_language`, `languages_spoken`,
    `code_switched`, `matches_expected`, `confidence`, `audio_type`)
  - `translation_en` + `source_sentence_sha256`: faithful English translation bound to `hypothesis`
    following `curation.translations.RULES`

Standard library only. The caller passes the API key; this module does not read it from a file and never prints it.
"""
import argparse
import base64
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

from .cli import write_jsonl
from .schema import load_manifest, validate
from .translations import RULES as TRANSLATION_RULES, sentence_sha

LANG_CODES = ('fil', 'hil', 'ceb', 'bcl', 'ilo', 'eng', 'war', 'pag', 'pam', 'tsg', 'other', 'none')
SPOKEN_CODES = tuple(c for c in LANG_CODES if c != 'none')
CONFIDENCE_LEVELS = ('high', 'medium', 'low')
AUDIO_TYPES = ('speech', 'music_or_singing', 'noisy_or_overlap', 'no_speech')

EXPECTED_NAMES = {
    'fil': 'Filipino/Tagalog (often mixed with English)',
    'hil': 'Hiligaynon (Ilonggo)',
    'ceb': 'Cebuano (Bisaya)',
    'bcl': 'Bikol',
    'bik': 'Bikol',
    'ilo': 'Ilocano',
    'pam': 'Kapampangan',
    'eng': 'English',
}
MIME_TYPES = {'.flac': 'audio/flac', '.wav': 'audio/wav', '.mp3': 'audio/mp3', '.m4a': 'audio/mp4', '.ogg': 'audio/ogg'}

RESPONSE_SCHEMA = {
    'type': 'OBJECT',
    'properties': {
        'transcript': {'type': 'STRING'},
        'lid': {
            'type': 'OBJECT',
            'properties': {
                'primary_language': {'type': 'STRING', 'enum': list(LANG_CODES)},
                'languages_spoken': {'type': 'ARRAY', 'items': {'type': 'STRING', 'enum': list(SPOKEN_CODES)}},
                'code_switched': {'type': 'BOOLEAN'},
                'matches_expected': {'type': 'BOOLEAN'},
                'confidence': {'type': 'STRING', 'enum': list(CONFIDENCE_LEVELS)},
                'audio_type': {'type': 'STRING', 'enum': list(AUDIO_TYPES)},
            },
            'required': ['primary_language', 'languages_spoken', 'code_switched', 'matches_expected', 'confidence', 'audio_type'],
        },
        'translation_en': {'type': 'STRING'},
    },
    'required': ['transcript', 'lid', 'translation_en'],
}

PROMPT_TEMPLATE = (
    'Listen carefully to this Philippine broadcast or podcast audio clip (expected source language: {expected_name}, '
    'code `{expected_code}`). Return a single JSON object with:\n'
    '1. `transcript`: Verbatim transcript of the exact words spoken in the language(s) actually spoken, including '
    'English or Tagalog code-switching. Do NOT translate, summarize, explain, add speaker labels or timestamps. '
    'Output "" if there is no intelligible speech.\n'
    '2. `lid`: Audio-grounded language identification using codes `fil` (Filipino/Tagalog), `hil` (Hiligaynon), '
    '`ceb` (Cebuano), `bcl` (Bikol), `ilo` (Ilocano), `eng` (English), `war`, `pag`, `pam`, `tsg`, `other`, or '
    '`none` (if no intelligible speech):\n'
    '   - `primary_language`: dominant spoken language in the clip (`none` iff no speech)\n'
    '   - `languages_spoken`: ordered list of all languages actually spoken (empty iff no speech)\n'
    '   - `code_switched`: true if more than one language is spoken\n'
    '   - `matches_expected`: true if the expected language `{expected_code}` is primary or substantively spoken '
    '(false if the clip is English-only, another Philippine language only, or has no speech)\n'
    '   - `confidence`: `high`, `medium`, or `low`\n'
    '   - `audio_type`: `speech`, `music_or_singing`, `noisy_or_overlap`, or `no_speech`\n'
    '3. `translation_en`: Faithful English translation of `transcript`. '
    + TRANSLATION_RULES
)


def canonical_lang(code):
    return 'bcl' if code == 'bik' else code


def build_request_body(audio_path, expected_lang):
    path = Path(audio_path)
    mime = MIME_TYPES.get(path.suffix.lower())
    if not mime:
        raise ValueError(f'unsupported audio suffix: {path.suffix}')
    code = canonical_lang(expected_lang)
    prompt = PROMPT_TEMPLATE.format(expected_name=EXPECTED_NAMES.get(expected_lang, expected_lang), expected_code=code)
    return {
        'contents': [{
            'parts': [
                {'inline_data': {'mime_type': mime, 'data': base64.b64encode(path.read_bytes()).decode()}},
                {'text': prompt},
            ]
        }],
        'generationConfig': {
            'temperature': 0,
            'responseMimeType': 'application/json',
            'responseSchema': RESPONSE_SCHEMA,
        },
    }


def validate_lid(lid, expected_lang, has_speech):
    if not isinstance(lid, dict):
        raise ValueError('lid must be a dict')
    primary = lid.get('primary_language')
    spoken = lid.get('languages_spoken')
    confidence = lid.get('confidence')
    audio_type = lid.get('audio_type')
    if primary not in LANG_CODES:
        raise ValueError(f'invalid primary_language: {primary}')
    if not isinstance(spoken, list) or any(c not in SPOKEN_CODES for c in spoken):
        raise ValueError(f'invalid languages_spoken: {spoken}')
    if confidence not in CONFIDENCE_LEVELS:
        raise ValueError(f'invalid confidence: {confidence}')
    if audio_type not in AUDIO_TYPES:
        raise ValueError(f'invalid audio_type: {audio_type}')
    if not isinstance(lid.get('code_switched'), bool) or not isinstance(lid.get('matches_expected'), bool):
        raise ValueError('code_switched and matches_expected must be booleans')
    if has_speech:
        if primary == 'none' or not spoken:
            raise ValueError('speech clip must have primary_language != none and non-empty languages_spoken')
        if primary not in spoken:
            spoken = [primary] + [c for c in spoken if c != primary]
    else:
        if primary != 'none' or spoken:
            raise ValueError('empty transcript must have primary_language=none and languages_spoken=[]')
    exp = canonical_lang(expected_lang)
    return {
        'expected_language': exp,
        'primary_language': primary,
        'languages_spoken': list(dict.fromkeys(spoken)),
        'code_switched': len(set(spoken)) > 1 if has_speech else False,
        'matches_expected': bool(lid['matches_expected']) if has_speech else False,
        'confidence': confidence,
        'audio_type': audio_type,
        'status': 'machine_draft',
    }


def parse_response(resp, clip_id, expected_lang, model_fallback):
    cands = resp.get('candidates') or [{}]
    parts = (cands[0].get('content') or {}).get('parts') or []
    raw_text = ''.join(x.get('text', '') for x in parts if not x.get('thought')).strip()
    if not raw_text:
        raise ValueError(f'{clip_id}: empty Gemini response')
    payload = json.loads(raw_text)
    hyp = ' '.join((payload.get('transcript') or '').split())
    tr = ' '.join((payload.get('translation_en') or '').split())
    raw_lid = payload.get('lid')
    if not hyp:
        tr = ''
        if isinstance(raw_lid, dict):
            raw_lid = dict(raw_lid)
            raw_lid['primary_language'] = 'none'
            raw_lid['languages_spoken'] = []
            raw_lid['code_switched'] = False
            raw_lid['matches_expected'] = False
            if raw_lid.get('audio_type') == 'speech':
                raw_lid['audio_type'] = 'no_speech'
    elif not tr:
        raise ValueError(f'{clip_id}: translation_en emptiness must match transcript')
    lid = validate_lid(raw_lid, expected_lang, has_speech=bool(hyp))
    model_version = resp.get('modelVersion') or model_fallback
    sha = hashlib.sha256(hyp.encode()).hexdigest()
    return {
        'id': clip_id,
        'hypothesis': hyp,
        'source_sentence_sha256': sha,
        'translation_en': tr,
        'lid': lid,
        'model_version': model_version,
        'finish_reason': cands[0].get('finishReason'),
        'usage': resp.get('usageMetadata', {}),
    }


def transcribe_clip_api(audio_path, clip_id, expected_lang, model, api_key, *, min_interval=4.0, last_call=0.0):
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    body = build_request_body(audio_path, expected_lang)
    for attempt in range(4):
        time.sleep(max(0.0, min_interval - (time.monotonic() - last_call)))
        last_call = time.monotonic()
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(), method='POST',
            headers={'x-goog-api-key': api_key, 'content-type': 'application/json'},
        )
        try:
            resp = json.load(urllib.request.urlopen(req, timeout=180))
            return parse_response(resp, clip_id, expected_lang, model), last_call
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode(errors='replace')[:300]
            if exc.code in (429, 500, 503) and attempt < 3:
                time.sleep(30 * (attempt + 1))
                continue
            raise RuntimeError(f'{model} HTTP {exc.code} at {expected_lang}/{clip_id}: {msg}') from exc
    raise RuntimeError(f'{model} exhausted retries at {expected_lang}/{clip_id}')


def summarize_lid(records, expected_lang):
    exp = canonical_lang(expected_lang)
    total = len(records)
    prim = Counter(r['lid']['primary_language'] for r in records)
    atypes = Counter(r['lid']['audio_type'] for r in records)
    confs = Counter(r['lid']['confidence'] for r in records)
    matched = sum(1 for r in records if r['lid']['matches_expected'])
    code_switched = sum(1 for r in records if r['lid']['code_switched'])
    eng_only = sum(1 for r in records if r['lid']['languages_spoken'] == ['eng'])
    off_target_ids = [r['id'] for r in records if not r['lid']['matches_expected']]
    return {
        'expected_language': exp,
        'total': total,
        'matches_expected': matched,
        'matches_expected_pct': round(100 * matched / total, 1) if total else 0.0,
        'off_target': total - matched,
        'english_only': eng_only,
        'code_switched': code_switched,
        'primary_language_counts': dict(prim.most_common()),
        'audio_type_counts': dict(atypes.most_common()),
        'confidence_counts': dict(confs.most_common()),
        'off_target_ids': off_target_ids,
    }


def attach(rows, results, status='machine_draft', created_at=None):
    """Attach audio-bound LID (and optional sentence-bound translation) onto an existing manifest without editing `sentence`."""
    created_at = created_at or datetime.now(timezone.utc).isoformat()
    by_id = {}
    for rec in results:
        rid = rec['id']
        if rid in by_id:
            raise ValueError(f'duplicate result for {rid}')
        by_id[rid] = rec
    known = {r['id'] for r in rows}
    unknown = sorted(set(by_id) - known)
    if unknown:
        raise ValueError(f'results for unknown rows: {unknown[:3]}')
    out = []
    counts = {'lid_attached': 0, 'translation_attached': 0, 'skipped_existing': 0, 'missing': 0}
    for row in rows:
        new = copy.deepcopy(row)
        rec = by_id.get(row['id'])
        if rec is None:
            counts['missing'] += 1
            out.append(validate(new))
            continue
        model = rec.get('model') or rec.get('model_version')
        if not model:
            raise ValueError(f'{row["id"]}: model or model_version is required')
        if 'lid' in rec and 'lid' not in new:
            lid_in = rec['lid']
            if rec.get('audio_sha256') and rec['audio_sha256'] != row['audio_sha256']:
                raise ValueError(f'{row["id"]}: lid audio_sha256 mismatch')
            has_speech = lid_in.get('primary_language') != 'none'
            norm_lid = validate_lid(lid_in, row['language'], has_speech=has_speech)
            norm_lid.update(status=status, model=model, audio_sha256=row['audio_sha256'], created_at=created_at)
            new['lid'] = norm_lid
            counts['lid_attached'] += 1
        elif 'lid' in rec and 'lid' in new:
            counts['skipped_existing'] += 1
        if rec.get('translation_en') and 'translation' not in new and row['sentence'].strip():
            expected_sha = sentence_sha(row['sentence'])
            if rec.get('source_sentence_sha256') != expected_sha:
                raise ValueError(f'{row["id"]}: translation was made from a different sentence')
            text = ' '.join(rec['translation_en'].split())
            new['translation'] = {
                'language': 'en', 'text': text, 'status': status, 'model': model,
                'source_sentence_sha256': expected_sha, 'created_at': created_at,
            }
            counts['translation_attached'] += 1
        out.append(validate(new))
    return out, counts


def job(rows):
    """Rows missing an audio-native LID record (and/or translation)."""
    return [{
        'id': r['id'], 'language': r['language'], 'language_name': EXPECTED_NAMES.get(r['language'], r['language']),
        'audio_path': r['audio_path'], 'audio_sha256': r['audio_sha256'], 'duration': r['duration'],
        'sentence': r['sentence'], 'source_sentence_sha256': sentence_sha(r['sentence']),
    } for r in rows if 'lid' not in r]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('job')
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p = sub.add_parser('attach')
    p.add_argument('--manifest', required=True)
    p.add_argument('--results', required=True)
    p.add_argument('--output', required=True)
    args = parser.parse_args()
    rows = load_manifest(args.manifest)
    target = Path(args.output)
    if target.exists():
        raise SystemExit('output exists; outputs are immutable')
    if args.command == 'job':
        items = job(rows)
        write_jsonl(target, items)
        print(json.dumps({'rows': len(rows), 'to_process': len(items)}))
        return
    results = [json.loads(l) for l in Path(args.results).read_text().splitlines() if l.strip()]
    out, counts = attach(rows, results)
    write_jsonl(target, out)
    print(json.dumps(dict(rows=len(out), **counts, transcript_changes=0)))


if __name__ == '__main__':
    main()
