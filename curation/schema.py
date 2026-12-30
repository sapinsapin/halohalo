"""Versioned working manifest; export retains halohalo's speech core columns."""
import hashlib
import json

VERSION = 'sapinsapin.speech.v1'
REQUIRED = {'schema_version', 'id', 'source_id', 'recording_id', 'audio_path',
            'audio_sha256', 'sentence', 'prompt', 'text_is_prompt', 'language',
            'languages', 'speech_type', 'speaker_id', 'duration', 'num_words',
            'split', 'review_status', 'rights', 'provenance'}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def validate(row):
    missing = REQUIRED - row.keys()
    if missing:
        raise ValueError(f'missing fields: {sorted(missing)}')
    if row['schema_version'] != VERSION:
        raise ValueError('unsupported schema version')
    if row['text_is_prompt'] is not False:
        raise ValueError('sentence must never contain a source question')
    if not isinstance(row['sentence'], str) or row['num_words'] != len(row['sentence'].split()):
        raise ValueError('sentence/num_words mismatch')
    if not isinstance(row['duration'], (float, int)) or not 0 < row['duration'] < float('inf'):
        raise ValueError('invalid duration')
    if row['split'] not in {'unassigned', 'train', 'validation', 'test', 'reserved_test'}:
        raise ValueError('invalid split')
    if row['review_status'] not in {'draft', 'text_reviewed', 'audio_verified'}:
        raise ValueError('invalid review status')
    if row['review_status'] == 'audio_verified':
        decision = row.get('audio_review', {})
        if not all(decision.get(k) for k in ('reviewer', 'reviewed_at', 'audio_sha256', 'sentence_sha256')):
            raise ValueError('audio verification requires attributable, content-bound review')
        if decision['audio_sha256'] != row['audio_sha256'] or decision['sentence_sha256'] != hashlib.sha256(row['sentence'].encode()).hexdigest():
            raise ValueError('stale audio review')
    if 'translation' in row:
        validate_translation(row)
    if 'lid' in row:
        validate_lid_record(row)
    for key in ('training', 'commercial', 'redistribution'):
        if row['rights'].get(key) not in {'allowed', 'denied', 'unknown'}:
            raise ValueError(f'invalid rights.{key}')
    if row['rights']['training'] == 'allowed' and not row['rights'].get('evidence'):
        raise ValueError('training permission requires evidence')
    if len(row['audio_sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['audio_sha256']):
        raise ValueError('invalid audio hash')
    if not isinstance(row['languages'], list) or row['language'] not in row['languages']:
        raise ValueError('languages must include primary language')
    return row


TRANSLATION_STATUSES = {'machine_draft', 'human_reviewed'}


def validate_translation(row):
    """Optional English translation of `sentence`, bound to the exact sentence it translates (never the reverse)."""
    t = row['translation']
    if not isinstance(t, dict) or t.get('language') != 'en' or not isinstance(t.get('text'), str):
        raise ValueError('translation must be {language: en, text: str, ...}')
    if t.get('source_sentence_sha256') != hashlib.sha256(row['sentence'].encode()).hexdigest():
        raise ValueError('stale translation: sentence changed since it was translated')
    if bool(t['text'].strip()) != bool(row['sentence'].strip()):
        raise ValueError('translation must be empty exactly when the sentence is empty')
    if t.get('status') not in TRANSLATION_STATUSES or not t.get('model'):
        raise ValueError('translation needs a status and the producing model or translator')
    if t['status'] == 'human_reviewed' and not (t.get('reviewer') and t.get('reviewed_at')):
        raise ValueError('human-reviewed translation must be attributable')


def translation_en(row):
    """Flat export value: the English text, or None when absent."""
    t = row.get('translation')
    return t['text'] if t else None


LID_STATUSES = {'machine_draft', 'human_reviewed'}
LID_LANG_CODES = {'fil', 'hil', 'ceb', 'bcl', 'bik', 'ilo', 'eng', 'war', 'pag', 'pam', 'tsg', 'other', 'none'}
LID_SPOKEN_CODES = LID_LANG_CODES - {'none'}
LID_CONFIDENCES = {'high', 'medium', 'low'}
LID_AUDIO_TYPES = {'speech', 'music_or_singing', 'noisy_or_overlap', 'no_speech'}


def validate_lid_record(row):
    """Optional audio-grounded LID record bound to the exact audio bytes."""
    lid = row['lid']
    if not isinstance(lid, dict):
        raise ValueError('lid must be a dict')
    primary = lid.get('primary_language')
    spoken = lid.get('languages_spoken')
    if primary not in LID_LANG_CODES:
        raise ValueError(f'invalid lid.primary_language: {primary}')
    if not isinstance(spoken, list) or any(c not in LID_SPOKEN_CODES for c in spoken):
        raise ValueError(f'invalid lid.languages_spoken: {spoken}')
    if primary == 'none':
        if spoken:
            raise ValueError('lid.primary_language=none requires empty languages_spoken')
    else:
        if primary not in spoken:
            raise ValueError('lid.languages_spoken must include primary_language')
    if not isinstance(lid.get('code_switched'), bool) or not isinstance(lid.get('matches_expected'), bool):
        raise ValueError('lid.code_switched and lid.matches_expected must be booleans')
    if lid.get('confidence') not in LID_CONFIDENCES:
        raise ValueError(f'invalid lid.confidence: {lid.get("confidence")}')
    if lid.get('audio_type') not in LID_AUDIO_TYPES:
        raise ValueError(f'invalid lid.audio_type: {lid.get("audio_type")}')
    if lid.get('status') not in LID_STATUSES or not lid.get('model'):
        raise ValueError('lid needs a status and the producing model or reviewer')
    if lid['status'] == 'human_reviewed' and not (lid.get('reviewer') and lid.get('reviewed_at')):
        raise ValueError('human-reviewed lid must be attributable')
    if lid.get('audio_sha256') != row['audio_sha256']:
        raise ValueError('stale lid: audio_sha256 does not match row')


def lid_language(row):
    """Flat export value: primary audio-native LID language, or None when absent."""
    lid = row.get('lid')
    return lid['primary_language'] if lid else None


def lid_matches_expected(row):
    """Flat export value: whether audio-native LID matches expected language, or None when absent."""
    lid = row.get('lid')
    return lid['matches_expected'] if lid else None


PSEUDO_SPLITS = {'train', 'validation'}


def validate_pseudo_row(row):
    """Row rules for the private asr_pseudo profile: machine labels, never test, never denied.

    Review status is kept as recorded; a pseudo-label is never treated as verified.
    """
    if not row['sentence'].strip():
        raise ValueError(f'{row["id"]}: asr_pseudo needs a nonempty transcript')
    if row['split'] not in PSEUDO_SPLITS:
        raise ValueError(f'{row["id"]}: asr_pseudo rows must be train or validation; '
                         'test sets must be human-verified and exported separately')
    if row['rights']['training'] == 'denied':
        raise ValueError(f'{row["id"]}: training is denied for this row')
    return row


def recording_keys(row):
    """Keys that identify a row's parent recording, so held-out recordings exclude every clip cut from them."""
    keys = {('recording', row['source_id'], row['recording_id']), ('audio', row['audio_sha256'])}
    prov = row.get('provenance') or {}
    for field in ('original_audio_sha256', 'recording_pcm_sha256'):
        if prov.get(field):
            keys.add((field, prov[field]))
    return keys


def check_pseudo_exclusions(rows, reserved_rows, excluded_sources=()):
    """Refuse any row sharing a recording, original audio, decoded audio or clip with a reserved row, or from an excluded source."""
    if not reserved_rows:
        raise ValueError('asr_pseudo needs a nonempty reserved (held-out) manifest')
    reserved = set().union(*(recording_keys(r) for r in reserved_rows))
    excluded_sources = set(excluded_sources)
    for row in rows:
        if row['source_id'] in excluded_sources:
            raise ValueError(f'{row["id"]}: source {row["source_id"]} is held out')
        hit = recording_keys(row) & reserved
        if hit:
            raise ValueError(f'{row["id"]}: overlaps a held-out recording {sorted(hit)[0]}')


def load_manifest(path):
    with open(path) as f:
        rows = [validate(json.loads(line)) for line in f if line.strip()]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('duplicate row IDs')
    return rows


def check_splits(rows):
    """No recording, known speaker or exact source bytes across evaluation/train."""
    seen = {}
    for r in rows:
        split = 'test' if r['split'] == 'reserved_test' else r['split']
        if split == 'unassigned':
            continue
        keys = [('recording', r['source_id'], r['recording_id']), ('audio', r['audio_sha256'])]
        if r['speaker_id']:
            keys.append(('speaker', r['source_id'], r['speaker_id']))
        for key in keys:
            if key in seen and seen[key] != split:
                raise ValueError(f'cross-split leakage: {key}')
            seen[key] = split
