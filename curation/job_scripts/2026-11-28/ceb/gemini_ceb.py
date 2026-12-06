"""Gemini transcription, audio-native LID and English translation for Cebuano clips, several clips per request.

Runs on the Mac (the key lives in ~/gemini-key and is read into memory only; it is never printed or written).
Standard library only. Validation rules are copied from curation/gemini_transcribe.py (untracked in the shared
tree), so this file works on any checkout.

  snippets  DIR OUT.jsonl            verbatim transcript + language of every *.mp3 in DIR (station/feed checks)
  worker    --work DIR               resumable batch worker over a packed plan (see plan_gemini.py, pack_chunk.py)

Worker layout (DIR on the Mac, mirrored to dwnd by sync): plan.json, chunks/<n>.tar (opus clips), results/<n>.jsonl,
raw/<n>/<request>.json, errors.jsonl, status.json, STOP (touch to stop after the in-flight requests).
"""
import argparse
import base64
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request

LANG_CODES = ('fil', 'hil', 'ceb', 'bcl', 'ilo', 'eng', 'war', 'pag', 'pam', 'tsg', 'other', 'none')
SPOKEN_CODES = tuple(c for c in LANG_CODES if c != 'none')
CONFIDENCE_LEVELS = ('high', 'medium', 'low')
AUDIO_TYPES = ('speech', 'music_or_singing', 'noisy_or_overlap', 'no_speech')
TRANSLATION_RULES = ('Translate `sentence` into faithful English. Keep names, places and numbers; keep meaning and tone; '
                     'parts already in English stay as they are; no notes or explanations; keep unclear or untranslatable '
                     'words in [square brackets]. Never change `sentence` itself. An empty sentence gets an empty translation.')
PROMPT_VERSION = 'ceb-batch-v2'  # v2: END OF CLIP k markers in multi-clip requests

LID_SCHEMA = {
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
}
BATCH_SCHEMA = {
    'type': 'OBJECT',
    'properties': {'clips': {'type': 'ARRAY', 'items': {
        'type': 'OBJECT',
        'properties': {'clip': {'type': 'INTEGER'}, 'transcript': {'type': 'STRING'}, 'lid': LID_SCHEMA,
                       'translation_en': {'type': 'STRING'}},
        'required': ['clip', 'transcript', 'lid', 'translation_en']}}},
    'required': ['clips'],
}
BATCH_PROMPT = (
    'You will hear {n} separate, unrelated audio clips from Philippine podcasts. Each clip is introduced by a text '
    'marker "CLIP k". The expected source language is Cebuano (Bisaya, Binisaya), code `ceb`. Treat every clip on its '
    'own: never move words between clips, and never fill a clip with words from a neighbouring one.\n'
    'Return JSON {{"clips": [...]}} with exactly {n} objects, one per clip, in order, each with:\n'
    '- `clip`: the clip number k.\n'
    '- `transcript`: verbatim transcript of the exact words spoken in that clip, in the language(s) actually spoken, '
    'including English or Tagalog code-switching, in ordinary Cebuano spelling. Do NOT translate, summarize, correct, '
    'explain, or add speaker labels or timestamps. Words cut off at the clip edges may be omitted. "" if there is no '
    'intelligible speech (music, silence, noise).\n'
    '- `lid`: audio-grounded language identification with codes `ceb` (Cebuano/Bisaya, including Davao, Bohol and '
    'other Visayan-Mindanao Cebuano varieties), `fil` (Filipino/Tagalog), `hil` (Hiligaynon), `war` (Waray), `bcl`, '
    '`ilo`, `pam`, `pag`, `tsg`, `eng` (English), `other`, or `none` (no intelligible speech). Cebuano and Tagalog '
    'share many words: decide from Cebuano markers (e.g. ang/sa/nga/ug, dili, wala, naa, unsa, kini/kana, karon, '
    'gyud, man, kay, niya, ato/atong, mao) versus Tagalog markers (hindi, wala/walang, ito/iyan, ngayon, po, kasi, '
    'yung, naman, talaga, ng). Fields: `primary_language` (dominant language; `none` iff no speech), '
    '`languages_spoken` (all languages actually spoken; empty iff no speech), `code_switched` (true if more than one), '
    '`matches_expected` (true if Cebuano is primary or substantively spoken), `confidence` (high/medium/low), '
    '`audio_type` (speech, music_or_singing, noisy_or_overlap, no_speech).\n'
    '- `translation_en`: faithful English translation of that clip\'s `transcript`. ' + TRANSLATION_RULES
)
NEUTRAL_BATCH_PROMPT = (
    'You will hear {n} separate audio clips from Philippine podcasts or radio, each introduced by a text marker '
    '"CLIP k". The spoken language is unknown: it may be Cebuano, Tagalog/Filipino, English, Hiligaynon, Waray or '
    'another language. Return JSON {{"clips": [...]}} with exactly {n} objects in order, each with `clip` (k), '
    '`transcript` (verbatim words actually spoken in that clip, in the language spoken, never translated; "" if '
    'only music or no speech), `lid` (codes ceb, fil, hil, war, bcl, ilo, pam, pag, tsg, eng, other, none: '
    '`primary_language`, `languages_spoken`, `code_switched`, `matches_expected` = true if Cebuano is primary or '
    'substantively spoken, `confidence`, `audio_type`) and `translation_en` (faithful English translation of the '
    'transcript; "" if the transcript is empty).'
)
SNIPPET_PROMPT = (
    'This is a 30-second excerpt of a Philippine radio station or podcast. Return JSON with `transcript` (verbatim, '
    'in the language actually spoken, no translation; "" if nothing is spoken), `primary_language` (ISO 639-3: ceb, '
    'tgl, hil, war, eng, ilo, bcl, pam, none, ...), `speech_share` and `music_share` (fractions of the clip) and '
    '`content` (news_talk, call_in, drama, sermon_religious, music, ads, mixed, silence). Cebuano and Tagalog share '
    'many words: decide from markers such as dili/wala/naa/unsa/karon/gyud/nga (Cebuano) versus hindi/ito/ngayon/po/'
    'kasi/yung/naman (Tagalog).'
)
SNIPPET_SCHEMA = {
    'type': 'OBJECT',
    'properties': {'transcript': {'type': 'STRING'}, 'primary_language': {'type': 'STRING'},
                   'speech_share': {'type': 'NUMBER'}, 'music_share': {'type': 'NUMBER'}, 'content': {'type': 'STRING'}},
    'required': ['transcript', 'primary_language', 'speech_share', 'music_share', 'content'],
}
MIME = {'.opus': 'audio/ogg', '.ogg': 'audio/ogg', '.mp3': 'audio/mp3', '.flac': 'audio/flac', '.wav': 'audio/wav'}


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_key():
    return (Path.home() / 'gemini-key').read_text().strip()


class FatalError(RuntimeError):
    """Model gone or key refused: stop instead of retrying."""


class QuotaError(RuntimeError):
    def __init__(self, msg, retry_s, quota_ids):
        super().__init__(msg)
        self.retry_s = retry_s
        self.quota_ids = quota_ids


class Client:
    """At most `concurrency` requests in flight and at least `min_interval` seconds between request starts."""

    def __init__(self, key, model, concurrency=2, min_interval=4.0, thinking='minimal'):
        self.key, self.model, self.thinking = key, model, thinking
        self.sem = threading.Semaphore(concurrency)
        self.min_interval = min_interval
        self.lock = threading.Lock()
        self.next_start = 0.0

    def generate(self, parts, schema, timeout=600):
        body = {'contents': [{'parts': parts}],
                'generationConfig': {'temperature': 0, 'responseMimeType': 'application/json', 'responseSchema': schema}}
        if self.thinking != 'default':
            body['generationConfig']['thinkingConfig'] = {'thinkingLevel': self.thinking}
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent'
        data = json.dumps(body).encode()
        with self.sem:
            with self.lock:
                wait = self.next_start - time.monotonic()
                self.next_start = max(self.next_start, time.monotonic()) + self.min_interval
            if wait > 0:
                time.sleep(wait)
            req = urllib.request.Request(url, data=data, method='POST',
                                         headers={'x-goog-api-key': self.key, 'content-type': 'application/json'})
            began = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    resp = json.load(r)
            except urllib.error.HTTPError as exc:
                text = exc.read().decode(errors='replace')
                if exc.code == 429:
                    retry = re.search(r'"retryDelay":\s*"(\d+)(?:\.\d+)?s"', text)
                    ids = re.findall(r'"quotaId":\s*"([^"]+)"', text) or [text[:200]]
                    vals = re.findall(r'"quotaValue":\s*"(\d+)"', text)
                    err = QuotaError(f'HTTP 429 {ids} {vals}', int(retry.group(1)) if retry else 60, ids)
                    err.quota_values = vals
                    raise err from None
                if exc.code == 400 and not re.search(r'not (supported|enabled)|unknown name|invalid json payload', text, re.I):
                    raise ValueError(f'HTTP 400: {text[:300]}') from None  # likely a bad clip: split the group
                if exc.code == 400:
                    raise FatalError(f'HTTP 400 (request config): {text[:300]}') from None
                if exc.code in (401, 403, 404):
                    raise FatalError(f'HTTP {exc.code}: {text[:300]}') from None
                raise RuntimeError(f'HTTP {exc.code}: {text[:400]}') from None
            resp['_elapsed_s'] = round(time.monotonic() - began, 2)
            resp['_request_bytes'] = len(data)
            return resp


def response_text(resp):
    cands = resp.get('candidates') or [{}]
    parts = (cands[0].get('content') or {}).get('parts') or []
    return ''.join(p.get('text', '') for p in parts if not p.get('thought')).strip(), cands[0].get('finishReason')


def norm(text):
    return ' '.join((text or '').split())


def validate_lid(lid, has_speech):
    """Copied from curation/gemini_transcribe.validate_lid (expected language fixed to ceb)."""
    if not isinstance(lid, dict):
        raise ValueError('lid must be a dict')
    primary, spoken = lid.get('primary_language'), lid.get('languages_spoken')
    if primary not in LANG_CODES:
        raise ValueError(f'invalid primary_language: {primary}')
    if not isinstance(spoken, list) or any(c not in SPOKEN_CODES for c in spoken):
        raise ValueError(f'invalid languages_spoken: {spoken}')
    if lid.get('confidence') not in CONFIDENCE_LEVELS or lid.get('audio_type') not in AUDIO_TYPES:
        raise ValueError('invalid confidence or audio_type')
    if not isinstance(lid.get('code_switched'), bool) or not isinstance(lid.get('matches_expected'), bool):
        raise ValueError('code_switched and matches_expected must be booleans')
    if has_speech:
        if primary == 'none' or not spoken:
            raise ValueError('speech clip must have a primary language')
        if primary not in spoken:
            spoken = [primary] + [c for c in spoken if c != primary]
    elif primary != 'none' or spoken:
        raise ValueError('empty transcript must have primary_language=none')
    return {'expected_language': 'ceb', 'primary_language': primary, 'languages_spoken': list(dict.fromkeys(spoken)),
            'code_switched': len(set(spoken)) > 1 if has_speech else False,
            'matches_expected': bool(lid['matches_expected']) if has_speech else False,
            'confidence': lid['confidence'], 'audio_type': lid['audio_type'], 'status': 'machine_draft'}


def parse_clip(item):
    hyp, tr, lid = norm(item.get('transcript')), norm(item.get('translation_en')), item.get('lid')
    if not hyp:
        tr = ''
        if isinstance(lid, dict):
            lid = dict(lid, primary_language='none', languages_spoken=[], code_switched=False, matches_expected=False)
            if lid.get('audio_type') == 'speech':
                lid['audio_type'] = 'no_speech'
    elif not tr:
        raise ValueError('nonempty transcript without translation')
    return hyp, tr, validate_lid(lid, bool(hyp))


def batch_parts(clips, prompt=None):
    """clips: list of (clip_id, path). Text marker before each audio part."""
    parts = [{'text': (prompt or BATCH_PROMPT).format(n=len(clips))}]
    for k, (_, path) in enumerate(clips, 1):
        parts.append({'text': f'CLIP {k}'})
        parts.append({'inline_data': {'mime_type': MIME[Path(path).suffix], 'data': base64.b64encode(Path(path).read_bytes()).decode()}})
        if len(clips) > 1:
            parts.append({'text': f'END OF CLIP {k}'})
    parts.append({'text': f'End of clips. Return exactly {len(clips)} objects, clips 1 to {len(clips)}.'})
    return parts


def transcribe_batch(client, clips, prompt=None):
    """Returns (records, raw). Raises ValueError when the response does not cover every clip exactly once."""
    resp = client.generate(batch_parts(clips, prompt), BATCH_SCHEMA)
    text, finish = response_text(resp)
    if not text:
        raise ValueError(f'empty response (finish {finish})')
    items = json.loads(text).get('clips')
    if not isinstance(items, list) or sorted(i.get('clip') for i in items) != list(range(1, len(clips) + 1)):
        raise ValueError(f'clip coverage mismatch: got {len(items) if isinstance(items, list) else items!r} for {len(clips)}')
    model_version = resp.get('modelVersion') or client.model
    out = []
    for item in sorted(items, key=lambda i: i['clip']):
        clip_id = clips[item['clip'] - 1][0]
        hyp, tr, lid = parse_clip(item)
        out.append({'id': clip_id, 'hypothesis': hyp, 'source_sentence_sha256': hashlib.sha256(hyp.encode()).hexdigest(),
                    'translation_en': tr, 'lid': lid, 'model_version': model_version, 'finish_reason': finish,
                    'batch_size': len(clips), 'prompt_version': PROMPT_VERSION})
    return out, resp


# ---------------------------------------------------------------- snippets (station / feed language checks)

def cmd_snippets(a):
    client = Client(read_key(), a.model, concurrency=1, min_interval=a.min_interval, thinking=a.thinking)
    done = set()
    if a.out.exists():
        done = {json.loads(l)['snippet'] for l in a.out.read_text().splitlines() if l.strip()}
    with a.out.open('a') as out:
        for path in sorted(a.dir.glob('*.mp3')):
            if path.name in done:
                continue
            parts = [{'inline_data': {'mime_type': 'audio/mp3', 'data': base64.b64encode(path.read_bytes()).decode()}},
                     {'text': SNIPPET_PROMPT}]
            for attempt in range(6):
                try:
                    resp = client.generate(parts, SNIPPET_SCHEMA)
                    row = dict(snippet=path.name, model=resp.get('modelVersion', a.model), **json.loads(response_text(resp)[0]))
                    break
                except QuotaError as e:
                    print(f'429 {e.quota_ids} retry {e.retry_s}s', flush=True)
                    time.sleep(min(600, e.retry_s + 5))
                except Exception as e:
                    row = dict(snippet=path.name, error=str(e)[:300])
                    time.sleep(10)
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            print(path.name, row.get('primary_language'), row.get('speech_share'), row.get('content'),
                  (row.get('transcript') or row.get('error') or '')[:160], flush=True)


def cmd_groups(a):
    """One batch request per <group>__<k>.(opus|mp3) prefix: transcript + LID of each clip, for station/feed checks."""
    client = Client(read_key(), a.model, concurrency=1, min_interval=a.min_interval, thinking=a.thinking)
    done = set()
    if a.out.exists():
        done = {json.loads(l)['group'] for l in a.out.read_text().splitlines() if l.strip()}
    groups = {}
    for path in sorted(a.dir.iterdir()):
        if path.suffix in ('.opus', '.mp3') and '__' in path.stem:
            groups.setdefault(path.stem.rsplit('__', 1)[0], []).append(path)
    with a.out.open('a') as out:
        for g, paths in sorted(groups.items()):
            if g in done:
                continue
            clips = [(p.stem, p) for p in paths]
            for attempt in range(4):
                try:
                    records, resp = transcribe_batch(client, clips, NEUTRAL_BATCH_PROMPT if a.neutral else None)
                    row = dict(group=g, model=resp.get('modelVersion', a.model), neutral=a.neutral, clips=records)
                    break
                except QuotaError as e:
                    print(f'429 {e.quota_ids} retry {e.retry_s}s', flush=True)
                    if any('PerDay' in q for q in e.quota_ids):
                        raise SystemExit('daily quota exhausted for ' + a.model)
                    time.sleep(min(600, e.retry_s + 5))
                except Exception as e:
                    row = dict(group=g, error=str(e)[:300])
                    time.sleep(10)
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            for r in row.get('clips', []):
                print(r['id'], r['lid']['primary_language'], r['lid']['audio_type'], r['hypothesis'][:150], flush=True)
            if 'error' in row:
                print(g, row['error'], flush=True)


# ---------------------------------------------------------------- batch worker

class Worker:
    def __init__(self, a):
        self.a, self.work = a, a.work
        self.plan = json.loads((a.work / 'plan.json').read_text())
        self.client = Client(read_key(), a.model, concurrency=a.concurrency, min_interval=a.min_interval, thinking=a.thinking)
        self.lock = threading.Lock()
        self.fetching = {}
        self.last_sync = time.monotonic()
        self.reference = {}
        if a.reference:
            for line in Path(a.reference).read_text().splitlines():
                r = json.loads(line)
                self.reference[r['id']] = r['hypothesis']
        self.status_path = a.work / 'status.json'
        self.status = json.loads(self.status_path.read_text()) if self.status_path.exists() else {}
        self.status.update(model=a.model, thinking=a.thinking, batch_size=a.batch_size, concurrency=a.concurrency, min_interval=a.min_interval,
                           pid=os.getpid(), state='running', started_at=utcnow(), prompt_version=PROMPT_VERSION)
        stop = a.work / 'STOP'
        if stop.exists() and stop.read_text().startswith('quota'):
            stop.unlink()  # a new run after a quota stop; a manual STOP (other text) is kept
        self.status.setdefault('requests', 0)
        self.status.setdefault('quota_429', 0)
        self.status.setdefault('clips_done', 0)
        self.status.setdefault('errors', 0)
        self.save()

    def save(self):
        with self.lock:
            self.status['updated_at'] = utcnow()
            tmp = self.status_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.status, indent=1) + '\n')
            tmp.replace(self.status_path)

    def log_error(self, **kw):
        with self.lock, (self.work / 'errors.jsonl').open('a') as f:
            f.write(json.dumps(dict(at=utcnow(), **kw)) + '\n')
            self.status['errors'] += 1

    def wait_daily_budget(self):
        """Self-imposed requests/day cap so the shared free-tier key keeps room for the other agents."""
        if not self.a.daily_requests:
            return
        while not self.stop_requested():
            day = dt.datetime.now(dt.timezone(dt.timedelta(hours=-8))).strftime('%Y-%m-%d')
            with self.lock:
                used = self.status.setdefault('requests_by_pt_day', {}).get(day, 0)
                if used < self.a.daily_requests:
                    self.status['requests_by_pt_day'][day] = used + 1
                    return
                self.status['state'] = f'daily cap {self.a.daily_requests} reached for {day} (PT)'
            self.save()
            time.sleep(900)

    def stop_requested(self):
        return (self.work / 'STOP').exists()

    def fetch_chunk(self, n):
        """Ask dwnd to pack chunk n (idempotent there) and copy the tar here."""
        tar = self.work / 'chunks' / f'{n:05d}.tar'
        with self.lock:
            ev = self.fetching.setdefault(n, threading.Lock())
        with ev:
            if tar.exists():
                return tar
            return self._fetch(n, tar)

    def _fetch(self, n, tar):
        tar.parent.mkdir(exist_ok=True)
        remote = self.plan['remote_work']
        subprocess.run(['ssh', self.plan['remote_host'], f'cd ~/chika-curation/repo && nice -n 15 python3 '
                        f'curation/job_scripts/2026-11-28/ceb/pack_chunk.py --work {remote} --chunk {n}'],
                       check=True, capture_output=True, timeout=1800)
        part = tar.with_suffix('.part')
        subprocess.run(['scp', '-q', f'{self.plan["remote_host"]}:{remote}/chunks/{n:05d}.tar', str(part)], check=True, timeout=1800)
        part.replace(tar)
        return tar

    def prefetch(self, n):
        try:
            self.fetch_chunk(n)
        except Exception as e:
            self.log_error(chunk=n, kind='prefetch', error=str(e)[:300])

    def run_batch(self, n, clips, results_f, raw_dir):
        """clips: list of (id, path). Splits on malformed responses; returns False on quota stop."""
        queue = [clips]
        while queue:
            if self.stop_requested():
                return False
            group = queue.pop(0)
            self.wait_daily_budget()
            try:
                records, resp = transcribe_batch(self.client, group)
            except QuotaError as e:
                with self.lock:
                    self.status['quota_429'] += 1
                    self.status['last_429'] = dict(at=utcnow(), quota_ids=e.quota_ids, retry_s=e.retry_s,
                                                   quota_values=getattr(e, 'quota_values', []))
                self.save()
                if e.retry_s > 600 or any('PerDay' in q for q in e.quota_ids):
                    # Coordinator rule (2026-11-28): never wait out a long quota 429; stop cleanly and record it.
                    with self.lock:
                        self.status['state'] = f'stopped_quota: {e.quota_ids} {getattr(e, "quota_values", [])} retry {e.retry_s}s'
                    (self.work / 'STOP').write_text(f'quota {e.quota_ids} {getattr(e, "quota_values", [])} at {utcnow()}\n')
                    self.save()
                    return False
                time.sleep(max(5, e.retry_s + random.uniform(2, 8)))
                queue.insert(0, group)
                continue
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                if len(group) > 1:
                    half = len(group) // 2
                    queue[:0] = [group[:half], group[half:]]
                    self.log_error(chunk=n, kind='split', size=len(group), error=str(e)[:300])
                else:
                    self.log_error(chunk=n, kind='clip_failed', id=group[0][0], error=str(e)[:300])
                continue
            except FatalError as e:
                self.log_error(chunk=n, kind='fatal', error=str(e)[:300])
                (self.work / 'STOP').write_text(f'fatal: {e}\n')
                return False
            except Exception as e:  # network or 5xx: wait and retry the same group
                self.log_error(chunk=n, kind='transport', size=len(group), error=str(e)[:300])
                time.sleep(60)
                queue.insert(0, group)
                continue
            req = hashlib.sha256(''.join(c[0] for c in group).encode()).hexdigest()[:16]
            usage = resp.get('usageMetadata', {})
            (raw_dir / f'{req}.json').write_text(json.dumps(dict(ids=[c[0] for c in group], response=resp)))
            with self.lock:
                for r in records:
                    r.update(request=req, request_encoding=self.plan['encoding'], created_at=utcnow())
                    results_f.write(json.dumps(r, ensure_ascii=False) + '\n')
                results_f.flush()
                self.status['requests'] += 1
                self.status['clips_done'] += len(records)
                self.status['last_usage'] = usage
                self.status['last_elapsed_s'] = resp.get('_elapsed_s')
                self.status['tokens_total'] = self.status.get('tokens_total', 0) + int(usage.get('totalTokenCount') or 0)
            self.check_reference(records)
            self.save()
            self.maybe_sync()
        return True

    def maybe_sync(self, every=1800):
        """Push results to dwnd at most every `every` seconds, in the background."""
        if not self.a.sync or time.monotonic() - self.last_sync < every:
            return
        self.last_sync = time.monotonic()
        threading.Thread(target=subprocess.run, daemon=True,
                         args=([sys.executable, str(Path(__file__).with_name('sync_results.py')), '--work', str(self.work)],),
                         kwargs={'timeout': 1800}).start()

    def check_reference(self, records):
        """Clip-shift guard: compare a multi-clip batch with single-clip reference transcripts of the same clips."""
        if not self.reference or len(records) < 2:
            return
        import difflib
        sims = [difflib.SequenceMatcher(None, r['hypothesis'], self.reference[r['id']]).ratio()
                for r in records if r['id'] in self.reference and (r['hypothesis'] or self.reference[r['id']])]
        if not sims:
            return
        mean = sum(sims) / len(sims)
        with self.lock:
            self.status.setdefault('reference_checks', []).append(dict(at=utcnow(), batch=len(records), clips=len(sims), mean_sim=round(mean, 3)))
            if mean < self.a.reference_min_sim and self.status.get('batch_size_now', self.a.batch_size) > 1:
                self.status['batch_size_now'] = 1
                self.status['batch_fallback'] = f'mean similarity {mean:.2f} to single-clip reference < {self.a.reference_min_sim}; batch size set to 1'

    @staticmethod
    def done_ids(res_path):
        done = set()
        if res_path.exists():
            for line in res_path.read_text().splitlines():
                try:
                    done.add(json.loads(line)['id'])
                except ValueError:
                    pass  # a torn last line from a kill; the clip is simply redone
        return done

    def run_chunk(self, n):
        res_path = self.work / 'results' / f'{n:05d}.jsonl'
        res_path.parent.mkdir(exist_ok=True)
        done = self.done_ids(res_path)
        failed = set()
        if (self.work / 'errors.jsonl').exists():
            for line in (self.work / 'errors.jsonl').read_text().splitlines():
                e = json.loads(line)
                if e.get('kind') == 'clip_failed' and e.get('chunk') == n and 'without translation' not in e.get('error', ''):
                    failed.add(e['id'])
        ids = [i for i in self.plan['chunks'][n] if i not in done and i not in failed]
        if not ids:
            return True
        tar = self.fetch_chunk(n)
        cache = self.work / 'cache' / f'{n:05d}'
        if not cache.exists():
            tmp = cache.with_suffix('.tmp')
            tmp.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar) as t:
                for m in t.getmembers():
                    if m.isfile() and '/' not in m.name and m.name.endswith('.opus'):
                        t.extract(m, tmp)
            tmp.replace(cache)
        raw_dir = self.work / 'raw' / f'{n:05d}'
        raw_dir.mkdir(parents=True, exist_ok=True)
        pending = list(ids)
        ok = [True]
        with res_path.open('a') as f:
            def loop():
                while ok[0]:
                    with self.lock:
                        size = self.status.get('batch_size_now', self.a.batch_size)
                        # Antigravity appends to the same results file. A chunk takes days at the daily cap, so
                        # re-read it before every batch and skip clips that were finished meanwhile (447 clips of
                        # chunk 0 were transcribed twice before this check existed).
                        fresh = self.done_ids(res_path)
                        skipped = [i for i in pending if i in fresh]
                        if skipped:
                            pending[:] = [i for i in pending if i not in fresh]
                            self.status['skipped_done_elsewhere'] = self.status.get('skipped_done_elsewhere', 0) + len(skipped)
                        g = [(i, cache / f'{i}.opus') for i in pending[:size]]
                        del pending[:size]
                    if not g:
                        return
                    if not self.run_batch(n, g, f, raw_dir):
                        ok[0] = False
                        return
            threads = [threading.Thread(target=loop) for t in range(self.a.concurrency)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        return ok[0]

    def run(self):
        chunks = range(self.a.first_chunk, min(len(self.plan['chunks']), self.a.last_chunk + 1))
        for n in chunks:
            if self.stop_requested():
                break
            self.status['chunk'] = n
            self.status['state'] = 'running'
            self.save()
            if n + 1 < len(self.plan['chunks']):
                threading.Thread(target=self.prefetch, args=(n + 1,), daemon=True).start()
            if not self.run_chunk(n):
                break
            if self.a.sync:
                subprocess.run([sys.executable, str(Path(__file__).with_name('sync_results.py')), '--work', str(self.work)],
                               timeout=1800)
        if not str(self.status.get('state', '')).startswith('stopped_quota'):
            self.status['state'] = 'stopped' if self.stop_requested() else 'finished_range'
        self.save()
        if self.a.sync:
            subprocess.run([sys.executable, str(Path(__file__).with_name('sync_results.py')), '--work', str(self.work)], timeout=1800)


def cmd_worker(a):
    Worker(a).run()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('snippets')
    s.add_argument('dir', type=Path)
    s.add_argument('out', type=Path)
    s.add_argument('--model', default='gemini-3.5-flash')
    s.add_argument('--min-interval', type=float, default=4.0)
    s.add_argument('--thinking', default='minimal', help='thinkingLevel, or "default" to send none')
    g = sub.add_parser('groups')
    g.add_argument('dir', type=Path)
    g.add_argument('out', type=Path)
    g.add_argument('--model', default='gemini-3.5-flash-lite')
    g.add_argument('--min-interval', type=float, default=4.0)
    g.add_argument('--thinking', default='default')
    g.add_argument('--neutral', action='store_true', help='do not tell the model the expected language')
    w = sub.add_parser('worker')
    w.add_argument('--work', type=Path, required=True)
    w.add_argument('--model', default='gemini-3.5-flash-lite')
    w.add_argument('--batch-size', type=int, default=10)
    w.add_argument('--concurrency', type=int, default=2, choices=(1, 2))
    w.add_argument('--min-interval', type=float, default=4.0)
    w.add_argument('--thinking', default='minimal', help='thinkingLevel, or "default" to send none')
    w.add_argument('--first-chunk', type=int, default=0)
    w.add_argument('--last-chunk', type=int, default=10**9)
    w.add_argument('--sync', action='store_true', help='copy results to dwnd after each chunk')
    w.add_argument('--daily-requests', type=int, default=0, help='own cap per Pacific day (free-tier quota day); 0 = none')
    w.add_argument('--reference', type=Path, help='single-clip results (jsonl) used as a clip-shift guard for batches')
    w.add_argument('--reference-min-sim', type=float, default=0.6)
    a = p.parse_args()
    {'snippets': cmd_snippets, 'groups': cmd_groups, 'worker': cmd_worker}[a.cmd](a)


if __name__ == '__main__':
    main()
