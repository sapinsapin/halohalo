"""Stream existing published `sapinsapin/chika` configs on the Mac and run single-pass Gemini audio LID + transcript + English translation.

Streams embedded FLAC bytes directly in memory (zero local audio storage needed), calls `curation.gemini_transcribe`
with `gemini-3.5-flash-lite` (key read from ~/gemini-key, never printed), caches one JSON line per clip under
OUTPUT/<config>.jsonl, skips done IDs on resume, writes live status.json + <config>.lid_summary.json, and stops
cleanly on quota exhaustion instead of looping.

Usage (Mac, repo root, PYTHONPATH=.):
  curation/.venv/bin/python curation/job_scripts/2026-11-19/enrich_existing_datasets_gemini.py OUTPUT_DIR \
      [--model gemini-3.5-flash-lite] [--min-interval 1.5] [--max-per-config 0] [--configs ...]
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets import Audio, load_dataset
from curation.gemini_transcribe import (
    EXPECTED_NAMES, PROMPT_TEMPLATE, RESPONSE_SCHEMA, canonical_lang, parse_response, summarize_lid,
)

DEFAULT_CONFIGS = [
    'hil_dwnd_asr_1181_v1',
    'fil_dwnd_asr_2000_v1',
    'fil_dwnd_asr_4000_v1',
    'fil_dwnd_asr_9927_v1',
    'bik_dwnd_batch_asr_40574_v1',
    'hil_dwnd_batch_asr_54272_v1',
    'fil_dwnd_batch_asr_62826_v1',
]


def call_bytes(flac_bytes, clip_id, expected_lang, model, api_key, min_interval, last_call):
    code = canonical_lang(expected_lang)
    prompt = PROMPT_TEMPLATE.format(expected_name=EXPECTED_NAMES.get(expected_lang, expected_lang), expected_code=code)
    body = {
        'contents': [{
            'parts': [
                {'inline_data': {'mime_type': 'audio/flac', 'data': base64.b64encode(flac_bytes).decode()}},
                {'text': prompt},
            ]
        }],
        'generationConfig': {
            'temperature': 0,
            'responseMimeType': 'application/json',
            'responseSchema': RESPONSE_SCHEMA,
        },
    }
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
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
        except (ValueError, json.JSONDecodeError) as exc:
            if attempt < 1:
                time.sleep(2)
                continue
            raise ValueError(f'{model} invalid payload at {expected_lang}/{clip_id}: {exc}') from exc
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode(errors='replace')[:300]
            if exc.code in (429, 500, 503) and attempt < 3:
                time.sleep(20 * (attempt + 1))
                continue
            raise RuntimeError(f'{model} HTTP {exc.code} at {expected_lang}/{clip_id}: {msg}') from exc
    raise RuntimeError(f'{model} exhausted retries at {expected_lang}/{clip_id}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('output')
    p.add_argument('--repo', default='sapinsapin/chika')
    p.add_argument('--model', default='gemini-3.5-flash-lite')
    p.add_argument('--min-interval', type=float, default=1.5)
    p.add_argument('--max-per-config', type=int, default=0, help='0 = all rows')
    p.add_argument('--configs', nargs='*', default=DEFAULT_CONFIGS)
    a = p.parse_args()

    key = (Path.home() / 'gemini-key').read_text().strip()
    out = Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / 'status.json'
    status = {'model': a.model, 'repo': a.repo, 'started_at': time.time(), 'configs': {}}

    def save_status():
        tmp = status_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(status, indent=2) + '\n')
        tmp.replace(status_path)

    save_status()
    last = 0.0

    for cfg in a.configs:
        path = out / f'{cfg}.jsonl'
        existing = [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
        done = {r['id'] for r in existing}
        st = {'status': 'running', 'done': len(done), 'started_at': time.time()}
        status['configs'][cfg] = st
        save_status()

        ds = load_dataset(a.repo, cfg, split='unassigned', streaming=True, token=True).cast_column('audio', Audio(decode=False))
        expected_lang = cfg.split('_')[0]
        processed_this_run = 0
        for row in ds:
            rid = row['id']
            if rid in done:
                continue
            if a.max_per_config and len(done) >= a.max_per_config:
                break
            lang = row.get('language') or expected_lang
            flac_bytes = row['audio']['bytes']
            prov = json.loads(row.get('provenance_json') or '{}')
            audio_sha = prov.get('audio_sha256') or hashlib.sha256(flac_bytes).hexdigest()
            existing_sentence = row.get('sentence') or ''
            try:
                rec, last = call_bytes(flac_bytes, rid, lang, a.model, key, a.min_interval, last)
            except ValueError as exc:
                err_path = out / f'{cfg}.errors.jsonl'
                with err_path.open('a') as ef:
                    ef.write(json.dumps({'id': rid, 'config': cfg, 'error': str(exc)[:300]}) + '\n')
                st['skipped_errors'] = st.get('skipped_errors', 0) + 1
                save_status()
                continue
            except Exception as exc:
                st.update(status='stopped_error', error=str(exc)[:300], done=len(done), stopped_at=time.time())
                save_status()
                if existing:
                    (out / f'{cfg}.lid_summary.json').write_text(json.dumps(summarize_lid(existing, expected_lang), indent=2) + '\n')
                raise SystemExit(f'Stopped at {cfg}/{rid}: {exc}') from exc
            rec['config'] = cfg
            rec['audio_sha256'] = audio_sha
            rec['lid']['audio_sha256'] = audio_sha
            rec['existing_sentence'] = existing_sentence
            rec['existing_sentence_sha256'] = hashlib.sha256(existing_sentence.encode()).hexdigest()
            with path.open('a') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            done.add(rid)
            existing.append(rec)
            processed_this_run += 1
            if processed_this_run % 10 == 0:
                summary = summarize_lid(existing, expected_lang)
                st.update(done=len(done), matches_expected_pct=summary['matches_expected_pct'], off_target=summary['off_target'])
                save_status()
                (out / f'{cfg}.lid_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        summary = summarize_lid(existing, expected_lang) if existing else {}
        if summary:
            (out / f'{cfg}.lid_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        st.update(status='complete', done=len(done), finished_at=time.time(),
                  matches_expected_pct=summary.get('matches_expected_pct'), off_target=summary.get('off_target'))
        save_status()
        print(f'{cfg}: done={len(done)} on_target={summary.get("matches_expected_pct")}% off_target={summary.get("off_target")}', flush=True)

    status.update(status='complete', finished_at=time.time())
    save_status()


if __name__ == '__main__':
    main()
