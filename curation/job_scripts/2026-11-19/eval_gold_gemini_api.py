"""Transcribe, run audio-native LID, and translate a comparison set with the Gemini API (key from ~/gemini-key).

Uses `curation.gemini_transcribe` structured JSON output so each clip returns verbatim `hypothesis`, audio-grounded
`lid` (`primary_language`, `languages_spoken`, `code_switched`, `matches_expected`, `confidence`, `audio_type`),
and SHA-256-bound `translation_en`. Results cache per clip in GOLD/gemini/<model>/<lang>.jsonl; reruns skip done
clips and also write `<lang>.translations.jsonl` and `lid_summary.json`. Standard library only.

Usage (Mac, repo root, PYTHONPATH=.):
  python3 curation/job_scripts/2026-11-19/eval_gold_gemini_api.py GOLD_DIR --model gemini-pro-latest [--languages fil hil ceb bcl ilo]
"""
import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from curation.gemini_transcribe import summarize_lid, transcribe_clip_api

p = argparse.ArgumentParser()
p.add_argument('gold')
p.add_argument('--model', required=True)
p.add_argument('--languages', nargs='*', default=['fil', 'hil', 'ceb', 'bcl', 'ilo'])
p.add_argument('--min-interval', type=float, default=4.0, help='seconds between requests (free-tier pacing)')
a = p.parse_args()

key = (Path.home() / 'gemini-key').read_text().strip()
gold = Path(a.gold).resolve()
outd = gold / 'gemini' / a.model
outd.mkdir(parents=True, exist_ok=True)
last = 0.0
summary = {}

for lang in a.languages:
    refs = [json.loads(l) for l in (gold / lang / 'refs.jsonl').read_text().splitlines() if l.strip()]
    path = outd / f'{lang}.jsonl'
    existing = [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
    done = {r['id'] for r in existing}
    for r in refs:
        if r['id'] in done:
            continue
        try:
            rec, last = transcribe_clip_api(gold / r['file'], r['id'], lang, a.model, key,
                                            min_interval=a.min_interval, last_call=last)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        with path.open('a') as out:
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
        existing.append(rec)
    t_path = outd / f'{lang}.translations.jsonl'
    t_lines = [
        json.dumps({
            'id': r['id'],
            'source_sentence_sha256': r['source_sentence_sha256'],
            'translation_en': r['translation_en'],
            'model': r.get('model_version') or a.model,
        }, ensure_ascii=False)
        for r in existing if 'translation_en' in r
    ]
    t_path.write_text('\n'.join(t_lines) + ('\n' if t_lines else ''))
    if existing and all('lid' in r for r in existing):
        summary[lang] = summarize_lid(existing, lang)
    print(a.model, lang, 'done', f'({len(existing)}/{len(refs)})', flush=True)

if summary:
    (outd / 'lid_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
