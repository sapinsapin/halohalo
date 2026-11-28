"""Ask Gemini what language a radio snippet is in and how much of it is talk.

python3 station_lid.py SNIPPET_DIR OUT.jsonl [--model gemini-3.5-flash-lite]
SNIPPET_DIR holds <station>__<offset>.mp3 files. Reads the key from ~/gemini-key (never printed). One request at a time,
so it can share the key with other workers. Resumable: snippets already in OUT.jsonl are skipped.
"""
import argparse
import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPT = (
    'This is a 30-second clip of a Philippine radio station. Listen and answer in JSON only.\n'
    'primary_language: ISO 639-3 code of the main spoken language (e.g. bcl, ceb, hil, ilo, pam, tgl, eng, war); '
    '"none" if nothing is spoken.\n'
    'other_languages: other languages heard (codes).\n'
    'speech_share, music_share, ads_or_jingle_share: fractions of the clip, summing to about 1.\n'
    'content: one of news_talk, call_in, drama, sermon_religious, music, ads, mixed, silence.\n'
    'confidence: 0 to 1 for primary_language.\n'
    'note: at most 15 words, e.g. what kind of programme it is.\n'
    'excerpt: the first 20 or so spoken words, verbatim in the original language (empty if none), so a reader can '
    'check the language. Philippine regional languages (Hiligaynon, Cebuano, Bikol, Ilocano, Kapampangan, Waray) are '
    'often mistaken for Tagalog: decide from function words, not from the station region.'
)
SCHEMA = {
    'type': 'OBJECT',
    'properties': {
        'primary_language': {'type': 'STRING'},
        'other_languages': {'type': 'ARRAY', 'items': {'type': 'STRING'}},
        'speech_share': {'type': 'NUMBER'}, 'music_share': {'type': 'NUMBER'},
        'ads_or_jingle_share': {'type': 'NUMBER'},
        'content': {'type': 'STRING'}, 'confidence': {'type': 'NUMBER'}, 'note': {'type': 'STRING'},
        'excerpt': {'type': 'STRING'},
    },
    'required': ['primary_language', 'speech_share', 'music_share', 'content', 'confidence'],
}


def ask(path, model, key):
    body = {'contents': [{'parts': [
        {'inline_data': {'mime_type': 'audio/mpeg', 'data': base64.b64encode(path.read_bytes()).decode()}},
        {'text': PROMPT}]}],
        'generationConfig': {'temperature': 0, 'responseMimeType': 'application/json', 'responseSchema': SCHEMA}}
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    for attempt in range(6):
        req = urllib.request.Request(url, json.dumps(body).encode(),
                                     {'Content-Type': 'application/json', 'x-goog-api-key': key})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.load(r)
            return json.loads(resp['candidates'][0]['content']['parts'][0]['text']), resp.get('modelVersion', model)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503) and attempt < 5:
                time.sleep(15 * (attempt + 1))
                continue
            raise RuntimeError(f'HTTP {e.code} for {path.name}: {e.read()[:300]!r}') from None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('snippets', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--model', default="gemini-3.8-flash")
    a = p.parse_args()
    key = (Path.home() / 'gemini-key').read_text().strip()
    done = set()
    if a.out.exists():
        done = {json.loads(line)['snippet'] for line in a.out.read_text().splitlines() if line.strip()}
    with a.out.open('a') as out:
        for path in sorted(a.snippets.glob('*.mp3')):
            if path.name in done:
                continue
            station, offset = path.stem.rsplit('__', 1)
            try:
                answer, model = ask(path, a.model, key)
                row = dict(snippet=path.name, station=station, offset_s=int(offset), model=model, **answer)
            except Exception as e:  # keep going; the row records the failure
                row = dict(snippet=path.name, station=station, offset_s=int(offset), error=str(e)[:400])
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            print(row.get('station'), row.get('offset_s'), row.get('primary_language'), row.get('speech_share'),
                  row.get('content'), row.get('error', ''), flush=True)
            time.sleep(2)


if __name__ == '__main__':
    main()
