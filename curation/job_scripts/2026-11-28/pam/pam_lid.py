"""Kapampangan-vs-Tagalog check for 30 s snippets: Gemini returns a short verbatim excerpt plus language shares.

python3 pam_lid.py SNIPPET_DIR OUT.jsonl [--model gemini-3.5-flash-lite] [--limit N]
Adapted from curation/job_scripts/2026-11-28/coord/station_lid.py. The excerpt lets a person (or halolib.lid text LID)
check the label: Kapampangan function words (ing, ning, king, keng, ku, mu, ya, la, ali, e, nanu, atin, ngeni,
dakal, mayap, kekami) look nothing like Tagalog ones (ang, ng, sa, ako, siya, hindi, ano, may, ngayon, marami).
Snippets are <source>__<offset>.mp3. Reads the key from ~/gemini-key (never printed). One request at a time so the
shared key stays under two concurrent requests. Resumable: snippets already in OUT.jsonl are skipped.
"""
import argparse
import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPT = (
    'This 30-second clip comes from a broadcast or podcast in Central Luzon, Philippines (Pampanga/Tarlac). '
    'The candidate language is Kapampangan (ISO 639-3 pam). Kapampangan is NOT Tagalog: Kapampangan uses words such as '
    'ing, ning, king, keng, ku, mu, ya, la, ali, e, nanu, atin, ngeni, dakal, mayap, kekami, karela, ikayu; Tagalog uses '
    'ang, ng, sa, ako, siya, hindi, ano, may, ngayon, marami, mabuti, kami, sila. Listen carefully and answer in JSON.\n'
    'excerpt: verbatim transcript of up to 40 words of the speech, in the original language (empty if no speech).\n'
    'primary_language: ISO 639-3 code of the main spoken language (pam, tgl, eng, ilo, pag, ceb, ...; "none" if no '
    'speech).\n'
    'pam_share, tgl_share, eng_share, other_share: fractions of the SPEECH in each language, summing to about 1.\n'
    'speech_share, music_share: fractions of the clip.\n'
    'content: one of news_talk, call_in, sermon_religious, mass_liturgy, drama, interview, monologue, music, ads, '
    'mixed, silence.\n'
    'confidence: 0 to 1 for primary_language.'
)
SCHEMA = {
    'type': 'OBJECT',
    'properties': {
        'excerpt': {'type': 'STRING'}, 'primary_language': {'type': 'STRING'},
        'pam_share': {'type': 'NUMBER'}, 'tgl_share': {'type': 'NUMBER'}, 'eng_share': {'type': 'NUMBER'},
        'other_share': {'type': 'NUMBER'}, 'speech_share': {'type': 'NUMBER'}, 'music_share': {'type': 'NUMBER'},
        'content': {'type': 'STRING'}, 'confidence': {'type': 'NUMBER'},
    },
    'required': ['excerpt', 'primary_language', 'pam_share', 'tgl_share', 'speech_share', 'content', 'confidence'],
}


class QuotaStop(Exception):
    """A 429 that will not clear soon (daily free-tier cap, or retryDelay over 10 minutes): stop, do not retry."""


def quota_wait(body):
    """Seconds Gemini asks us to wait, and whether the violated quota is a per-day one."""
    try:
        details = json.loads(body)['error'].get('details', [])
    except (ValueError, KeyError, TypeError):
        return None, False
    delay, per_day = None, False
    for d in details:
        if 'retryDelay' in d:
            try:
                delay = float(str(d['retryDelay']).rstrip('s'))
            except ValueError:
                pass
        for v in d.get('violations', []):
            per_day = per_day or 'PerDay' in v.get('quotaId', '')
    return delay, per_day


def ask(path, model, key):
    body = {'contents': [{'parts': [
        {'inline_data': {'mime_type': 'audio/mpeg', 'data': base64.b64encode(path.read_bytes()).decode()}},
        {'text': PROMPT}]}],
        'generationConfig': {'temperature': 0, 'responseMimeType': 'application/json', 'responseSchema': SCHEMA}}
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    for attempt in range(4):
        req = urllib.request.Request(url, json.dumps(body).encode(),
                                     {'Content-Type': 'application/json', 'x-goog-api-key': key})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.load(r)
            return json.loads(resp['candidates'][0]['content']['parts'][0]['text']), resp.get('modelVersion', model)
        except urllib.error.HTTPError as e:
            text = e.read()
            if e.code == 429:
                delay, per_day = quota_wait(text)
                if per_day or (delay or 0) > 600 or attempt == 3:
                    raise QuotaStop(f'HTTP 429 on {model}: per_day={per_day} retryDelay={delay}') from None
                time.sleep(max(delay or 30, 10))
                continue
            if e.code in (500, 503) and attempt < 3:
                time.sleep(20 * (attempt + 1))
                continue
            raise RuntimeError(f'HTTP {e.code} for {path.name}: {text[:300]!r}') from None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('snippets', type=Path)
    p.add_argument('out', type=Path)
    # Free tier: 20 requests/model/day on the flash models, shared by several agents. Coordinator 2026-11-28: use
    # flash-lite, ~3 snippets per source, and judge the excerpt's function words rather than trusting its label.
    p.add_argument('--model', default='gemini-3.5-flash-lite')
    p.add_argument('--limit', type=int, default=0, help='stop after this many requests (0 = no limit)')
    a = p.parse_args()
    sent = 0
    key = (Path.home() / 'gemini-key').read_text().strip()
    done = set()
    if a.out.exists():
        done = {json.loads(line)['snippet'] for line in a.out.read_text().splitlines() if line.strip()}
    with a.out.open('a') as out:
        for path in sorted(a.snippets.glob('*.mp3')):
            if path.name in done:
                continue
            source, offset = path.stem.rsplit('__', 1)
            if a.limit and sent >= a.limit:
                print(f'request limit {a.limit} reached', flush=True)
                break
            sent += 1
            try:
                answer, model = ask(path, a.model, key)
                row = dict(snippet=path.name, source=source, offset_s=int(offset), model=model, **answer)
            except QuotaStop as e:  # not written, so a later run retries this snippet
                print(f'stopping cleanly: {e}', flush=True)
                break
            except Exception as e:  # keep going; the row records the failure
                row = dict(snippet=path.name, source=source, offset_s=int(offset), error=str(e)[:400])
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            print(row['source'], row['offset_s'], row.get('primary_language'), row.get('pam_share'),
                  row.get('tgl_share'), row.get('speech_share'), row.get('content'), (row.get('excerpt') or '')[:90],
                  row.get('error', ''), flush=True)
            time.sleep(2)


if __name__ == '__main__':
    main()
