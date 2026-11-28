"""Audio LID and speech-share check of radio test snippets (Mac). One Gemini request per station (its snippets together).

GEMINI_API_KEY="$(cat ~/gemini-key)" python3 radio_lid.py --snippets DIR --output radio_lid.json [--model gemini-3.5-flash]
Resumable: stations already in the output are skipped. Sequential (one request in flight).
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemini_api import ApiError, audio_part, generate, response_text

CODES = ['ilo', 'fil', 'eng', 'pag', 'ibg', 'pam', 'ceb', 'hil', 'bcl', 'other', 'none']
SCHEMA = {'type': 'ARRAY', 'items': {'type': 'OBJECT', 'properties': {
    'snippet': {'type': 'INTEGER'},
    'primary_language': {'type': 'STRING', 'enum': CODES},
    'languages_spoken': {'type': 'ARRAY', 'items': {'type': 'STRING', 'enum': CODES}},
    'ilocano_share_of_speech_pct': {'type': 'INTEGER'},
    'speech_pct': {'type': 'INTEGER'}, 'music_or_singing_pct': {'type': 'INTEGER'}, 'ads_or_jingles_pct': {'type': 'INTEGER'},
    'content': {'type': 'STRING', 'enum': ['news', 'talk_or_commentary', 'call_in', 'religious', 'drama', 'music', 'ads',
                                           'silence_or_noise', 'other']},
    'national_network_relay': {'type': 'BOOLEAN'},
    'station_cues': {'type': 'STRING'},
    'transcript_excerpt': {'type': 'STRING'},
    'confidence': {'type': 'STRING', 'enum': ['high', 'medium', 'low']}},
    'required': ['snippet', 'primary_language', 'languages_spoken', 'ilocano_share_of_speech_pct', 'speech_pct',
                 'music_or_singing_pct', 'ads_or_jingles_pct', 'content', 'national_network_relay', 'station_cues',
                 'transcript_excerpt', 'confidence']}}
PROMPT = (
    'These are {n} separate 30-second snippets from one Philippine radio station (candidate: {station}), recorded '
    'live on 2026-11-28 in the evening, Philippine time. The audio parts are given in order as snippet 0..{last}. For EACH snippet '
    'independently, return one JSON object (so the array has exactly {n} items) with: the dominant spoken language '
    '(ilo=Ilocano/Iloko, fil=Tagalog/Filipino, eng=English, pag=Pangasinan, ibg=Ibanag, pam=Kapampangan, other, none '
    'if no speech); every language actually spoken; the share of the speech that is Ilocano (0-100); the share of '
    'the 30 s that is speech, music or singing, and ads or jingles (each 0-100, roughly summing to 100); the content '
    'type; whether it sounds like a national Manila network relay rather than local programming; any station name, '
    'frequency or place mentioned; the first 25 or so words spoken, verbatim in the original language (empty if none); '
    'and your confidence. Judge only from the audio. Do not guess the language from the station name.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--snippets', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', default='gemini-3.5-flash')
    p.add_argument('--min-interval', type=float, default=5)
    a = p.parse_args()
    index = json.loads((a.snippets / 'index.json').read_text())
    out = json.loads(a.output.read_text()) if a.output.exists() else {}
    last = 0.0
    for row in index:
        sid = f"{row['station']}__{row['stamp']}"
        if sid in out or not row['snippets']:
            continue
        files = [a.snippets / s['file'] for s in row['snippets']]
        parts = []
        for k, f in enumerate(files):
            parts += [{'text': f'Snippet {k}:'}, audio_part(f)]
        parts.append({'text': PROMPT.format(n=len(files), last=len(files) - 1, station=row['station'])})
        for attempt in range(6):
            time.sleep(max(0, a.min_interval - (time.monotonic() - last)))
            last = time.monotonic()
            try:
                resp = generate(a.model, parts, schema=SCHEMA)
                text, finish = response_text(resp)
                res = json.loads(text)
                break
            except ApiError as e:
                print(json.dumps({'station': sid, 'error': e.code, 'msg': e.message[:160], 'quota': e.quota}), flush=True)
                if e.code in (0, 429, 500, 503) and attempt < 5:
                    time.sleep(e.retry_after or 30 * (attempt + 1)); continue
                raise
        out[sid] = {'station': row['station'], 'stamp': row['stamp'], 'model': resp.get('modelVersion', a.model),
                    'snippets': row['snippets'], 'results': res, 'usage': resp.get('usageMetadata'),
                    'elapsed_s': resp.get('_elapsed_s'), 'finish_reason': finish}
        tmp = a.output.with_suffix('.tmp'); tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False)); tmp.replace(a.output)
        print(json.dumps({'station': sid, 'n': len(res), 'langs': [r['primary_language'] for r in res],
                          'speech': [r['speech_pct'] for r in res], 'elapsed_s': resp.get('_elapsed_s')}), flush=True)


if __name__ == '__main__':
    main()
