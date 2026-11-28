"""Minimal Gemini generateContent client for the Ilocano agent: standard library, key from $GEMINI_API_KEY only.

The key is never printed, logged or written. HTTP errors are returned as structured, key-free records so callers
can back off on 429/5xx. Quota details from 429 bodies (quotaId, quotaValue, retryDelay) are kept for measurement.
"""
import base64, json, os, re, time, urllib.error, urllib.request
from pathlib import Path

MIME = {'.flac': 'audio/flac', '.wav': 'audio/wav', '.mp3': 'audio/mp3', '.ogg': 'audio/ogg', '.opus': 'audio/ogg'}
URL = 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'


class ApiError(Exception):
    def __init__(self, code, message, quota=None, retry_after=None):
        super().__init__(f'HTTP {code}: {message[:200]}')
        self.code, self.message, self.quota, self.retry_after = code, message, quota or [], retry_after


def key():
    k = os.environ.get('GEMINI_API_KEY', '').strip()
    if not k:
        raise SystemExit('GEMINI_API_KEY is not set (read it from ~/gemini-key inside the launching command)')
    return k


def audio_part(path):
    path = Path(path)
    return {'inline_data': {'mime_type': MIME[path.suffix.lower()], 'data': base64.b64encode(path.read_bytes()).decode()}}


def parse_error(code, body):
    try:
        err = json.loads(body).get('error', {})
    except ValueError:
        return ApiError(code, body[:300])
    quota, retry = [], None
    for d in err.get('details', []) or []:
        t = d.get('@type', '')
        if t.endswith('QuotaFailure'):
            for v in d.get('violations', []):
                quota.append({k: v.get(k) for k in ('quotaMetric', 'quotaId', 'quotaValue', 'quotaDimensions')})
        if t.endswith('RetryInfo'):
            m = re.match(r'([\d.]+)s', d.get('retryDelay', ''))
            retry = float(m.group(1)) if m else None
    return ApiError(code, err.get('message', '')[:500], quota, retry)


def generate(model, parts, *, schema=None, temperature=0, timeout=300, max_output_tokens=None):
    body = {'contents': [{'parts': parts}], 'generationConfig': {'temperature': temperature}}
    if schema is not None:
        body['generationConfig'].update(responseMimeType='application/json', responseSchema=schema)
    if max_output_tokens:
        body['generationConfig']['maxOutputTokens'] = max_output_tokens
    req = urllib.request.Request(URL.format(model=model), data=json.dumps(body).encode(), method='POST',
                                 headers={'x-goog-api-key': key(), 'content-type': 'application/json'})
    t0 = time.monotonic()
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as exc:
        raise parse_error(exc.code, exc.read().decode(errors='replace')) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise ApiError(0, f'transport: {type(exc).__name__}: {str(exc)[:200]}') from None
    resp['_elapsed_s'] = round(time.monotonic() - t0, 2)
    return resp


def response_text(resp):
    cands = resp.get('candidates') or [{}]
    parts = (cands[0].get('content') or {}).get('parts') or []
    return ''.join(p.get('text', '') for p in parts if not p.get('thought')).strip(), cands[0].get('finishReason')
