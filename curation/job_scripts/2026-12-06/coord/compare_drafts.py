"""Agreement between machine drafts of the same clips: trained Whisper runs and the two Gemini lanes.

None of these drafts is a reference, so this reports agreement, not accuracy: for every pair of engines, over the
clips both transcribed (nonempty), the word-sequence and character-sequence similarity (difflib ratio after
lower-casing and stripping punctuation) and a corpus word error rate of the first engine against the second.
The Gemini-lane pair on the same clips is the yardstick: a Whisper run that agrees with each lane about as well as
the lanes agree with each other is as usable a draft as they are. Prints aggregates only (no transcript text).

Usage (dwnd):
  python3 compare_drafts.py --gemini-results ~/chika-curation/curation/outputs/remote-ceb-gemini-rss-v1/mac/results \
      --whisper r3=.../whisper-sample-2026-12-06/ceb-r3 --whisper published=.../ceb-pub [--json OUT.json]
"""
import argparse
import difflib
import glob
import json
import statistics
import unicodedata


def norm(text):
    text = unicodedata.normalize('NFKC', text or '').lower()
    kept = ''.join(c if c.isalnum() or c.isspace() else ' ' for c in text.replace("'", '').replace('’', ''))
    return ' '.join(kept.split())


def edits(a, b):
    """Word-level Levenshtein distance."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def read(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                pass


def load(gemini_results, whisper):
    drafts, meta = {}, {}  # engine -> {id: normalised text}; id -> {'duration', 'lid'}
    for f in sorted(glob.glob(f'{gemini_results}/*.jsonl')):
        for r in read(f):
            lane = 'antigravity' if r.get('source') == 'antigravity-read-file' else 'gemini-api'
            drafts.setdefault(lane, {}).setdefault(r['id'], norm(r.get('hypothesis')))
            lid = (r.get('lid') or {}).get('primary_language')
            if lid:
                meta.setdefault(r['id'], {})['lid'] = lid
    for name, out in whisper:
        for f in sorted(glob.glob(f'{out}/chunks/chunk-*.jsonl')):
            for r in read(f):
                drafts.setdefault(f'whisper-{name}', {})[r['id']] = norm(r.get('sentence'))
                meta.setdefault(r['id'], {})['duration'] = float(r['duration'])
    return drafts, meta


def pair(a, b, ids):
    word, char, err, ref = [], [], 0, 0
    for i in ids:
        wa, wb = a[i].split(), b[i].split()
        word.append(difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio())
        char.append(difflib.SequenceMatcher(None, a[i], b[i], autojunk=False).ratio())
        err += edits(wa, wb)
        ref += len(wb)
    return {'clips': len(ids), 'word_agreement_mean': round(statistics.mean(word), 3),
            'word_agreement_median': round(statistics.median(word), 3),
            'char_agreement_mean': round(statistics.mean(char), 3),
            'char_agreement_median': round(statistics.median(char), 3),
            'wer_first_against_second': round(err / max(ref, 1), 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gemini-results', required=True)
    p.add_argument('--whisper', action='append', default=[], metavar='NAME=DIR')
    p.add_argument('--expected-language', help='also report pairs on clips the Gemini lane labelled as this language')
    p.add_argument('--json')
    a = p.parse_args()
    drafts, meta = load(a.gemini_results, [w.split('=', 1) for w in a.whisper])
    scope = set().union(*(set(v) for k, v in drafts.items() if k.startswith('whisper-'))) if a.whisper else None
    names = sorted(drafts)
    report = {'engines': {}, 'pairs': {}}
    for n in names:
        ids = [i for i in drafts[n] if scope is None or i in scope]
        report['engines'][n] = {'clips': len(ids), 'empty': sum(not drafts[n][i] for i in ids)}
    subsets = {'all': lambda i: True}
    if a.expected_language:
        subsets[f'lid={a.expected_language}'] = lambda i: meta.get(i, {}).get('lid') == a.expected_language
        subsets[f'lid!={a.expected_language}'] = lambda i: meta.get(i, {}).get('lid') not in (None, a.expected_language)
    for x in names:
        for y in names:
            if x >= y:
                continue
            for label, keep in subsets.items():
                ids = sorted(i for i in drafts[x] if i in drafts[y] and drafts[x][i] and drafts[y][i]
                             and (scope is None or i in scope) and keep(i))
                if len(ids) >= 5:
                    report['pairs'][f'{x} vs {y} [{label}]'] = pair(drafts[x], drafts[y], ids)
    for k, v in report['engines'].items():
        print(f"{k:28s} clips {v['clips']:5d}  empty {v['empty']:4d}")
    for k, v in report['pairs'].items():
        print(f"{k:58s} n={v['clips']:4d}  word {v['word_agreement_mean']:.2f}/{v['word_agreement_median']:.2f}  "
              f"char {v['char_agreement_mean']:.2f}/{v['char_agreement_median']:.2f}  wer {v['wer_first_against_second']:.2f}")
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(report, f, indent=2)
            f.write('\n')


if __name__ == '__main__':
    main()
