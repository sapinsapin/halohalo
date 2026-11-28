"""Spot-check Gemini Ilocano transcription before scaling (Mac): same clips through several request modes.

GEMINI_API_KEY is not used; the key is read by gemini_ilo.read_key() from ~/gemini-key (never printed).
  python3 spot_check.py --work MAC_WORK --chunk 0 --n 20 --out SPOT_DIR
Modes: lite-batch (all n clips in one flash-lite request), lite-single (one clip per request), lite-b<N> (N clips per
flash-lite request), ref-batch (all n clips in one request to --ref-model). Writes SPOT_DIR/<mode>.jsonl and SPOT_DIR/compare.json (pairwise character error rates).
"""
import argparse, json, sys, tarfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gemini_ilo as g


def cer(a, b):
    a, b = ' '.join(a.lower().split()), ' '.join(b.lower().split())
    if not a and not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(1, len(b))


def run_mode(name, client, clips, out, per_request):
    path = out / f'{name}.jsonl'
    if path.exists():
        return {json.loads(l)['id']: json.loads(l) for l in path.read_text().splitlines() if l.strip()}
    res, meta = {}, []
    groups = [clips[k:k + per_request] for k in range(0, len(clips), per_request)]
    for grp in groups:
        for attempt in range(5):
            try:
                recs, resp = g.transcribe_batch(client, grp)
                break
            except g.QuotaError as e:
                print(name, '429', e.quota_ids, getattr(e, 'quota_values', []), flush=True)
                if any('PerDay' in q for q in e.quota_ids):
                    raise
                time.sleep(e.retry_s + 5)
            except Exception as e:
                print(name, 'error', str(e)[:200], flush=True)
                time.sleep(30)
        else:
            raise RuntimeError(f'{name}: group failed')
        meta.append(dict(n=len(grp), elapsed_s=resp.get('_elapsed_s'), usage=resp.get('usageMetadata'),
                         model=resp.get('modelVersion')))
        bad = g.suspect_merge(recs) if len(grp) > 1 else []
        meta[-1]['suspect_merge'] = bad
        for r in recs:
            res[r['id']] = dict(r, suspect_batch=bool(bad))
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in res.values()))
    (out / f'{name}.meta.json').write_text(json.dumps(meta, indent=1))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--chunk', type=int, default=0)
    p.add_argument('--n', type=int, default=20)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lite-model', default='gemini-3.5-flash-lite')
    p.add_argument('--ref-model', default='gemini-3.8-flash')
    p.add_argument('--modes', default='lite-batch,lite-single,ref-batch')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((a.work / 'plan.json').read_text())
    g.DURATIONS.update(plan['durations'])
    ids = plan['chunks'][a.chunk][:a.n]
    tar = a.work / 'chunks' / f'{a.chunk:05d}.tar'
    clipdir = a.out / 'clips'
    clipdir.mkdir(exist_ok=True)
    with tarfile.open(tar) as t:
        for i in ids:
            if not (clipdir / f'{i}.opus').exists():
                t.extract(f'{i}.opus', clipdir)
    clips = [(i, clipdir / f'{i}.opus') for i in ids]
    key = g.read_key()
    modes = a.modes.split(',')
    out = {}
    if 'lite-batch' in modes:
        out['lite-batch'] = run_mode('lite-batch', g.Client(key, a.lite_model, 1, 4.0), clips, a.out, a.n)
    if 'lite-single' in modes:
        out['lite-single'] = run_mode('lite-single', g.Client(key, a.lite_model, 1, 4.0), clips, a.out, 1)
    for m in modes:  # lite-b<N>: flash-lite with N clips per request
        if m.startswith('lite-b') and m[6:].isdigit():
            out[m] = run_mode(m, g.Client(key, a.lite_model, 1, 4.5), clips, a.out, int(m[6:]))
    if 'ref-batch' in modes:
        try:
            out['ref-batch'] = run_mode('ref-batch', g.Client(key, a.ref_model, 1, 4.0, thinking='default'), clips, a.out, a.n)
        except Exception as e:
            print('ref-batch unavailable:', str(e)[:200])
    dur = plan['durations']
    rows = []
    for i in ids:
        row = {'id': i, 'duration': dur[i]}
        for m, res in out.items():
            r = res.get(i)
            row[m] = r and {'t': r['hypothesis'], 'lid': r['lid']['primary_language'], 'en': r['translation_en']}
        rows.append(row)
    names = list(out)
    pairs = {}
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            m1, m2 = names[x], names[y]
            vals = [cer(r[m1]['t'], r[m2]['t']) for r in rows if r.get(m1) and r.get(m2)]
            pairs[f'{m1}~{m2}'] = {'mean_cer': round(sum(vals) / max(1, len(vals)), 3),
                                   'median_cer': round(sorted(vals)[len(vals) // 2], 3) if vals else None, 'n': len(vals)}
    if 'lite-single' in out:
        for m in names:
            if m != 'lite-single':
                good = sum(1 for r in rows if r.get(m) and r.get('lite-single') and cer(r[m]['t'], r['lite-single']['t']) <= 0.5)
                key = f'{m}~lite-single' if f'{m}~lite-single' in pairs else f'lite-single~{m}'
                pairs[key]['aligned_le_0.5cer'] = good
    (a.out / 'compare.json').write_text(json.dumps({'pairs': pairs, 'rows': rows}, indent=1, ensure_ascii=False))
    print(json.dumps(pairs, indent=1))


if __name__ == '__main__':
    main()
