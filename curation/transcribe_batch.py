"""Hand audio clips to any listener in small batches and store the answers safely. Linux or macOS.

The listener can be any agent, model or person that can hear audio. This file replaces the helper that was tied to one
agent product on one computer. The listening rules are in docs/transcription_guide.md.

  queue  make a work list from a pool's input.jsonl, or from the `clips` Parquet table (that needs pyarrow). From the
         table it leaves out clips that already have a draft or that a transcriber already tried without result
  fetch  get the audio of a work list from the private dataset, for a machine that does not hold the clips (needs
         huggingface_hub, pyarrow and a sign-in that may read the dataset)
  next   print the next clips to listen to (id, audio path, length, expected language); checks each audio SHA-256
  save   read a JSON list of answers on stdin, check every field, append them to the results file
  check  compare results with the work list: missing, unknown, repeated and invalid rows
  compare  how close the answers are to existing drafts (needs pyarrow); prints numbers, never text

  python3 -m curation.transcribe_batch queue --clips clips.parquet --audio-root "$OUTPUTS" --language pam --per-source 7 --output q.jsonl
  python3 -m curation.transcribe_batch next  --queue q.jsonl --results r.jsonl --audio-root "$OUTPUTS" -n 5
  python3 -m curation.transcribe_batch save  --queue q.jsonl --results r.jsonl --model MODEL --source NAME < answers.json
  python3 -m curation.transcribe_batch check --queue q.jsonl --results r.jsonl
  python3 -m curation.transcribe_batch compare --results r.jsonl --drafts drafts.parquet

Give each listener its own queue and results file: `next` reserves nothing, and `save` keeps only the first answer for a
clip in one results file.
Results are drafts. Nothing here marks a transcript as verified. Keep queues and results out of git.
"""
import argparse
import difflib
import fcntl
import hashlib
import json
import os
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .gemini_transcribe import validate_lid


def iter_jsonl(path):
    if not Path(path).is_file():
        raise SystemExit(f'no such file: {path}')
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    raise SystemExit(f'{path}: line {n} is damaged (a save was cut off?). Remove that line, then go on.') from None


def read_queue(path):
    rows = list(iter_jsonl(path))
    if not rows:
        raise SystemExit(f'the work list is empty: {path}')
    return rows


def read_results(path):
    return list(iter_jsonl(path)) if Path(path).exists() else []


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def audio_file(row, root):
    p = Path(row['audio_path'])
    return p if p.is_absolute() else Path(root or '.') / p


def make_queue(clips, language, limit=0, min_seconds=1.0, sources=(), per_source=0, drafted=False, on_hub=False):
    """Return (rows, counts of what was left out). The first clips in file order are taken."""
    if str(clips).endswith('.parquet'):
        import pyarrow.parquet as pq
        if not Path(clips).is_file():
            raise SystemExit(f'no such file: {clips}')
        rows = iter(pq.read_table(clips).to_pylist())
    else:
        if drafted or on_hub:
            raise SystemExit('--drafted and --on-hub need the clips table')
        rows = iter_jsonl(clips)
    out, left, taken = [], Counter(), Counter()
    for r in rows:
        if r['language'] != language:
            left['other_language'] += 1
        elif sources and r['source_id'] not in sources:
            left['other_source'] += 1
        elif on_hub and r['in_local_publish_folder']:
            left['audio_not_in_this_dataset'] += 1
        elif 'has_draft' in r and bool(r['has_draft']) != drafted:
            left['has_no_draft' if drafted else 'already_drafted'] += 1
        elif r.get('attempted') and not drafted:
            left['tried_without_result'] += 1
        elif r['duration'] < min_seconds:
            left['too_short'] += 1
        elif (per_source and taken[r['source_id']] >= per_source) or (limit and len(out) >= limit):
            left['over_the_limit'] += 1
        else:
            taken[r['source_id']] += 1
            out.append({'id': r.get('clip_id') or r['id'], 'audio_path': r['audio_path'],
                        'audio_sha256': r['audio_sha256'], 'duration': r['duration'], 'language': r['language'],
                        'source_id': r['source_id']})
    return out, dict(left)


def fetch(queue, root, repo):
    """Write the missing audio files of a work list under root, from the dataset's audio/<lang>/ shards; every hash is checked."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    base, want = Path(root).resolve(), {}
    for r in queue:
        target = (base / r['audio_path']).resolve()
        if base not in target.parents:
            raise SystemExit(f'{r["id"]}: the audio path leads outside --audio-root')
        if not target.is_file():
            want.setdefault(r['audio_sha256'], []).append(target)
    total, fs = len(want), HfFileSystem()
    shards = sorted(p for lang in {r['language'] for r in queue} for p in fs.glob(f'datasets/{repo}/audio/{lang}/*.parquet'))
    if want and not shards:
        raise SystemExit(f'{repo} has no audio for this language')
    for shard in shards:
        if not want:
            break
        with fs.open(shard) as f:
            table = pq.ParquetFile(f)
            start = 0
            ids = table.read(columns=['audio_sha256'])['audio_sha256'].to_pylist()
            for group in range(table.num_row_groups):
                size = table.metadata.row_group(group).num_rows
                if want.keys() & set(ids[start:start + size]):
                    for r in table.read_row_group(group, columns=['audio_sha256', 'audio']).to_pylist():
                        if r['audio_sha256'] not in want:
                            continue
                        if hashlib.sha256(r['audio']['bytes']).hexdigest() != r['audio_sha256']:
                            raise SystemExit(f'{shard}: audio that does not match its SHA-256')
                        for target in want.pop(r['audio_sha256']):
                            target.parent.mkdir(parents=True, exist_ok=True)
                            part = target.with_name(target.name + '.part')
                            part.write_bytes(r['audio']['bytes'])
                            part.replace(target)
                start += size
    return {'ok': not want, 'fetched': total - len(want), 'not_in_the_dataset': len(want)}


def next_batch(queue, results, root, n):
    done = {r['id'] for r in results}
    todo = [r for r in queue if r['id'] not in done]
    batch = []
    for r in todo[:n]:
        f = audio_file(r, root)
        if not f.is_file():
            raise SystemExit(f'no audio file {f} (wrong --audio-root, or fetch it first)')
        if file_sha(f) != r['audio_sha256']:
            raise ValueError(f'{r["id"]}: the audio file does not match its SHA-256')
        batch.append({'id': r['id'], 'audio_path': str(f), 'duration': r['duration'], 'expected_language': r['language']})
    return {'remaining': len(todo), 'batch': batch}


def make_record(item, row, model, source):
    text = ' '.join((item.get('hypothesis') or '').split())
    english = ' '.join((item.get('translation_en') or '').split())
    lid = dict(item.get('lid') or {})
    if not text:
        english = ''
        lid.update(primary_language='none', languages_spoken=[], code_switched=False, matches_expected=False)
        if lid.get('audio_type') == 'speech':
            lid['audio_type'] = 'no_speech'
    elif not english:
        raise ValueError(f'{row["id"]}: a transcript needs an English translation (translation_en)')
    lid = validate_lid(lid, row['language'], has_speech=bool(text))
    lid['audio_sha256'] = row['audio_sha256']
    return {'id': row['id'], 'audio_sha256': row['audio_sha256'], 'hypothesis': text,
            'source_sentence_sha256': hashlib.sha256(text.encode()).hexdigest(), 'translation_en': english, 'lid': lid,
            'model_version': model, 'source': source, 'created_at': datetime.now(timezone.utc).isoformat()}


def save(items, queue_path, results_path, model, source):
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise SystemExit('the answers must be a JSON list: [{"id": ...}, ...]')
    rows = {r['id']: r for r in read_queue(queue_path)}
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(f'{results_path}.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        done = {r['id'] for r in read_results(results_path)}
        records = []  # check the whole batch before writing any of it
        for item in items:
            if item.get('id') not in rows:
                raise ValueError(f'unknown clip id {item.get("id")}')
            if item['id'] not in done:
                records.append(make_record(item, rows[item['id']], model, source))
                done.add(item['id'])
        with results_path.open('a', encoding='utf-8') as f:
            f.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
            f.flush()
            os.fsync(f.fileno())
    return {'saved': len(records), 'skipped_already_done': len(items) - len(records), 'done': len(done), 'queue': len(rows)}


def check(queue, results):
    rows = {r['id']: r for r in queue}
    seen, invalid, repeated, unknown = set(), [], 0, 0
    for r in results:
        repeated += r['id'] in seen
        seen.add(r['id'])
        row = rows.get(r['id'])
        if row is None:
            unknown += 1
            continue
        try:
            if r['audio_sha256'] != row['audio_sha256']:
                raise ValueError('audio SHA-256 differs')
            if r['source_sentence_sha256'] != hashlib.sha256(r['hypothesis'].encode()).hexdigest():
                raise ValueError('text changed after it was saved')
            validate_lid(r['lid'], row['language'], has_speech=bool(r['hypothesis']))
        except (KeyError, ValueError) as exc:
            invalid.append(f'{r["id"][:12]}: {exc}')
    ok = not (unknown or repeated or invalid) and seen >= set(rows)
    return {'ok': ok, 'queue': len(rows), 'answered': len(seen & set(rows)), 'missing': len(set(rows) - seen),
            'unknown': unknown, 'repeated': repeated, 'invalid': invalid,
            'no_speech': sum(not r.get('hypothesis') for r in results),
            'expected_language': sum(bool((r.get('lid') or {}).get('matches_expected')) for r in results)}


def compare(results, drafts, min_median=0.5):
    """Median character similarity (0 to 1) between the answers and the drafts of the same audio, per transcriber.

    ok is true when the answers are close enough to at least one transcriber that drafted five or more of the clips.
    """
    import pyarrow.parquet as pq
    mine = {r['audio_sha256']: r['hypothesis'].lower() for r in results}
    scores = {}
    for d in pq.read_table(drafts, columns=['audio_sha256', 'transcriber', 'transcript', 'counts_as_draft']).to_pylist():
        if d['counts_as_draft'] and d['audio_sha256'] in mine:
            ratio = difflib.SequenceMatcher(None, mine[d['audio_sha256']], d['transcript'].lower(), autojunk=False).ratio()
            per_clip = scores.setdefault(d['transcriber'], {})  # several versions of one clip count once, the closest
            per_clip[d['audio_sha256']] = max(ratio, per_clip.get(d['audio_sha256'], 0))
    scores = {k: list(v.values()) for k, v in scores.items()}
    best = max((statistics.median(v) for v in scores.values() if len(v) >= 5), default=0)
    return {'ok': best >= min_median, 'best_median': round(best, 2), 'answers': len(mine), 'per_transcriber': {k: {'compared': len(v), 'median': round(statistics.median(v), 2),
                                                          'lowest': round(min(v), 2)} for k, v in scores.items()}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('queue')
    c.add_argument('--clips', required=True, help='pool input.jsonl or clips Parquet table')
    c.add_argument('--language', required=True)
    c.add_argument('--output', required=True)
    c.add_argument('--audio-root')
    c.add_argument('--limit', type=int, default=0)
    c.add_argument('--min-seconds', type=float, default=1.0)
    c.add_argument('--source', action='append', help='only this source_id; repeatable')
    c.add_argument('--per-source', type=int, default=0, help='at most this many clips from each source')
    c.add_argument('--drafted', action='store_true', help='only clips that have a draft: for the hearing test')
    c.add_argument('--on-hub', action='store_true', help='only clips whose audio belongs in the private dataset, for fetch')
    for name in ('next', 'save', 'check'):
        c = sub.add_parser(name)
        c.add_argument('--queue', required=True)
        c.add_argument('--results', required=True)
        if name == 'next':
            c.add_argument('--audio-root')
            c.add_argument('-n', type=int, default=5)
        if name == 'save':
            c.add_argument('--model', required=True, help='the exact model or person that listened')
            c.add_argument('--source', required=True, help='short name of the tool or run')
    c = sub.add_parser('fetch')
    c.add_argument('--queue', required=True)
    c.add_argument('--audio-root', required=True)
    c.add_argument('--dataset', default='sapinsapin/chika-drafts')
    c = sub.add_parser('compare')
    c.add_argument('--min-median', type=float, default=0.5)
    c.add_argument('--results', required=True)
    c.add_argument('--drafts', required=True, help='drafts Parquet table of the language')
    a = p.parse_args(argv)
    if a.command == 'queue':
        if Path(a.output).exists():
            raise SystemExit('output exists; work lists are immutable, use a new name')
        rows, left = make_queue(a.clips, a.language, a.limit, a.min_seconds, set(a.source or []), a.per_source, a.drafted, a.on_hub)
        if not rows:
            raise SystemExit(f'no clip matches (language code? source?). Left out: {left}')
        missing = sum(not audio_file(r, a.audio_root).is_file() for r in rows)
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        out = {'clips': len(rows), 'hours': round(sum(r['duration'] for r in rows) / 3600, 3), 'audio_files_missing': missing,
               'sources': len({r['source_id'] for r in rows}), 'left_out': left, 'ok': missing == 0}
    elif a.command == 'fetch':
        out = fetch(read_queue(a.queue), a.audio_root, a.dataset)
    elif a.command == 'next':
        out = next_batch(read_queue(a.queue), read_results(a.results), a.audio_root, a.n)
    elif a.command == 'save':
        out = save(json.load(sys.stdin), a.queue, a.results, a.model, a.source)
    elif a.command == 'check':
        out = check(read_queue(a.queue), read_results(a.results))
    else:
        out = compare(list(iter_jsonl(a.results)), a.drafts, a.min_median)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out.get('ok', True) else 1


if __name__ == '__main__':
    sys.exit(main())
