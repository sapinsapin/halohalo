"""Upload the draft tables (and, if it fits, audio) to a PRIVATE Hugging Face dataset, and prove each upload.

Before every upload it asks the Hub again whether the dataset is private, and stops if it is not. It never changes a
dataset's visibility, never deletes, and refuses to replace a file unless --replace is given. After every upload it
compares the SHA-256 the Hub reports with the local file.

  P="python curation/job_scripts/2026-12-30/drafts/publish_private.py --repo ORG/NAME --token-file FILE"
  $P create                                   make the dataset, private; fails if it already exists
  $P look                                     visibility, files and sizes
  $P tables --dir WORK/hf PAUSE               README.md, stats.json, drafts/ and clips/
  $P audio  --dir WORK/hf --outputs OUTPUTS --language pam --max-gib 15 --scratch WORK/scratch PAUSE

`audio` packs clips into Parquet shards of about 450 MB, checks every clip's SHA-256 while reading it, uploads a shard and
deletes the local copy, so it needs about 1 GB of free disk. Keep --scratch: checked.jsonl there says which shards were compared
with the Hub, and those are skipped when it is run again. A shard on the Hub without such a line is built again and compared. The shard name
carries a hash of the whole clip list; if the list has changed since the first run, it stops instead of mixing two sets.

PAUSE is --pause-log FILE and/or --pause-lock FILE: `tables` and `audio` upload only while no timed run is on (see quiet.py).
When one begins, the upload in progress is ended within seconds and started again afterwards. On a machine without timed runs
use --no-pause. The upload also ends when the process that watches over it ends. After --max-wait-hours of waiting the
job stops without uploading; start the same command again.
Buying storage is the owner's decision: --max-gib is a hard stop, checked before the first byte is sent.
"""
import argparse
import hashlib
import json
import os
import re
import signal
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from quiet import guard, tie_to_parent

SHARD = 450 * 2**20


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def must_be_private(api, repo):
    info = api.dataset_info(repo)
    if info.private is not True:
        raise SystemExit(f'STOP: {repo} is not private. Upload nothing more; tell the owner.')
    return info


def remote(api, repo):
    return {f.path: f for f in api.list_repo_tree(repo, repo_type='dataset', recursive=True) if hasattr(f, 'size')}


def same(local, there):
    if there.lfs:
        return there.lfs.sha256 == sha(local)
    data = Path(local).read_bytes()  # small files are plain git blobs
    return there.blob_id == hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def upload(api, repo, pairs, message, replace=False):
    must_be_private(api, repo)
    have = remote(api, repo)
    todo = []
    for local, path in pairs:
        old = have.get(path)
        if old is not None and same(local, old):
            continue
        if old is not None and not replace:
            raise SystemExit(f'STOP: {path} is already there with other content. Use --replace if that is intended.')
        todo.append((local, path))
    if not todo:
        return print('nothing new to upload')
    c = api.create_commit(repo, [CommitOperationAdd(p, str(l)) for l, p in todo], repo_type='dataset', commit_message=message)
    have = remote(api, repo)
    for local, path in todo:
        if not same(local, have[path]):
            raise SystemExit(f'STOP: {path} on the Hub differs from the local file')
    after = must_be_private(api, repo)
    print(json.dumps({'uploaded': [p for _, p in todo], 'commit': c.oid, 'private_after': after.private, 'hashes': 'match'}), flush=True)


def audio(api, a):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = pq.read_table(f'{a.dir}/clips/{a.language}/train.parquet').to_pylist()
    seen, clips = set(), []
    for r in rows:
        if r['audio_sha256'] not in seen and not r['in_local_publish_folder']:
            seen.add(r['audio_sha256'])
            clips.append(r)
    total = sum(r['audio_bytes'] for r in clips)
    print(json.dumps({'language': a.language, 'clips': len(clips), 'hours': round(sum(r['duration'] for r in clips) / 3600, 1),
                      'gib': round(total / 2**30, 2)}), flush=True)
    if total > a.max_gib * 2**30:
        raise SystemExit(f'STOP: more than --max-gib {a.max_gib}')
    shards, cur, size = [], [], 0
    for r in clips:
        cur.append(r)
        size += r['audio_bytes']
        if size >= SHARD:
            shards.append(cur)
            cur, size = [], 0
    if cur:
        shards.append(cur)
    schema = pa.schema([('clip_id', pa.string()), ('audio_sha256', pa.string()), ('language', pa.string()),
                        ('source_id', pa.string()), ('duration', pa.float64()),
                        ('audio', pa.struct([('bytes', pa.binary()), ('path', pa.string())]))],
                       metadata={b'huggingface': json.dumps({'info': {'features': {
                           'clip_id': {'dtype': 'string', '_type': 'Value'}, 'audio_sha256': {'dtype': 'string', '_type': 'Value'},
                           'language': {'dtype': 'string', '_type': 'Value'}, 'source_id': {'dtype': 'string', '_type': 'Value'},
                           'duration': {'dtype': 'float64', '_type': 'Value'},
                           'audio': {'sampling_rate': 16000, '_type': 'Audio'}}}}).encode()})
    os.makedirs(a.scratch, exist_ok=True)
    must_be_private(api, a.repo)
    have = remote(api, a.repo)
    batch = hashlib.sha256('\n'.join(r['audio_sha256'] for r in clips).encode()).hexdigest()[:10]
    names = [f'audio/{a.language}/train-{batch}-{i:05d}-of-{len(shards):05d}.parquet' for i in range(len(shards))]
    if any(p.startswith(f'audio/{a.language}/') and p not in names for p in have):
        raise SystemExit(f'STOP: audio/{a.language}/ holds shards of another clip list')
    checked = Path(a.scratch, 'checked.jsonl')  # shards whose hash on the Hub was compared with a local file
    known = {}
    if checked.is_file():
        known = {(r['repo'], r['name']): r['sha256'] for r in map(json.loads, checked.read_text().splitlines())}
    unchecked = []
    for i, (name, group) in enumerate(zip(names, shards)):
        there = have.get(name)
        if there is not None and (a.repo, name) in known:
            if not there.lfs or there.lfs.sha256 != known[a.repo, name]:
                raise SystemExit(f'STOP: {name} on the Hub is no longer the file that was checked')
            continue
        # A shard that is there without a record (an upload that was cut off after its commit) is built again and compared.
        out = []
        for r in group:
            data = Path(a.outputs, r['audio_path']).read_bytes()
            if hashlib.sha256(data).hexdigest() != r['audio_sha256']:
                raise SystemExit(f'STOP: {r["clip_id"]} does not match its SHA-256')
            out.append({**{k: r[k] for k in ('clip_id', 'audio_sha256', 'language', 'source_id', 'duration')},
                        'audio': {'bytes': data, 'path': f'{r["clip_id"]}.flac'}})
        local = Path(a.scratch, name.replace('/', '-'))
        pq.write_table(pa.Table.from_pylist(out, schema), local, compression='none', row_group_size=500)
        del out
        if there is None:
            upload(api, a.repo, [(local, name)], f'{a.language} audio {i + 1}/{len(shards)}')
        elif same(local, there):
            print('already there, hash checked:', name, flush=True)
        else:  # other content, or written by another version of pyarrow
            print('present, not checked:', name, 'is not the file that is built here now', flush=True)
            unchecked.append(name)
            local.unlink()
            continue
        with open(checked, 'a') as f:
            f.write(json.dumps({'repo': a.repo, 'name': name, 'sha256': sha(local)}) + '\n')
        local.unlink()
    must_be_private(api, a.repo)
    if unchecked:
        raise SystemExit(f'STOP: not done, {len(unchecked)} of {len(shards)} shards could not be checked')
    print('AUDIO-DONE', a.language, len(shards), 'shards', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo', required=True)
    p.add_argument('--token-file', required=True)
    p.add_argument('command', choices=['create', 'look', 'tables', 'audio'])
    p.add_argument('--dir')
    p.add_argument('--outputs')
    p.add_argument('--language')
    p.add_argument('--max-gib', type=float, default=0)
    p.add_argument('--scratch')
    p.add_argument('--pause-log')
    p.add_argument('--pause-lock')
    p.add_argument('--max-wait-hours', type=float, default=6)
    p.add_argument('--no-pause', action='store_true', help='upload without watching for timed runs')
    p.add_argument('--replace', action='store_true')
    a = p.parse_args()
    if a.command in ('tables', 'audio'):
        if bool(a.pause_log or a.pause_lock) == a.no_pause:
            raise SystemExit('STOP: give --pause-log and/or --pause-lock, or --no-pause on a machine without timed runs')
        if os.environ.get('UPLOAD_GUARD_PID') == str(os.getppid()):  # started by the guard below, a moment ago
            tie_to_parent(os.getppid())
        elif not a.no_pause:
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
            return guard([sys.executable, *sys.argv], a.pause_log, a.pause_lock, a.max_wait_hours,
                         env={**os.environ, 'UPLOAD_GUARD_PID': str(os.getpid())})
    found = re.search(r'hf_\w{20,}', Path(a.token_file).expanduser().read_text())
    if not found:
        raise SystemExit('no Hugging Face token in that file')
    api = HfApi(token=found.group(0))
    if a.command == 'create':
        api.create_repo(a.repo, repo_type='dataset', private=True, exist_ok=False)
        print('created; private =', must_be_private(api, a.repo).private)
    elif a.command == 'look':
        info = api.dataset_info(a.repo)
        files = remote(api, a.repo)
        print(json.dumps({'private': info.private, 'gated': info.gated, 'revision': info.sha, 'files': len(files),
                          'gib': round(sum(f.size for f in files.values()) / 2**30, 3)}))
        for f in files.values():
            if a.dir != 'summary':
                print(f'{f.size:>12} {f.path}')
    elif a.command == 'tables':
        root = Path(a.dir)
        files = [f for f in [root / 'README.md', root / 'stats.json', *sorted(root.glob('drafts/*/*.parquet')),
                             *sorted(root.glob('clips/*/*.parquet'))] if f.is_file()]
        upload(api, a.repo, [(f, f.relative_to(root).as_posix()) for f in files], 'Draft tables', a.replace)
    else:
        audio(api, a)


if __name__ == '__main__':
    sys.exit(main())
