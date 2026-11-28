"""Copy of job_scripts/2026-11-28/ilo/pack_chunk.py (claude-ilo; originally claude-ceb), unchanged except examples.

Pack one plan chunk on dwnd: verify each clip FLAC against its audio_sha256, transcode to ogg/opus, write a tar.

  python3 pack_chunk.py --work ~/chika-curation/curation/outputs/remote-pam-gemini-rss-v1 --chunk 0
Idempotent (an existing tar is kept). CPU only, a few ffmpeg processes; run under nice. Writes only into --work/chunks.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

ENCODE = ['-ac', '1', '-ar', '16000', '-c:a', 'libopus', '-b:a', '24k', '-application', 'voip', '-f', 'ogg']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--chunk', type=int, required=True)
    p.add_argument('--jobs', type=int, default=4)
    a = p.parse_args()
    out = a.work / 'chunks' / f'{a.chunk:05d}.tar'
    if out.exists():
        print(out)
        return
    plan = json.loads((a.work / 'plan.json').read_text())
    want = set(plan['chunks'][a.chunk])
    rows = {}
    with open(plan['pool']) as f:
        for line in f:
            i = line.find('"id": "')
            if i < 0:
                continue
            rid = line[i + 7:i + 71]
            if rid in want:
                r = json.loads(line)
                rows[r['id']] = r
    missing = want - rows.keys()
    if missing:
        raise SystemExit(f'{len(missing)} plan ids missing from pool')
    tmpdir = Path(tempfile.mkdtemp(prefix=f'pack-{a.chunk:05d}-', dir=a.work))

    def one(rid):
        r = rows[rid]
        if sha(r['audio_path']) != r['audio_sha256']:
            raise ValueError(f'audio_sha256 mismatch for {rid}')
        dst = tmpdir / f'{rid}.opus'
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', r['audio_path'], *ENCODE, str(dst)],
                       check=True, timeout=120)
        return rid, sha(dst)

    with ThreadPoolExecutor(a.jobs) as ex:
        hashes = dict(ex.map(one, plan['chunks'][a.chunk]))
    out.parent.mkdir(exist_ok=True)
    part = out.with_suffix('.part')
    with tarfile.open(part, 'w') as t:
        for rid in plan['chunks'][a.chunk]:
            t.add(tmpdir / f'{rid}.opus', arcname=f'{rid}.opus')
        info = json.dumps({'chunk': a.chunk, 'encode': ENCODE, 'opus_sha256': hashes,
                           'flac_sha256': {rid: rows[rid]['audio_sha256'] for rid in hashes}}).encode()
        ti = tarfile.TarInfo('pack.json')
        ti.size = len(info)
        t.addfile(ti, io.BytesIO(info))
    part.replace(out)
    for f in tmpdir.iterdir():
        f.unlink()
    tmpdir.rmdir()
    print(out)


if __name__ == '__main__':
    main()
