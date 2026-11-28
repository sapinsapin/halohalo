"""Prepare, VAD, PCM-audit and freeze a finished RSS acquisition root on dwnd (CPU only, nice 15, resumable).

Copy of job_scripts/2026-11-22/rss_new.py that runs code from the repo checkout instead of the frozen
~/chika-curation/curation copy. Usage (dwnd):
  ~/chika-curation/.venv-compute/bin/python process_rss.py ilo acquire-ilo-rss-v2 remote-ilo-processing-rss-v2 remote-ilo-asr-rss-v2
Arguments are directory names under ~/chika-curation/curation/outputs. Status: <processing>/status.json.
"""
import json, math, os, shutil, sqlite3, subprocess, sys, time
from pathlib import Path

HOME = Path.home() / 'chika-curation'
REPO = HOME / 'repo'
OUT = HOME / 'curation/outputs'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from curation.schema import digest, load_manifest
from curation.audit_vad import audit

CPU = str(HOME / '.venv-compute/bin/python')
VAD_MODEL = OUT / 'vad-model/silero_vad.onnx'
lang, acq, procname, targetname = sys.argv[1:5]
root, proc, target = OUT / acq, OUT / procname, OUT / targetname
ENV = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
proc.mkdir(exist_ok=True)
status = proc / 'status.json'


def mark(stage, **kw):
    d = json.loads(status.read_text()) if status.exists() else {}
    d.update(stage=stage, pid=os.getpid(), updated_at=time.time(), **kw)
    t = status.with_suffix('.tmp'); t.write_text(json.dumps(d, indent=1)); t.replace(status)
    print(lang, stage, kw, flush=True)


def floors():
    mem = int(subprocess.check_output("free -g | awk '/Mem:/{print $7}'", shell=True))
    disk = shutil.disk_usage(OUT).free / 2**30
    if mem < 45 or disk < 200:
        raise RuntimeError(f'floor: mem={mem} disk={disk:.0f}')


def run(*c):
    subprocess.run(['nice', '-n', '15', *map(str, c)], check=True, env=ENV, cwd=REPO)


try:
    floors()
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    db = sqlite3.connect(f'file:{root / "state.sqlite"}?mode=ro', uri=True)
    n, h = db.execute("SELECT count(*),sum(duration)/3600 FROM items WHERE status='downloaded'").fetchone(); db.close()
    if not n:
        raise RuntimeError('no downloaded recordings')
    mark('prepare', recordings=n, raw_hours=round(h, 2), repo_commit=commit)
    run(CPU, '-m', 'curation.prepare', '--rss-root', root, '--output', proc / 'prepared',
        '--max-recordings', n, '--window-seconds', 27, '--min-free-gib', 200)
    man = proc / 'prepared/manifest.jsonl'; rows = load_manifest(man)
    for r in rows:
        if digest(r['audio_path']) != r['audio_sha256']:
            raise ValueError('hash ' + r['id'])
    floors(); mark('vad', windows=len(rows))
    run(CPU, '-m', 'curation.vad', '--manifest', man, '--output', proc / 'vad', '--model', VAD_MODEL,
        '--max-rows', len(rows), '--max-minutes', math.ceil(sum(r['duration'] for r in rows) / 60) + 1)
    mark('audit'); rep = audit(man, proc / 'vad/manifest.jsonl')
    (proc / 'pcm-audit.json').write_text(json.dumps(rep, indent=2))
    mark('freeze'); run(CPU, HERE / 'freeze_pool.py', '--lang', lang, '--pool', proc / 'vad/manifest.jsonl', '--output', target)
    s = json.loads((target / 'selection.json').read_text())
    mark('complete', selected_rows=s['selected_rows'], selected_hours=s['selected_hours'])
except Exception as e:
    mark('failed', error=repr(e)[:400]); raise
