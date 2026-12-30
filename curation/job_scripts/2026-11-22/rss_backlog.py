"""Restore backed-up RSS audio on dwnd, then prepare, VAD, PCM-audit and freeze it. CPU only; resumable; new directories only."""
import json, math, os, shutil, sqlite3, subprocess, sys, time
from pathlib import Path
BASE = Path.home() / 'chika-curation'; OUT = BASE / 'curation/outputs'
JOB = OUT / 'rss-backlog-2026-11-22'
sys.path.insert(0, str(BASE))
from curation.schema import digest, load_manifest
from curation.audit_vad import audit
CPU = str(BASE / '.venv-compute/bin/python'); HUB = str(BASE / '.venv-publish/bin/python')
FREEZE = str(OUT / 'mac-pending-2026-11-19/freeze_pool.py')
lang = sys.argv[1]
ENV = dict(os.environ, PYTHONPATH=str(BASE), OMP_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='',
           HF_TOKEN_PATH=str(Path.home() / '.config/hf/speech-collector'), HF_HOME=str(JOB / 'hf-cache'))
status = JOB / f'status-{lang}.json'
def mark(stage, **kw):
    d = json.loads(status.read_text()) if status.exists() else {}
    d.update(stage=stage, pid=os.getpid(), updated_at=time.time(), **kw)
    t = status.with_suffix('.tmp'); t.write_text(json.dumps(d, indent=1)); t.replace(status)
    print(lang, stage, kw, flush=True)
def floors():
    mem = int(subprocess.check_output("free -g | awk '/Mem:/{print $7}'", shell=True))
    disk = shutil.disk_usage(OUT).free / 2**30
    if mem < 45 or disk < 200: raise RuntimeError(f'floor: mem={mem} disk={disk:.0f}')
def run(*c): subprocess.run(['nice', '-n', '15', *map(str, c)], check=True, env=ENV, cwd=BASE)
try:
    floors()
    root = OUT / f'restored-{lang}-rss-v1'; proc = OUT / f'remote-{lang}-processing-rss-v1'
    target = OUT / f'remote-{lang}-asr-rss-v1'
    if not (root / 'state.sqlite').exists():
        mark('restore')
        for k in range(5):
            try:
                run(HUB, '-m', 'curation.restore', '--receipt', JOB / f'receipts/{lang}.json', '--root', root,
                    '--max-files', 100000, '--max-bytes', 0, '--min-free-gib', 200); break
            except subprocess.CalledProcessError:
                if k == 4: raise
                time.sleep(120)
    skip = json.loads((JOB / 'already_prepared_ids.json').read_text()).get(lang, [])
    db = sqlite3.connect(root / 'state.sqlite')
    for i in skip: db.execute("UPDATE items SET status='previously_prepared' WHERE id=? AND status='downloaded'", (i,))
    db.commit()
    n, h = db.execute("SELECT count(*),sum(duration)/3600 FROM items WHERE status='downloaded'").fetchone(); db.close()
    mark('prepare', recordings=n, raw_hours=round(h, 2), skipped=len(skip))
    proc.mkdir(exist_ok=True)
    run(CPU, '-m', 'curation.prepare', '--rss-root', root, '--output', proc / 'prepared',
        '--max-recordings', n, '--window-seconds', 27, '--min-free-gib', 200)
    man = proc / 'prepared/manifest.jsonl'; rows = load_manifest(man)
    for r in rows:
        if digest(r['audio_path']) != r['audio_sha256']: raise ValueError('hash ' + r['id'])
    floors(); mark('vad', windows=len(rows))
    run(CPU, '-m', 'curation.vad', '--manifest', man, '--output', proc / 'vad', '--max-rows', len(rows),
        '--max-minutes', math.ceil(sum(r['duration'] for r in rows) / 60) + 1)
    mark('audit'); rep = audit(man, proc / 'vad/manifest.jsonl')
    (proc / 'pcm-audit.json').write_text(json.dumps(rep, indent=2))
    mark('freeze'); run(CPU, FREEZE, '--lang', lang, '--pool', proc / 'vad/manifest.jsonl', '--output', target)
    s = json.loads((target / 'selection.json').read_text())
    mark('complete', selected_rows=s['selected_rows'], selected_hours=s['selected_hours'])
except Exception as e:
    mark('failed', error=repr(e)[:400]); raise
