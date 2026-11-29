"""2026-11-29 copy with --kind archive (acquire_inventory / fetch_archives roots: <root>/<source>/<id>.json) and --wait-file.

  python3 prepare_pipeline.py --kind archive --acq acquire-pam-archive-v1 --canonical canonical-pam-archive-v1 \
      --proc remote-pam-processing-archive-v1 --target remote-pam-asr-archive-v1
  # video: add --wait-file <acq>/DOWNLOAD_DONE to start only when the download runner has finished

Prepare -> hash check -> VAD -> PCM audit -> freeze for a new Kapampangan acquisition root (dwnd, CPU only, nice 15).

Copied from curation/job_scripts/2026-11-28/ceb/prepare_pipeline.py (claude-ceb) with --lang defaulting to pam.

Generalised from curation/job_scripts/2026-11-22/rss_new.py, but runs the shared modules from the repo checkout
(~/chika-curation/repo) instead of the frozen ~/chika-curation/curation copy. Resumable per stage: a finished stage
leaves its output and is skipped on rerun. New directories only.

  # radio: waits until the capture loop has stopped, then imports finished captures
  python3 prepare_pipeline.py --kind radio --acq radio-pam-v1 --canonical canonical-pam-radio-v1 \
      --proc remote-pam-processing-radio-v1 --target remote-pam-asr-radio-v1 --wait-loop
  # rss: an acquire-pam-rss-* collect root
  python3 prepare_pipeline.py --kind rss --acq acquire-pam-rss-v1 --proc remote-pam-processing-rss-v1 \
      --target remote-pam-asr-rss-v1
Directory names are relative to ~/chika-curation/curation/outputs. Status: <proc>/pipeline-status.json.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[4]
OUT = Path('/home/iotim/chika-curation/curation/outputs')
CPU = '/home/iotim/chika-curation/.venv-compute/bin/python'
VAD_MODEL = OUT / 'vad-model/silero_vad.onnx'
FREEZE = Path(__file__).resolve().parents[2] / '2026-11-28/pam/freeze_pool.py'
sys.path.insert(0, str(REPO))
from curation.schema import digest, load_manifest  # noqa: E402
from curation.audit_vad import audit  # noqa: E402

ENV = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=('radio', 'rss', 'archive'), required=True)
    p.add_argument('--acq', required=True)
    p.add_argument('--canonical')
    p.add_argument('--proc', required=True)
    p.add_argument('--target', required=True)
    p.add_argument('--lang', default='pam')
    p.add_argument('--wait-loop', action='store_true', help='radio: wait for loop_status.json stop and no live captures')
    p.add_argument('--wait-file', help='archive: wait until this file (relative to --acq) exists')
    a = p.parse_args()
    acq, proc, target = OUT / a.acq, OUT / a.proc, OUT / a.target
    proc.mkdir(parents=True, exist_ok=True)
    status = proc / 'pipeline-status.json'
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()

    def mark(stage, **kw):
        d = json.loads(status.read_text()) if status.exists() else {}
        d.update(stage=stage, pid=os.getpid(), repo_commit=commit, updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kw)
        tmp = status.with_suffix('.tmp')
        tmp.write_text(json.dumps(d, indent=1))
        tmp.replace(status)
        print(stage, kw, flush=True)

    def floors():
        mem = int(subprocess.check_output("free -g | awk '/Mem:/{print $7}'", shell=True))
        disk = shutil.disk_usage(OUT).free / 2**30
        if mem < 45 or disk < 200:
            raise RuntimeError(f'floor: mem={mem} disk={disk:.0f}')

    def run(*cmd):
        subprocess.run(['nice', '-n', '15', *map(str, cmd)], check=True, env=ENV, cwd=REPO)

    try:
        if a.kind == 'radio' and a.wait_loop:
            while True:
                st = json.loads((acq / 'loop_status.json').read_text()) if (acq / 'loop_status.json').exists() else {}
                live = subprocess.run(['pgrep', '-f', f'acquire_radio.*{acq}'], capture_output=True).returncode == 0
                if st.get('stop') and not live:
                    break
                mark('waiting_for_capture_loop', acquired_hours=st.get('acquired_hours'))
                time.sleep(600)
        if a.wait_file:
            while not (acq / a.wait_file).exists():
                mark('waiting_for_download', wait_file=str(acq / a.wait_file))
                time.sleep(600)
        floors()
        if a.kind in ('radio', 'archive'):
            canon = OUT / a.canonical
            res = json.loads(subprocess.run(['nice', '-n', '15', CPU, '-m', 'curation.import_media', '--radio-root' if a.kind == 'radio' else '--archive-root', str(acq),
                                             '--output', str(canon), '--language', a.lang], check=True, env=ENV, cwd=REPO,
                                            capture_output=True, text=True).stdout)
            manifest_in = res['manifest']
            n, hours = res['imported_recordings'], res['measured_media_hours']
            src = ['--manifest', manifest_in]
            mark('imported', recordings=n, raw_hours=round(hours, 2), excluded=res['excluded'], canonical=manifest_in)
        else:
            db = sqlite3.connect(f'file:{acq / "state.sqlite"}?mode=ro', uri=True)
            n, hours = db.execute("SELECT count(*), sum(duration)/3600 FROM items WHERE status='downloaded'").fetchone()
            db.close()
            src = ['--rss-root', acq]
            mark('prepare', recordings=n, raw_hours=round(hours or 0, 2))
        if not n:
            mark('nothing_to_do')
            return
        man = proc / 'prepared/manifest.jsonl'
        if not man.exists():
            run(CPU, '-m', 'curation.prepare', *src, '--output', proc / 'prepared', '--max-recordings', n,
                '--window-seconds', 27, '--min-free-gib', 200)
        rows = load_manifest(man)
        for r in rows:
            if digest(r['audio_path']) != r['audio_sha256']:
                raise ValueError('hash ' + r['id'])
        floors()
        mark('vad', windows=len(rows))
        if not (proc / 'vad/manifest.jsonl').exists():
            run(CPU, '-m', 'curation.vad', '--manifest', man, '--output', proc / 'vad', '--model', VAD_MODEL,
                '--max-rows', len(rows), '--max-minutes', math.ceil(sum(r['duration'] for r in rows) / 60) + 1)
        mark('audit')
        rep = audit(man, proc / 'vad/manifest.jsonl')
        (proc / 'pcm-audit.json').write_text(json.dumps(rep, indent=2))
        mark('freeze')
        run(CPU, FREEZE, '--lang', a.lang, '--pool', proc / 'vad/manifest.jsonl', '--output', target)
        s = json.loads((target / 'selection.json').read_text())
        mark('complete', selected_rows=s['selected_rows'], selected_hours=s['selected_hours'])
    except Exception as e:
        mark('failed', error=repr(e)[:400])
        raise


if __name__ == '__main__':
    main()
