"""Keep capturing live radio in bounded chunks until a language root reaches its hour target.

Run from the repo checkout so `python3 -m curation.acquire_radio` resolves:
  cd ~/chika-curation/repo && setsid nohup python3 -u curation/job_scripts/2026-11-28/coord/radio_loop.py \
    --stations brigada-naga,brigada-daet --output ~/chika-curation/curation/outputs/radio-bik-v1 \
    --target-hours 300 > ~/chika-curation/curation/outputs/radio-bik-v1/loop.log 2>&1 &

One thread per station. Each chunk is a separate acquire_radio interval (its own status.json); a station that
fails backs off 5, 10, ... 30 minutes. Captures only inside the Philippine-time window (default 05:00-21:00).
Stop early with `touch <output>/STOP`. Progress: <output>/loop_status.json. Network and CPU only, no GPU.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

PHT = dt.timezone(dt.timedelta(hours=8))


def acquired_hours(root):
    """Captured hours by state; the target counts both, but import_media takes partial ones only when asked."""
    total = {'acquired': 0.0, 'partial': 0.0}
    for path in root.glob('*/*/status.json'):
        try:
            s = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if s.get('state') in total:
            total[s['state']] += float(s.get('duration') or 0) / 3600
    return total


def seconds_left_in_window(start_h, end_h):
    now = dt.datetime.now(PHT)
    if not start_h <= now.hour < end_h:
        return 0
    end = now.replace(hour=0, minute=0, second=0, microsecond=0) + dt.timedelta(hours=end_h)
    return int((end - now).total_seconds())


def seconds_until_window(start_h):
    now = dt.datetime.now(PHT)
    start = now.replace(hour=start_h, minute=0, second=0, microsecond=0)
    if start <= now:
        start += dt.timedelta(days=1)
    return int((start - now).total_seconds())


def worker(station, a, state, lock):
    backoff = 0
    while not state['stop']:
        left = seconds_left_in_window(a.window_start, a.window_end)
        if left < 300:
            time.sleep(min(600, max(60, seconds_until_window(a.window_start))))
            continue
        seconds = min(a.chunk, left)
        cmd = [sys.executable, '-u', '-m', 'curation.acquire_radio', '--station', station, '--seconds', str(seconds),
               '--output', str(a.output), '--min-free-gib', str(a.min_free_gib)]
        for f in a.stations_file:
            cmd += ['--stations-file', str(f)]
        began = time.time()
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        with lock:
            row = state['stations'].setdefault(station, {'chunks': 0, 'failures': 0})
            row['chunks'] += 1
            row['last_rc'] = rc
            row['last_end'] = dt.datetime.now(dt.timezone.utc).isoformat()
            if rc != 0 and time.time() - began < seconds * 0.5:
                row['failures'] += 1
                backoff = min(backoff + 300, 1800)
            else:
                backoff = 0
        if backoff:
            time.sleep(backoff)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--stations', required=True, help='comma-separated station ids')
    p.add_argument('--stations-file', type=Path, action='append', default=[])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--target-hours', type=float, required=True)
    p.add_argument('--chunk', type=int, default=7200)
    p.add_argument('--window-start', type=int, default=5, help='PHT hour')
    p.add_argument('--window-end', type=int, default=21, help='PHT hour')
    p.add_argument('--min-free-gib', type=float, default=200)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    (a.output / 'REPO_COMMIT').write_text(commit + '\n')
    state = {'stop': False, 'stations': {}, 'target_hours': a.target_hours, 'repo_commit': commit,
             'started_at': dt.datetime.now(dt.timezone.utc).isoformat()}
    lock = threading.Lock()
    stations = [s for s in a.stations.split(',') if s]
    for s in stations:
        threading.Thread(target=worker, args=(s, a, state, lock), daemon=True).start()
    while True:
        by_state = acquired_hours(a.output)
        hours = sum(by_state.values())
        with lock:
            state.update(acquired_hours=round(hours, 2), complete_hours=round(by_state['acquired'], 2),
                         partial_hours=round(by_state['partial'], 2),
                         updated_at=dt.datetime.now(dt.timezone.utc).isoformat())
            if hours >= a.target_hours or (a.output / 'STOP').exists():
                state['stop'] = True
            tmp = a.output / 'loop_status.tmp'
            tmp.write_text(json.dumps(state, indent=2) + '\n')
            tmp.replace(a.output / 'loop_status.json')
        if state['stop']:
            # Running chunks finish on their own; no new ones start.
            print(f'stop: {hours:.1f} h acquired', flush=True)
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
