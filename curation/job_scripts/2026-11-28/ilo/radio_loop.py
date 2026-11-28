"""Bounded, restartable daytime radio capture loop for accepted Ilocano stations (dwnd, network/CPU only).

python3 radio_loop.py --output OUT --stations a b c [--probe-stations x y --probe-output PROBE_OUT]
  --chunk-seconds 7200 --window-pht 05:00-21:00 --until 2026-12-05T13:00Z --max-hours 200 --min-free-gib 200

Each station runs back-to-back curation.acquire_radio captures of up to --chunk-seconds inside the daily Philippine
(UTC+8) window, never past its end. Failed or dropped streams back off 5 minutes and retry. Optional probe stations get
one 600 s capture at each --probe-at time (PHT) into PROBE_OUT, for later language re-checks. The loop stops at --until,
at --max-hours of captured audio in OUT (all stations, all runs), or at the disk floor. State: OUT/loop.json; logs:
OUT/loop.log and OUT/<station>/<stamp>/. An OS lock (OUT/loop.lock) prevents two loops on one root.
Each capture is a new UTC interval; a restart never resumes a missed live interval.
"""
import argparse, datetime as dt, fcntl, json, os, shutil, subprocess, threading, time
from pathlib import Path

REPO = Path.home() / 'chika-curation/repo'
STATIONS_FILE = REPO / 'curation/ilo_radio_stations.json'
PHT = dt.timezone(dt.timedelta(hours=8))
lock = threading.Lock()
state = {}


def now():
    return dt.datetime.now(dt.timezone.utc)


def log(out, msg):
    with lock, (out / 'loop.log').open('a') as f:
        f.write(f'{now().isoformat()} {msg}\n')


def save(out):
    with lock:
        tmp = out / 'loop.json.tmp'
        tmp.write_text(json.dumps(state, indent=1) + '\n'); tmp.replace(out / 'loop.json')


def captured_hours(out):
    tot = 0.0
    for st in out.glob('*/*/status.json'):
        try:
            tot += float(json.loads(st.read_text()).get('duration') or 0)
        except (ValueError, OSError):
            pass
    return tot / 3600


def window_left(t, start, end):
    """Seconds left in today's PHT window, or -(seconds until next window start)."""
    local = t.astimezone(PHT)
    s = local.replace(hour=start[0], minute=start[1], second=0, microsecond=0)
    e = local.replace(hour=end[0], minute=end[1], second=0, microsecond=0)
    if s <= local < e:
        return (e - local).total_seconds()
    nxt = s if local < s else s + dt.timedelta(days=1)
    return -(nxt - local).total_seconds()


def capture(station, seconds, root, floor):
    cmd = ['nice', '-n', '15', 'python3', '-m', 'curation.acquire_radio', '--station', station,
           '--stations-file', str(STATIONS_FILE), '--seconds', str(int(seconds)), '--output', str(root),
           '--min-free-gib', str(floor)]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    try:
        st = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        st = {'state': 'failed', 'error': r.stderr[-300:]}
    return r.returncode, st


def stopping(a):
    if now() >= a.until:
        return 'until'
    if shutil.disk_usage(a.output).free < a.min_free_gib * 2**30:
        return 'disk_floor'
    if captured_hours(a.output) >= a.max_hours:
        return 'max_hours'
    return None


def station_worker(a, station):
    s = state['stations'][station]
    while True:
        why = stopping(a)
        if why:
            s.update(state='stopped', stop_reason=why); save(a.output); return
        left = window_left(now(), a.win[0], a.win[1])
        if left < 120:
            wait = -left if left < 0 else left + 60
            s.update(state='waiting_window', next_try_at=(now() + dt.timedelta(seconds=wait)).isoformat()); save(a.output)
            time.sleep(min(wait, max(60, (a.until - now()).total_seconds())))
            continue
        secs = min(a.chunk_seconds, left)
        s.update(state='recording', since=now().isoformat(), seconds=int(secs)); save(a.output)
        rc, st = capture(station, secs, a.output, a.min_free_gib)
        s['captures'] = s.get('captures', 0) + 1
        s['hours'] = round(s.get('hours', 0) + float(st.get('duration') or 0) / 3600, 3)
        s['last'] = {k: st.get(k) for k in ('id', 'state', 'duration', 'stop_reason', 'error')}
        log(a.output, f'{station} rc={rc} {json.dumps(s["last"])}')
        save(a.output)
        if st.get('state') != 'acquired':
            s['failures'] = s.get('failures', 0) + 1
            s.update(state='backoff'); save(a.output)
            time.sleep(300)


def probe_worker(a):
    done = set(state.get('probes_done', []))
    while not stopping(a):
        t = now().astimezone(PHT)
        for hh, mm in a.probe_at:
            slot = t.replace(hour=hh, minute=mm, second=0, microsecond=0)
            key = slot.strftime('%Y-%m-%dT%H:%M')
            if key not in done and slot <= t < slot + dt.timedelta(minutes=30):
                done.add(key)
                threads = [threading.Thread(target=capture, args=(p, 600, a.probe_output, a.min_free_gib))
                           for p in a.probe_stations]
                [x.start() for x in threads]; [x.join() for x in threads]
                state['probes_done'] = sorted(done); log(a.output, f'probe {key} {a.probe_stations}'); save(a.output)
        time.sleep(60)


def hm(s):
    h, m = s.split(':'); return int(h), int(m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stations', nargs='+', required=True)
    p.add_argument('--chunk-seconds', type=int, default=7200)
    p.add_argument('--window-pht', default='05:00-21:00')
    p.add_argument('--until', required=True, help='UTC, e.g. 2026-12-05T13:00Z')
    p.add_argument('--max-hours', type=float, default=200)
    p.add_argument('--min-free-gib', type=float, default=200)
    p.add_argument('--probe-stations', nargs='*', default=[])
    p.add_argument('--probe-output', type=Path)
    p.add_argument('--probe-at', nargs='*', default=['07:30', '12:30'])
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    a.win = [hm(x) for x in a.window_pht.split('-')]
    a.until = dt.datetime.fromisoformat(a.until.replace('Z', '+00:00'))
    a.probe_at = [hm(x) for x in a.probe_at]
    fd = (a.output / 'loop.lock').open('a')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old = json.loads((a.output / 'loop.json').read_text()) if (a.output / 'loop.json').exists() else {}
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    state.update(pid=os.getpid(), started_at=now().isoformat(), repo_commit=commit, args={
        'stations': a.stations, 'chunk_seconds': a.chunk_seconds, 'window_pht': a.window_pht,
        'until': a.until.isoformat(), 'max_hours': a.max_hours, 'min_free_gib': a.min_free_gib,
        'probe_stations': a.probe_stations, 'probe_output': str(a.probe_output) if a.probe_output else None},
        stations={s: old.get('stations', {}).get(s, {}) for s in a.stations}, probes_done=old.get('probes_done', []),
        prior_runs=old.get('prior_runs', []) + ([{k: old.get(k) for k in ('pid', 'started_at', 'repo_commit')}] if old else []))
    save(a.output); log(a.output, f'start pid={os.getpid()} commit={commit} stations={a.stations}')
    threads = [threading.Thread(target=station_worker, args=(a, s)) for s in a.stations]
    if a.probe_stations and a.probe_output:
        threads.append(threading.Thread(target=probe_worker, args=(a,), daemon=True))
    [t.start() for t in threads]
    [t.join() for t in threads if not t.daemon]
    state.update(state='stopped', stopped_at=now().isoformat(), captured_hours=round(captured_hours(a.output), 3))
    save(a.output); log(a.output, 'stopped')


if __name__ == '__main__':
    main()
