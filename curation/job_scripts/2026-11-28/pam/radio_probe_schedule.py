"""Time-of-day language probe for the Kapampangan radio candidates.

The 2026-11-28 test capture ran on a Saturday evening (19:38 PHT) and caught mostly music. Local-language news,
commentary and Masses are expected in the morning and on Sunday, so this captures a 10 minute sample of every
candidate station at fixed Philippine-time slots, then cuts 30 s snippets for pam_lid.py (which runs on the Mac, where
the Gemini key lives).

python3 -u curation/job_scripts/2026-11-28/pam/radio_probe_schedule.py --output DIR [--stations-file F] [--slots ...]
Resumable: a slot is skipped if DIR/slots/<slot>.done exists, and marked missed if the script starts more than 40 min
after it. Network/CPU only; never touches the GPU. One acquire_radio process per station per slot, in parallel.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

PHT = dt.timezone(dt.timedelta(hours=8))
REPO = Path(__file__).resolve().parents[4]
DEFAULT_SLOTS = [  # PHT; Sunday 29 Nov (Masses, Sunday talk) then Monday 30 Nov (weekday news blocks)
    '2026-11-29T05:30', '2026-11-29T07:00', '2026-11-29T09:00', '2026-11-29T12:00', '2026-11-29T17:00',
    '2026-11-30T05:30', '2026-11-30T06:30', '2026-11-30T08:00', '2026-11-30T10:00', '2026-11-30T12:00',
    '2026-11-30T16:00',
]


def log(msg, path):
    line = f'{dt.datetime.now(dt.timezone.utc).isoformat()} {msg}'
    print(line, flush=True)
    with path.open('a') as f:
        f.write(line + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stations-file', type=Path, default=REPO / 'curation/pam_radio_stations.json')
    p.add_argument('--stations', nargs='*', help='subset of station ids (default: every station in the file)')
    p.add_argument('--slots', nargs='*', default=DEFAULT_SLOTS)
    p.add_argument('--seconds', type=int, default=600)
    p.add_argument('--min-free-gib', type=float, default=200)
    a = p.parse_args()
    stations = a.stations or [r['id'] for r in json.loads(a.stations_file.read_text())]
    slots_dir = a.output / 'slots'
    slots_dir.mkdir(parents=True, exist_ok=True)
    logf = a.output / 'probe_schedule.log'
    log(f'start stations={stations} slots={a.slots} repo={REPO}', logf)
    for slot in a.slots:
        start = dt.datetime.fromisoformat(slot).replace(tzinfo=PHT)
        tag = slot.replace(':', '')
        done = slots_dir / f'{tag}.done'
        if done.exists():
            continue
        wait = (start - dt.datetime.now(PHT)).total_seconds()
        if wait < -40 * 60:
            done.write_text(json.dumps(dict(slot=slot, state='missed')) + '\n')
            log(f'{slot} missed', logf)
            continue
        if wait > 0:
            log(f'sleep {wait / 60:.0f} min until {slot} PHT', logf)
            time.sleep(wait)
        root = a.output / 'captures' / tag
        procs = {s: subprocess.Popen(
            [sys.executable, '-u', '-m', 'curation.acquire_radio', '--stations-file', str(a.stations_file),
             '--station', s, '--seconds', str(a.seconds), '--output', str(root), '--min-free-gib', str(a.min_free_gib)],
            cwd=REPO, stdout=(a.output / f'{tag}.{s}.log').open('w'), stderr=subprocess.STDOUT) for s in stations}
        codes = {s: proc.wait() for s, proc in procs.items()}
        subprocess.run(['bash', str(REPO / 'curation/job_scripts/2026-11-28/pam/cut_snippets.sh'), str(root),
                        str(a.output / 'snippets' / tag), '60', '300', '540'], check=False)
        done.write_text(json.dumps(dict(slot=slot, state='captured', exit_codes=codes)) + '\n')
        log(f'{slot} captured {codes}', logf)
    log('all slots done', logf)


if __name__ == '__main__':
    main()
