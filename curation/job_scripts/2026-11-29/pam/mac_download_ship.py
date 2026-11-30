"""Download the planned Kapampangan YouTube audio on the Mac in small batches and move each batch to a storage host.

Why: YouTube shows the sign-in / bot wall to dwnd and to reth5et (datacentre exit address) but not to the Mac, and the
Mac has little free disk. So the Mac only holds one batch at a time: curation.acquire_inventory downloads a batch
(bestaudio, per-item manifest, sha256, ffprobe duration), the batch is rsynced to REMOTE/<source_id>/, the remote
sha256 is compared, and only then is the local audio deleted. No cookies, no login; a walled batch stops the run
(ROOT/BLOCKED.json) and is never worked around.

  python3 mac_download_ship.py --root ~/halohalo/pam-video-staging --plan curation/pam_video_download_plan.json \
      --inventories DIR --remote carrot@HOST:chika-pam-video/root

State: ROOT/state.jsonl (one row per finished id; resumable). Stop: touch ROOT/STOP. Manifests on the remote keep the
Mac's audio_path; fix_paths on the storage host rewrites them before import (see status/pam.json).
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--plan', required=True, type=Path)
    p.add_argument('--inventories', required=True, type=Path)
    p.add_argument('--remote', required=True, help='user@host:path')
    p.add_argument('--min-free-gib', type=float, default=20)
    p.add_argument('--batch', type=int, default=4)
    a = p.parse_args()
    root = a.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    plan = json.loads(a.plan.read_text())
    host, rpath = a.remote.split(':', 1)
    cfg = root / '_ytdlp/yt-dlp'
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / 'config').write_text('--sleep-requests 1\n--sleep-interval 3\n--max-sleep-interval 8\n')
    env = dict(os.environ, XDG_CONFIG_HOME=str(root / '_ytdlp'), PYTHONPATH=str(REPO),
               PATH=str(Path.home() / '.local/bin') + ':/opt/homebrew/bin:' + os.environ.get('PATH', ''))
    state_path = root / 'state.jsonl'
    state = {}
    if state_path.exists():
        for line in state_path.read_text().splitlines():
            r = json.loads(line)
            state[r['id']] = r

    def mark(st, **kw):
        (root / 'download_status.json').write_text(json.dumps(dict(state=st, pid=os.getpid(), updated_at=now(), **kw), indent=1))
        print(now(), st, kw, flush=True)

    def hours(sid=None):
        return sum(r['duration'] for r in state.values() if r['status'] == 'shipped' and sid in (None, r['source_id'])) / 3600

    def ship(sid, ident):
        d = root / sid
        files = [str(f) for f in d.glob(ident + '.*')]
        for attempt in range(5):
            if subprocess.run(['rsync', '-a', '--partial', '--timeout=120', *files, '%s:%s/%s/' % (host, rpath, sid)]).returncode == 0:
                return True
            time.sleep(60 * (attempt + 1))
        return False

    cap = plan.get('total_listed_hours_cap', 500)
    n = 0
    for s in plan['sources']:
        sid = s['source_id']
        inv = json.loads((a.inventories / (sid + '.json')).read_text())
        head = {k: v for k, v in inv.items() if k not in ('items', 'entries')}
        head['full_inventory'] = sid + '.json'
        subprocess.run(['ssh', host, 'mkdir -p ' + shlex.quote('%s/%s' % (rpath, sid))], check=True)
        while True:
            if (root / 'STOP').exists():
                return mark('stopped_by_STOP_file', shipped_hours=round(hours(), 2))
            if shutil.disk_usage(root).free < a.min_free_gib * 2**30:
                return mark('stopped_disk_floor', shipped_hours=round(hours(), 2))
            if hours() >= cap or hours(sid) >= s['max_hours']:
                break
            pending = [it for it in inv['items'] if it['id'] not in state]
            if not pending:
                break
            batch = pending[:a.batch]
            n += 1
            bfile = root / '_batches' / ('%s-%s-%03d.json' % (sid, time.strftime('%Y%m%dT%H%M%S', time.gmtime()), n))
            bfile.parent.mkdir(exist_ok=True)
            bfile.write_text(json.dumps(dict(head, items=batch)))
            mark('downloading', source=sid, source_hours=round(hours(sid), 2), shipped_hours=round(hours(), 2), pending_in_source=len(pending))
            subprocess.run([sys.executable, '-m', 'curation.acquire_inventory', '--inventory', str(bfile), '--root', str(root / sid),
                            '--language', 'pam', '--source-id', sid, '--max-hours', '100000', '--min-free-gib', str(a.min_free_gib),
                            '--max-items', str(a.batch), '--max-attempts', '1'], env=env, cwd=REPO,
                           stdout=(root / 'download.log').open('a'), stderr=subprocess.STDOUT)
            walls = good = 0
            for it in batch:
                ident = it['id']
                m = root / sid / (ident + '.json')
                rec = json.loads(m.read_text()) if m.exists() else {'status': 'no_manifest'}
                row = dict(id=ident, source_id=sid, status=rec['status'], duration=rec.get('duration') or 0, at=now())
                if rec['status'] == 'downloaded':
                    audio = Path(rec['audio_path'])
                    if not ship(sid, ident):
                        return mark('stopped_ship_failed', id=ident)
                    remote = subprocess.run(['ssh', host, 'sha256sum ' + shlex.quote('%s/%s/%s' % (rpath, sid, audio.name))],
                                            capture_output=True, text=True).stdout.split()
                    if not remote or remote[0] != rec['audio_sha256']:
                        return mark('stopped_remote_checksum_mismatch', id=ident)
                    audio.unlink()
                    row.update(status='shipped', sha256=rec['audio_sha256'], bytes=rec['bytes'])
                    good += 1
                else:
                    log = root / sid / (ident + '.download.log')
                    text = log.read_text(errors='replace')[-4000:] if log.exists() else ''
                    walls += 'Sign in to confirm' in text
                    row['error'] = (rec.get('error') or rec.get('exclusion_reason') or '')[:200]
                    ship(sid, ident)
                state[ident] = row
                with state_path.open('a') as f:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
            if not good and walls >= max(1, len(batch) // 2):
                (root / 'BLOCKED.json').write_text(json.dumps(dict(at=now(), source=sid, ids=[it['id'] for it in batch],
                    reason='YouTube "Sign in to confirm you are not a bot" on the Mac; not worked around'), indent=1))
                return mark('blocked_bot_wall', source=sid)
            time.sleep(5)
    mark('complete', shipped_hours=round(hours(), 2), items=sum(r['status'] == 'shipped' for r in state.values()))
    subprocess.run(['ssh', host, 'date -u +%FT%TZ > ' + shlex.quote(rpath + '/DOWNLOAD_DONE')])


if __name__ == '__main__':
    main()
