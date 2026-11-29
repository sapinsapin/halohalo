"""Serial, resumable, polite audio-only download of the planned Kapampangan YouTube inventories (dwnd, network only).

Wraps the shared curation.acquire_inventory (bestaudio, per-item JSON manifest, sha256, ffprobe duration) once per
source and in batches, so each source lands in ROOT/<source_id>/ (the import_media --archive-root layout). Adds:
  - polite yt-dlp flags through a private config (XDG_CONFIG_HOME=ROOT/_ytdlp): --sleep-requests 1 --sleep-interval 3
    --max-sleep-interval 8; no cookies, no login, default client only;
  - ROOT/ledger.jsonl, rebuilt after every batch: source_id, id, url, title, listed_duration, duration, sha256, state;
  - a stop on a sign-in / bot wall: if a whole batch fails with "Sign in to confirm" in the yt-dlp logs the runner
    writes ROOT/BLOCKED.json and exits. It is never worked around;
  - a 250 GiB free-disk floor, a total cap in listed hours, a STOP file (ROOT/STOP), and ROOT/DOWNLOAD_DONE at the end
    (prepare_pipeline.py --kind archive --wait-file DOWNLOAD_DONE waits for it).

  python3 run_download.py --root ~/chika-curation/curation/outputs/acquire-pam-video-v1 --plan curation/pam_video_download_plan.json
Plan: {"total_listed_hours_cap": 500, "sources": [{"source_id": ..., "max_hours": ...}, ...]} in priority order;
inventories are ROOT/discovery/inventory/<source_id>.json (from list_sources.py).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
BATCH = 10


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def ledger(root, plan):
    rows, hours = [], 0.0
    for s in plan['sources']:
        sid = s['source_id']
        inv = json.loads((root / 'discovery/inventory' / (sid + '.json')).read_text())
        for it in inv['items']:
            m = root / sid / (it['id'] + '.json')
            r = json.loads(m.read_text()) if m.exists() else {}
            rows.append(dict(source_id=sid, id=it['id'], url='https://www.youtube.com/watch?v=' + it['id'], title=it.get('title'),
                             listed_duration=it.get('duration'), duration=r.get('duration'), sha256=r.get('audio_sha256'),
                             state=r.get('status', 'pending'), attempts=r.get('attempts', 0), error=(r.get('error') or '')[:200] or None))
            if r.get('status') == 'downloaded':
                hours += r['duration'] / 3600
    tmp = root / 'ledger.jsonl.tmp'
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    tmp.replace(root / 'ledger.jsonl')
    return rows, hours


def walled(root, sid, ids):
    hits = 0
    for i in ids:
        log = root / sid / (i + '.download.log')
        if log.exists() and 'Sign in to confirm' in log.read_text(errors='replace')[-4000:]:
            hits += 1
    return hits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--plan', required=True, type=Path)
    p.add_argument('--min-free-gib', type=float, default=250)
    a = p.parse_args()
    root = a.root.resolve()
    plan = json.loads(a.plan.read_text())
    cfg = root / '_ytdlp/yt-dlp'
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / 'config').write_text('--sleep-requests 1\n--sleep-interval 3\n--max-sleep-interval 8\n')
    env = dict(os.environ, XDG_CONFIG_HOME=str(root / '_ytdlp'), PYTHONPATH=str(REPO),
               PATH=str(Path(sys.executable).parent) + ':' + os.environ.get('PATH', ''))
    status = root / 'download_status.json'

    def mark(state, **kw):
        status.write_text(json.dumps(dict(state=state, pid=os.getpid(), updated_at=now(), **kw), indent=1))
        print(now(), state, kw, flush=True)

    cap = plan.get('total_listed_hours_cap', 500)
    for s in plan['sources']:
        sid = s['source_id']
        inv_path = root / 'discovery/inventory' / (sid + '.json')
        while True:
            rows, hours = ledger(root, plan)
            if (root / 'STOP').exists():
                mark('stopped_by_STOP_file', downloaded_hours=round(hours, 2))
                return
            if shutil.disk_usage(root).free < a.min_free_gib * 2**30:
                mark('stopped_disk_floor', downloaded_hours=round(hours, 2))
                return
            if hours >= cap:
                break
            mine = [r for r in rows if r['source_id'] == sid]
            src_hours = sum((r['duration'] or 0) for r in mine if r['state'] == 'downloaded') / 3600
            pending = [r for r in mine if r['state'] not in ('downloaded', 'excluded') and r['attempts'] < 2]
            if not pending or src_hours >= s['max_hours']:
                break
            mark('downloading', source=sid, source_hours=round(src_hours, 2), downloaded_hours=round(hours, 2), pending_in_source=len(pending))
            batch = [r['id'] for r in pending[:BATCH]]
            subprocess.run([sys.executable, '-m', 'curation.acquire_inventory', '--inventory', str(inv_path), '--root', str(root / sid),
                            '--language', 'pam', '--source-id', sid, '--max-hours', str(min(s['max_hours'], src_hours + cap - hours)),
                            '--min-free-gib', str(a.min_free_gib), '--max-items', str(BATCH)], env=env, cwd=REPO,
                           stdout=(root / 'download.log').open('a'), stderr=subprocess.STDOUT)
            after = {r['id']: r for r in ledger(root, plan)[0] if r['source_id'] == sid}
            if not any(after[i]['state'] == 'downloaded' for i in batch) and walled(root, sid, batch) >= max(1, len(batch) // 2):
                (root / 'BLOCKED.json').write_text(json.dumps(dict(at=now(), source=sid, ids=batch,
                    reason='YouTube "Sign in to confirm you are not a bot" on this host; not worked around'), indent=1))
                mark('blocked_bot_wall', source=sid)
                return
            time.sleep(5)
    rows, hours = ledger(root, plan)
    (root / 'DOWNLOAD_DONE').write_text(now() + '\n')
    mark('complete', downloaded_hours=round(hours, 2), items=sum(r['state'] == 'downloaded' for r in rows))


if __name__ == '__main__':
    main()
