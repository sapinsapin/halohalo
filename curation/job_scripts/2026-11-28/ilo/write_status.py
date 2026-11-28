"""Regenerate curation/status/ilo.json from live state (run on the Mac from the repo checkout).

python3 curation/job_scripts/2026-11-28/ilo/write_status.py [--skip-inventory]
Runs ilo_inventory.py on dwnd (read-only, ~3 min), reads the radio loop, acquire-v2 and Gemini worker state, and
writes the status file. Commit it with: git commit -m "..." -- curation/status/ilo.json
"""
import argparse, datetime as dt, json, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
OUT_D = '~/chika-curation/curation/outputs'
MAC_W = REPO / 'curation/outputs/remote-ilo-gemini-rss-v1'
HERE = 'curation/job_scripts/2026-11-28/ilo'


def ssh(cmd, timeout=900):
    return subprocess.run(['ssh', 'dwnd', cmd], capture_output=True, text=True, timeout=timeout).stdout


def jload(text, default=None):
    try:
        return json.loads(text)
    except ValueError:
        return default


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--skip-inventory', action='store_true', help='reuse /tmp/ilo_inventory.json on dwnd')
    p.add_argument('--open-questions', type=Path, help='JSON list to use as open_questions')
    a = p.parse_args()
    if not a.skip_inventory:
        ssh(f'cd ~/chika-curation/repo && nice -n 15 python3 {HERE}/ilo_inventory.py --output /tmp/ilo_inventory.json '
            f'--gemini-manifests $(ls -d {OUT_D}/remote-ilo-gemini-rss-v1/manifests/*/manifest.jsonl 2>/dev/null | tail -1) '
            f'> /tmp/ilo_inventory.log 2>&1', timeout=1800)
    inv = jload(ssh('cat /tmp/ilo_inventory.json'), {})
    radio = jload(ssh(f'cat {OUT_D}/radio-ilo-v1/loop_status.json'), {})
    probe = jload(ssh(f'cat {OUT_D}/radio-ilo-test-v1/loop_status.json'), {})
    v2 = jload(ssh(f'cat {OUT_D}/acquire-ilo-rss-v2/status.json'), {})
    v2proc = jload(ssh(f'cat {OUT_D}/remote-ilo-processing-rss-v2/status.json'), {})
    pids = '\n'.join(l for l in ssh("ps -eo pid,etime,args | grep -E '[r]adio_loop.py|[a]cquire_v2.sh|[p]rocess_rss.py|"
                                     "[c]uration.collect download|[c]uration.prepare|[c]uration.vad' | cut -c1-220").splitlines()
                     if any(k in l for k in ('ilo_radio_stations', '/ilo/', 'acquire-ilo', 'remote-ilo', 'radio-ilo')))
    def pid_of(pattern):
        return ','.join(l.split()[0] for l in pids.splitlines() if pattern in l) or None
    ttb = jload(ssh(f'cat {OUT_D}/acquire-ilo-rss-v2/ttb_dedup.json'), {})
    worker = jload((MAC_W / 'status.json').read_text(), {}) if (MAC_W / 'status.json').exists() else {}
    alive = subprocess.run(['pgrep', '-f', 'gemini_ilo.py worker'], capture_output=True, text=True).stdout.split()
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    old = jload((REPO / 'curation/status/ilo.json').read_text(), {}) if (REPO / 'curation/status/ilo.json').exists() else {}
    raw = inv.get('raw_acquired_hours')
    status = {
        'language': 'ilo',
        'updated_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'repo_commit': commit,
        'agent': 'claude-ilo',
        'hours': {
            'raw_acquired': raw, 'vad_retained': inv.get('vad_retained_padded_hours'),
            'transcribed': inv.get('transcribed_hours'), 'target_raw': 500,
            'gap_to_target_raw': round(max(0.0, 500 - raw), 3) if raw is not None else None,
            'transcribed_by_engine': inv.get('transcribed_by_engine'),
            'raw_acquired_ttb_title_dedup_estimate': round(raw - ttb.get('twin_compilation_hours', 0)
                                                           - ttb.get('lessons_inside_compilation_hours', 0), 3) if raw and ttb else None,
            'ttb_title_dedup': {k: ttb.get(k) for k in ('file_hours', 'twin_compilation_hours', 'lessons_inside_compilation_hours',
                                                       'est_unique_hours')} if ttb else None,
            'definitions': inv.get('notes'),
        },
        'by_source': inv.get('by_source', []),
        'jobs': [
            {'name': 'radio-ilo-v1', 'host': 'dwnd-01', 'pid_or_tmux': pid_of('bombo-vigan,aksyon-radyo-laoag,bombo-laoag'), 'output': 'radio-ilo-v1',
             'claim': 'data:radio-ilo-v1, job:radio-ilo-v1', 'started_at': radio.get('started_at'),
             'state': f"acquired {radio.get('acquired_hours')} h of target {radio.get('target_hours')} h; stop={radio.get('stop')}",
             'stations': ['bombo-vigan', 'aksyon-radyo-laoag', 'bombo-laoag'],
             'check_cmd': f"ssh dwnd 'cat {OUT_D}/radio-ilo-v1/loop_status.json; pgrep -af radio-ilo-v1'",
             'stop_cmd': f"ssh dwnd 'touch {OUT_D}/radio-ilo-v1/STOP'"},
            {'name': 'radio-ilo-probe', 'host': 'dwnd-01', 'pid_or_tmux': pid_of('rpn-dzbs-baguio,bombo-baguio'), 'output': 'radio-ilo-test-v1',
             'claim': 'data:radio-ilo-test-v1', 'started_at': probe.get('started_at'),
             'state': f"acquired {probe.get('acquired_hours')} h of target {probe.get('target_hours')} h (07-08 PHT only)",
             'stations': ['rpn-dzbs-baguio', 'bombo-baguio', 'bombo-la-union', 'bombo-cauayan', 'aksyon-radyo-la-union'],
             'check_cmd': f"ssh dwnd 'cat {OUT_D}/radio-ilo-test-v1/loop_status.json'"},
            {'name': 'acquire-ilo-rss-v2', 'host': 'dwnd-01', 'pid_or_tmux': pid_of('acquire_v2.sh') or pid_of('process_rss.py'),
             'output': 'acquire-ilo-rss-v2 -> remote-ilo-processing-rss-v2 -> remote-ilo-asr-rss-v2',
             'claim': 'data:acquire-ilo-rss-v2, job:acquire-ilo-rss-v2', 'started_at': '2026-11-28T12:07:46Z',
             'state': {'download': v2.get('groups'), 'processing': v2proc or 'not started'},
             'check_cmd': f"ssh dwnd 'tail -3 {OUT_D}/acquire-ilo-rss-v2/job.log; cat {OUT_D}/remote-ilo-processing-rss-v2/status.json'"},
            {'name': 'gemini-ilo-rss-v1', 'host': 'Mac', 'pid_or_tmux': ','.join(alive) or 'not running (see state)',
             'output': 'Mac curation/outputs/remote-ilo-gemini-rss-v1 (results, raw); dwnd remote-ilo-gemini-rss-v1/mac (synced), manifests/ (built on dwnd)',
             'claim': 'lang:ilo, data:remote-ilo-gemini-rss-v1, job:gemini-ilo-rss-v1', 'started_at': worker.get('started_at'),
             'state': {k: worker.get(k) for k in ('state', 'model', 'prompt_version', 'batch_size', 'max_seconds', 'min_interval',
                                                 'requests', 'clips_done', 'suspect_batches', 'quota_429', 'last_429', 'quota_stop',
                                                 'requests_by_pt_day', 'chunk')},
             'check_cmd': f"python3 -m json.tool {MAC_W}/status.json; pgrep -fl 'gemini_ilo.py worker'",
             'stop_cmd': f'touch {MAC_W}/STOP',
             'restart_cmd': f'cd {REPO}/{HERE} && nohup caffeinate -i python3 -u gemini_ilo.py worker --work {MAC_W} '
                            '--model gemini-3.5-flash-lite --batch-size 5 --max-seconds 40 --concurrency 1 --min-interval 12 '
                            f'--daily-requests 250 --sync >> {MAC_W}/worker.log 2>&1 &',
             'build_manifest_cmd': f"ssh dwnd 'cd ~/chika-curation/repo && python3 {HERE}/build_gemini_manifest.py --work {OUT_D}/remote-ilo-gemini-rss-v1'"},
        ],
        'live_processes_dwnd': pids.strip().splitlines(),
        'notes': ['Gemini free tier measured 2026-11-28: gemini-3.5-flash-lite 500 requests/day and 15/min per project (shared key); '
                  'gemini-3.5-flash (3.6-flash) and gemini-3.8-flash 20/day; gemini-3.1-pro 0.',
                  'Free-tier ilo throughput: about 2.9 clips per request (5-clip batches with merge-check re-splits, mean clip 3.9 s), '
                  'so 150 requests/day = about 440 clips = about 0.5 h/day; the whole key (500/day) = about 1.6 h/day.',
                  'Spot check (aggregate only): job_scripts/2026-11-28/ilo/spot_check_2026-11-28.json. Radio LID: radio_lid_2026-11-28.json.'],
        'open_questions': (json.loads(a.open_questions.read_text()) if a.open_questions else old.get('open_questions', [])),
    }
    path = REPO / 'curation/status/ilo.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(status, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(status['hours'], indent=1))


if __name__ == '__main__':
    main()
