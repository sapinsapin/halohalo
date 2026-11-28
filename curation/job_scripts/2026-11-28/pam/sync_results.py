"""Copy of job_scripts/2026-11-28/ilo/sync_results.py (claude-ilo; originally claude-ceb), unchanged except examples.

Copy the Mac worker's results, raw responses, errors and status to the dwnd work dir (small text files only).

  python3 sync_results.py --work ~/halohalo/repo/curation/outputs/remote-pam-gemini-rss-v1
"""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads((a.work / 'plan.json').read_text())
    dest = f'{plan["remote_host"]}:{plan["remote_work"]}/mac/'
    subprocess.run(['rsync', '-a', '--include=results/***', '--include=raw/***', '--include=errors.jsonl',
                    '--include=status.json', '--include=*.log', '--exclude=*', f'{a.work}/', dest], check=True, timeout=1800)


if __name__ == '__main__':
    main()
