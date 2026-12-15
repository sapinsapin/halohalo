"""Point the pam video acquisition metadata at the audio's new home on dwnd (2026-12-15).

The Kapampangan video audio was downloaded on the Mac (2026-11-29/pam/mac_download_ship.py), stored on reth5et, and copied
to dwnd as ~/chika-curation/curation/outputs/acquire-pam-video-v2/<source_id>/<id>.webm. Each <id>.json still names the
Mac staging path in audio_path, so import_media (archive kind) cannot find the file. This rewrites audio_path to the
copy next to the metadata file and keeps the old value in audio_path_mac. Nothing else changes; import_media then checks
size, sha256 and duration against the metadata as usual.

  python3 rewrite_audio_paths.py --root ~/chika-curation/curation/outputs/acquire-pam-video-v2 [--dry-run]
"""
import argparse
import json
import os
from pathlib import Path

MAC_PREFIX = '/Users/timsan/halohalo/pam-video-staging/'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    counts = dict(rewritten=0, already=0, not_downloaded=0, missing_audio=0, other_path=0)
    for meta in sorted(a.root.glob('*/*.json')):
        if meta.name.endswith(('.info.json', '.tmp.json')):
            continue
        try:
            rec = json.loads(meta.read_text())
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get('status') != 'downloaded':
            counts['not_downloaded'] += 1
            continue
        old = rec.get('audio_path', '')
        new = meta.parent / Path(old).name
        if old == str(new):
            counts['already'] += 1
            continue
        if not old.startswith(MAC_PREFIX) or Path(old).parent.name != meta.parent.name:
            counts['other_path'] += 1
            print('other path, left alone:', meta, old)
            continue
        if not new.is_file():
            counts['missing_audio'] += 1
            print('audio missing, left alone:', new)
            continue
        counts['rewritten'] += 1
        if a.dry_run:
            continue
        rec['audio_path_mac'] = old
        rec['audio_path'] = str(new)
        tmp = meta.with_suffix('.rewrite.tmp')
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
        os.replace(tmp, meta)
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
