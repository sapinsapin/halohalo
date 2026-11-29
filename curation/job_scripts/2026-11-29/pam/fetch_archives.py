"""Fetch the two Kapampangan spoken archives into an import_media --archive-root layout (dwnd, network + CPU only).

  acquire-pam-archive-v1/grn-pampanga-words-of-life/<track>.mp3 + <track>.json   (GRN programme zip, one record per track)
  acquire-pam-archive-v1/jesus-film-kapampangan/jesus-film-kapampangan.m4a + .json (audio stream only, copied without re-encoding)

Tim approved both for private training on 2026-11-29. Stated terms are kept in each record (rights stay unknown).
Resumable: a record with status=downloaded and a matching checksum is kept.

  python3 fetch_archives.py ~/chika-curation/curation/outputs/acquire-pam-archive-v1
"""
import hashlib
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

GRN_ZIP = 'https://media.globalrecordings.net/language_mp3_zip/Kapampangan%20%5Bpam%5D%20mp3.zip'
GRN_PAGE = 'https://globalrecordings.net/en/language/pam'
GRN_TERMS = ('GRN programme pages: "This recording may be freely copied for personal or local ministry use on condition that it is not '
             'modified, and it is not sold or bundled with other products which are sold." Other uses: contact GRN. '
             'globalrecordings.net pages answer 403 (bot challenge) from dwnd; only the public media CDN zip was fetched.')
JF_ITEM = 'https://archive.org/details/jesus-film-kapampangan-language'
JF_FILE = 'https://archive.org/download/jesus-film-kapampangan-language/JESUS%20Film%20Kapampangan%20Language.mp4'
JF_TERMS = ('archive.org item uploaded by a third party, no licence field. jesusfilm.org terms: site materials are for personal, '
            'informational use; no distribution, modification or derivative works; the FAQ says copying the films to distribute is not allowed.')
RIGHTS = {'training': 'unknown', 'commercial': 'unknown', 'redistribution': 'unknown'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def duration(p):
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)],
                                check=True, capture_output=True, text=True).stdout.strip())


def record(root, source, ident, audio, **extra):
    r = dict(id=ident, source_id=source, language='pam', status='downloaded', audio_path=str(audio.resolve()),
             audio_sha256=sha(audio), bytes=audio.stat().st_size, duration=duration(audio), rights=RIGHTS,
             language_status='publisher/title says Kapampangan; audio checked only by sampling (see status/pam.json)',
             updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra)
    tmp = root / source / (ident + '.json.tmp')
    tmp.write_text(json.dumps(r, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(root / source / (ident + '.json'))
    print(source, ident, round(r['duration'], 1), r['bytes'], flush=True)
    return r


def done(root, source, ident):
    p = root / source / (ident + '.json')
    if not p.exists():
        return False
    r = json.loads(p.read_text())
    return r.get('status') == 'downloaded' and Path(r['audio_path']).is_file() and sha(r['audio_path']) == r['audio_sha256']


def grn(root):
    source = 'grn-pampanga-words-of-life'
    d = root / source
    d.mkdir(parents=True, exist_ok=True)
    z = root / '_download' / 'grn-pam-mp3.zip'
    z.parent.mkdir(exist_ok=True)
    if not z.exists():
        subprocess.run(['curl', '-sSL', '--fail', '--max-time', '900', '-o', str(z) + '.part', GRN_ZIP], check=True)
        Path(str(z) + '.part').replace(z)
    with zipfile.ZipFile(z) as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir() or not info.filename.lower().endswith('.mp3'):
                continue
            ident = re.sub(r'[^A-Za-z0-9]+', '-', Path(info.filename).stem).strip('-').lower()[:80]
            if done(root, source, ident):
                continue
            audio = d / (ident + '.mp3')
            audio.write_bytes(zf.read(info))
            record(root, source, ident, audio, page_url=GRN_PAGE, download_url=GRN_ZIP, zip_member=info.filename,
                   zip_sha256=sha(z), title=Path(info.filename).stem, source_kind='direct_download', terms=GRN_TERMS)


def jesus_film(root):
    source, ident = 'jesus-film-kapampangan', 'jesus-film-kapampangan'
    d = root / source
    d.mkdir(parents=True, exist_ok=True)
    if done(root, source, ident):
        return
    audio = d / (ident + '.m4a')
    part = d / (ident + '.part.m4a')
    subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-i', JF_FILE, '-vn', '-c:a', 'copy', str(part)], check=True)
    part.replace(audio)
    record(root, source, ident, audio, page_url=JF_ITEM, download_url=JF_FILE, title='JESUS Film Kapampangan Language',
           source_kind='direct_download', note='audio stream copied from the 198 MB mp4 without re-encoding; video not kept', terms=JF_TERMS)


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for f in (grn, jesus_film):
        try:
            f(root)
        except Exception as e:  # keep the other source going
            print('FAILED', f.__name__, repr(e)[:300], flush=True)
