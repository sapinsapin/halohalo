"""Bounded public radio capture, with source provenance and recoverable status.

python -m curation.acquire_radio --station bombo-iloilo --seconds 1800
Each invocation records a new UTC interval; it does not resume a missing live interval.
No ASR, upload or rights clearance is implied by a successful capture.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

STATIONS = {
    'bombo-vigan': ('https://stream.zenolive.com/ebcyau9nz9duv', 'https://www.bomboradyo.com/live-stream'),
    'rmn-iloilo': ('https://us1.amfmph.com/ssl/rmniloilo?mp=%2Fstream', 'https://onlineradio.ph/934-rmn-bacolod.html'),
    'rmn-bacolod': ('http://us2.amfmph.com:8848/live', 'https://onlineradio.ph/934-rmn-bacolod.html'),
    'bombo-iloilo': ('https://stream.zenolive.com/gzudz59nz9duv', 'https://www.bomboradyo.com/live-stream'),
    'bombo-bacolod': ('https://stream.zenolive.com/wg8yn4cnz9duv', 'https://www.bomboradyo.com/live-stream'),
    'bombo-roxas': ('https://stream.zenolive.com/gngddnapz9duv', 'https://www.bomboradyo.com/live-stream'),
    # Candidates added 2026-11-25 (curation/source_candidates_2026-11-25.json). Language unverified: run a short
    # daytime capture and check the audio before any long capture. Keep one output root per provisional language.
    'brigada-naga': ('http://18.141.67.248:8052/stream/1/', 'https://www.radio-browser.info/'),  # bik, Brigada News FM Naga
    'brigada-daet': ('http://18.141.67.248:8046/stream/1/', 'https://www.radio-browser.info/'),  # bik, Brigada News FM Daet
    'idol-fm-naga': ('https://edge.mixlr.com/channel/gtqpn', 'https://www.radio-browser.info/'),  # bik, Idol FM 105.5 Naga
    'radyo-gwapito-naga': ('https://stream.zeno.fm/b1vknfz1yedvv', 'https://www.radio-browser.info/'),  # bik, Radyo Gwapito 105.5 Naga
    'bicol-star-teleradyo': ('https://stream.zeno.fm/mtrvvy0grtvvv', 'https://www.radio-browser.info/'),  # bik, Bicol Star Teleradyo
    'radyo-oragon-catanduanes': ('https://stream.zeno.fm/cx17fn5p6x8uv', 'https://www.radio-browser.info/'),  # bik, Radyo Oragon Catanduanes
    'dwaq-good-news-legazpi': ('https://stream.zeno.fm/ffujhplczsstv', 'https://www.radio-browser.info/'),  # bik, DWAQ Good News Radio Legazpi
    'aksyon-radyo-iloilo': ('http://148.251.43.149:8213/stream', 'https://www.radio-browser.info/'),  # hil, Aksyon Radyo Iloilo DYOK 720
    'brigada-bacolod': ('http://18.141.67.248:8038/stream/1/', 'https://www.radio-browser.info/'),  # hil, Brigada News FM Bacolod
    'brigada-roxas': ('http://18.141.67.248:8076/stream/1/', 'https://www.radio-browser.info/'),  # hil, Brigada News FM Roxas
    'rpn-dykb-bacolod': ('http://88.198.70.25:8251/stream', 'https://www.radio-browser.info/'),  # hil, RPN DYKB Radyo Ronda Bacolod
    'adg-iloilo': ('http://us1.amfmph.com:8810/live', 'https://www.radio-browser.info/'),  # hil, ADG Iloilo AM 1053
    'radyo-bandera-iloilo': ('http://209.126.124.126:8647/stream', 'https://www.radio-browser.info/'),  # hil, Radyo Bandera Sweet FM Iloilo
    'radyo-bandera-bacolod': ('http://209.126.124.126:8572/stream', 'https://www.radio-browser.info/'),  # hil, Radyo Bandera Sweet FM Bacolod
    'radyo-bandera-capiz': ('http://209.126.124.126:8584/stream', 'https://www.radio-browser.info/'),  # hil, Radyo Bandera Sweet FM Capiz
    'aksyon-radyo-laoag': ('http://5.9.13.39:8136/stream', 'https://www.radio-browser.info/'),  # ilo, Aksyon Radyo Laoag
    'aksyon-radyo-la-union': ('http://176.9.76.61:8004/stream', 'https://www.radio-browser.info/'),  # ilo, Aksyon Radyo La Union
    'brigada-cauayan': ('http://18.141.67.248:8044/stream/1/', 'https://www.radio-browser.info/'),  # ilo, Brigada News FM Cauayan
    'rpn-dzbs-baguio': ('http://88.198.70.25:8169/stream', 'https://www.radio-browser.info/'),  # ilo, RPN DZBS Baguio
    'amianan-laoag': ('https://stream.zeno.fm/vkm1e1y2f3quv', 'https://www.radio-browser.info/'),  # ilo, Amianan Broadcasting Network 96.5 Laoag
    'rmn-dyhp-cebu': ('https://de3.amfmph.com/ssl/rmncebu?mp=/stream', 'https://www.radio-browser.info/'),  # ceb, DYHP RMN Cebu 612
    'aksyon-radyo-cebu': ('http://5.9.13.39:8110/stream', 'https://www.radio-browser.info/'),  # ceb, Aksyon Radyo Cebu DYRC
    'aksyon-radyo-davao': ('http://5.9.13.39:8140/stream', 'https://www.radio-browser.info/'),  # ceb, Aksyon Radyo Davao
    'brigada-cebu': ('http://18.141.67.248:8026/stream/1/', 'https://www.radio-browser.info/'),  # ceb, Brigada News FM Cebu
    'brigada-davao': ('http://18.141.67.248:8004/stream/1/', 'https://www.radio-browser.info/'),  # ceb, Brigada News FM Davao
    'rpn-dykc-cebu': ('http://88.198.70.25:8236/stream', 'https://www.radio-browser.info/'),  # ceb, RPN DYKC Cebu 675
    'rmn-dxdc-davao': ('https://livestream.rmn.ph/dxdcdavao', 'https://www.radio-browser.info/'),  # ceb, RMN DXDC Davao 621
    'dywc-dumaguete': ('https://stream.zeno.fm/y44vjussapdvv', 'https://www.radio-browser.info/'),  # ceb, DYWC Radyo Bandilyo Dumaguete
    'dytr-bohol': ('https://stream.zeno.fm/gg1zav3tnywuv', 'https://www.radio-browser.info/'),  # ceb, DYTR Bohol
    'radyo-pilipinas-1': ('http://58.97.187.52:8000/rp1', 'https://www.radio-browser.info/'),  # fil, Radyo Pilipinas 1 DZRB 738
    'dzrh': ('https://azura.dzrh.com.ph/listen/dzrh_manila/radio.mp3', 'https://www.radio-browser.info/'),  # fil, DZRH Manila
}

# Provisional language per station; stations not listed are Hiligaynon candidates. Verify from audio.
LANGUAGES = {
    **dict.fromkeys(('bombo-vigan aksyon-radyo-laoag aksyon-radyo-la-union brigada-cauayan rpn-dzbs-baguio '
                     'amianan-laoag').split(), 'ilo'),
    **dict.fromkeys(('brigada-naga brigada-daet idol-fm-naga radyo-gwapito-naga bicol-star-teleradyo '
                     'radyo-oragon-catanduanes dwaq-good-news-legazpi').split(), 'bik'),
    **dict.fromkeys(('rmn-dyhp-cebu aksyon-radyo-cebu aksyon-radyo-davao brigada-cebu brigada-davao rpn-dykc-cebu '
                     'rmn-dxdc-davao dywc-dumaguete dytr-bohol').split(), 'ceb'),
    **dict.fromkeys('radyo-pilipinas-1 dzrh'.split(), 'fil'),
}


USER_AGENT = 'curl/8.5.0'


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def capture(station, seconds, root, min_free_gib=25):
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < min_free_gib * 2**30:
        raise RuntimeError('Free disk below capture floor')
    url, source_page = STATIONS[station]
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    directory = root / station / stamp
    directory.mkdir(parents=True, exist_ok=False)
    # Matroska survives interrupted writes; preserve original audio codec/sample rate.
    audio = directory / 'capture.mka'
    status_path = directory / 'status.json'
    status = dict(id=f'{station}:{stamp}', station=station, source_url=url,
                  source_page=source_page, source_kind='live_radio',
                  started_at=now(), requested_seconds=seconds, runner_pid=os.getpid(),
                  candidate_language=LANGUAGES.get(station, 'hil'), language_verified=False, code_switching_expected=True,
                  rights={'training':'unknown','commercial':'unknown','redistribution':'unknown'},
                  transcript_status='not_started', state='starting', audio_path=str(audio.resolve()))
    atomic(status_path, status)
    # Several Shoutcast hosts (amfmph, Radyo Bandera) refuse ffmpeg's default "Lavf" agent and zeno.fm refuses browser
    # agents; a curl agent works for all stations tested on 2026-11-28.
    command = ['ffmpeg', '-hide_banner', '-nostdin', '-loglevel', 'warning', '-user_agent', USER_AGENT,
               '-fflags', '+discardcorrupt', '-rw_timeout', '20000000', '-i', url, '-t', str(seconds),
               '-map', '0:a:0', '-vn', '-c:a', 'copy', '-f', 'matroska', str(audio)]
    reason = None
    with (directory / 'ffmpeg.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        status.update(state='recording', ffmpeg_pid=process.pid)
        atomic(status_path, status)
        began = time.monotonic()
        deadline = began + seconds + 60
        def stop(signum, frame):
            nonlocal reason
            reason = 'signal_' + str(signum)
            process.terminate()
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            while process.poll() is None:
                if time.monotonic() - began > 90 and (not audio.exists() or not audio.stat().st_size):
                    reason = 'no_audio_timeout'; process.terminate(); break
                if shutil.disk_usage(root).free < min_free_gib * 2**30:
                    reason = 'disk_floor'; process.terminate(); break
                if time.monotonic() > deadline:
                    reason = 'wall_timeout'; process.terminate(); break
                status.update(heartbeat_at=now(), bytes=audio.stat().st_size if audio.exists() else 0)
                atomic(status_path, status)
                time.sleep(5)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        except BaseException:
            process.terminate()
            process.wait(timeout=15)
            raise
    status.update(ended_at=now(), returncode=process.returncode, stop_reason=reason)
    if audio.exists() and audio.stat().st_size:
        result = subprocess.run(['ffprobe','-v','error','-show_format','-show_streams','-of','json',str(audio)],capture_output=True,text=True,timeout=30)
        if result.returncode == 0:
            probe = json.loads(result.stdout)
            atomic(directory / 'ffprobe.json', probe)
            duration = float(probe['format'].get('duration',0))
            h=hashlib.sha256()
            with audio.open('rb') as f:
                for data in iter(lambda:f.read(1024*1024),b''): h.update(data)
            status.update(duration=duration, audio_sha256=h.hexdigest(), bytes=audio.stat().st_size,
                          state='acquired' if process.returncode == 0 and duration >= seconds-2 else 'partial')
        else:
            status.update(state='failed', probe_error=result.stderr[-2000:])
    else:
        status['state']='failed'
    atomic(status_path, status)
    print(json.dumps(status), flush=True)
    return status


def load_stations(path):
    """Add stations from a JSON list of {id, url, source_page, language}; one file per language keeps ownership clear."""
    for row in json.loads(Path(path).read_text()):
        if row['id'] in STATIONS and STATIONS[row['id']][0] != row['url']:
            raise ValueError(f"{path}: station {row['id']} already registered with another URL")
        STATIONS[row['id']] = (row['url'], row.get('source_page', ''))
        LANGUAGES[row['id']] = row['language']


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--station',required=True)
    p.add_argument('--stations-file',type=Path,action='append',default=[],
                   help='extra stations, JSON list of {id, url, source_page, language}; may repeat')
    p.add_argument('--seconds',type=int,default=1800)
    p.add_argument('--output',type=Path,default=Path('curation/outputs/radio'))
    p.add_argument('--min-free-gib',type=float,default=25)
    a=p.parse_args()
    for path in a.stations_file: load_stations(path)
    if a.station not in STATIONS: p.error(f'unknown station {a.station}; known: {", ".join(sorted(STATIONS))}')
    if not 1 <= a.seconds <= 86400: p.error('--seconds must be between 1 and 86400')
    status=capture(a.station,a.seconds,a.output,a.min_free_gib)
    raise SystemExit(0 if status['state']=='acquired' else 1)

if __name__=='__main__': main()
