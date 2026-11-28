"""Cut three 30 s snippets from each finished radio test capture (read-only input) into OUT as 16 kHz mono Opus.

python3 radio_snippets.py --out DIR CAPTURE_ROOT [CAPTURE_ROOT ...]
CAPTURE_ROOT holds <station>/<stamp>/{capture.mka,status.json}. Writes DIR/<station>__<stamp>__<k>.ogg and DIR/index.json.
Snippets sit at 10%, 45% and 80% of the measured duration (or fewer for short captures). CPU only.
"""
import argparse, hashlib, json, subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--seconds', type=float, default=30)
p.add_argument('roots', nargs='+', type=Path)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
index = []
for root in a.roots:
    for st in sorted(root.glob('*/*/status.json')):
        s = json.loads(st.read_text())
        audio = st.parent / 'capture.mka'
        dur = float(s.get('duration') or 0)
        row = dict(station=s['station'], stamp=st.parent.name, state=s['state'], duration=dur,
                   started_at=s['started_at'], source_url=s['source_url'], capture=str(audio),
                   capture_sha256=s.get('audio_sha256'), snippets=[])
        if s['state'] not in ('acquired', 'partial') or dur < 5:
            index.append(row); continue
        n = 3 if dur >= 3 * a.seconds + 20 else max(1, int(dur // a.seconds))
        fracs = [0.10, 0.45, 0.80][:n] if n == 3 else [i / n for i in range(n)]
        for k, f in enumerate(fracs):
            start = max(0.0, min(dur - a.seconds, f * dur))
            name = f"{s['station']}__{st.parent.name}__{k}.ogg"
            dst = a.out / name
            if not dst.exists():
                subprocess.run(['nice', '-n', '15', 'ffmpeg', '-nostdin', '-loglevel', 'error', '-ss', f'{start:.2f}',
                                '-t', str(a.seconds), '-i', str(audio), '-ac', '1', '-ar', '16000', '-c:a', 'libopus',
                                '-b:a', '24k', str(dst) + '.tmp.ogg'], check=True)
                Path(str(dst) + '.tmp.ogg').replace(dst)
            row['snippets'].append(dict(file=name, start=round(start, 2), seconds=a.seconds,
                                        sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
        index.append(row)
(a.out / 'index.json').write_text(json.dumps(index, indent=1) + '\n')
print(json.dumps([(r['station'], r['state'], round(r['duration']), len(r['snippets'])) for r in index]))
