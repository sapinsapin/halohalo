"""CPU audio language ID with facebook/mms-lid-4017 (has pam, tgl, ilo, pag, eng) for snippet triage.

The shared Gemini key is on the free tier (20 requests per model per day, shared by several agents), so Gemini
cannot check hundreds of radio/podcast snippets. MMS-LID gives a first pass on dwnd's CPU; Gemini (pam_lid.py) then
confirms a few per source with a verbatim excerpt. Never uses the GPU: CUDA is hidden before torch is imported.

CUDA_VISIBLE_DEVICES= HF_HOME=<cache> nice -n 15 ~/chika-curation/.venv-batchasr/bin/python mms_lid.py SNIPPET_DIR OUT.jsonl
Recurses into SNIPPET_DIR for *.mp3; resumable (paths already in OUT.jsonl are skipped). Licence of the model:
CC BY-NC 4.0 (fine for private triage).
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification  # noqa: E402

MODEL = 'facebook/mms-lid-4017'
WATCH = ('pam', 'tgl', 'eng', 'ilo', 'pag', 'ceb', 'hil', 'bcl', 'war')


def load(path):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-i', str(path), '-ac', '1', '-ar', '16000',
                          '-f', 'f32le', '-'], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    torch.set_num_threads(int(os.environ.get('LID_THREADS', '6')))
    done = set()
    if out.exists():
        done = {json.loads(line)['path'] for line in out.read_text().splitlines() if line.strip()}
    fe = AutoFeatureExtractor.from_pretrained(MODEL)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL).eval()
    labels = model.config.id2label
    index = {v: int(k) for k, v in labels.items()}
    with out.open('a') as f:
        paths = [Path(d) / n for d, _, names in os.walk(root, followlinks=True) for n in names if n.endswith('.mp3')]
        for path in sorted(paths):
            rel = str(path.relative_to(root))
            if rel in done:
                continue
            try:
                audio = load(path)
                inputs = fe(audio, sampling_rate=16000, return_tensors='pt')
                with torch.inference_mode():
                    probs = torch.softmax(model(**inputs).logits[0], dim=-1)
                top = torch.topk(probs, 5)
                row = dict(path=rel, source=path.stem.rsplit('__', 1)[0], top=[(labels[int(i)], round(float(p), 4))
                           for p, i in zip(top.values, top.indices)],
                           **{f'p_{k}': round(float(probs[index[k]]), 4) for k in WATCH})
                row['lid'] = row['top'][0][0]
            except Exception as e:  # keep going
                row = dict(path=rel, error=str(e)[:300])
            f.write(json.dumps(row) + '\n')
            f.flush()
            print(rel, row.get('lid'), row.get('p_pam'), row.get('p_tgl'), row.get('error', ''), flush=True)


if __name__ == '__main__':
    main()
