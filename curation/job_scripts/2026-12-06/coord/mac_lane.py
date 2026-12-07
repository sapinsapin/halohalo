#!/usr/bin/env python3
"""A trained-Whisper lane on a Mac's GPU (Apple mps) for the frozen pools that live on dwnd-01.

The pools, their audio and the ledger stay on dwnd; the Mac only borrows clips:

  * prepare freezes the run's input on dwnd with whisper_pool.build_input (so clips another Whisper run finished
    are left out) in <pool>/asr-<tag>/ and copies input.jsonl and selection.json here;
  * run is whisper_pool.run_slot with --device mps. A helper thread fetches the audio of the next chunks from dwnd
    (tar over ssh, every file checked against its SHA-256), deletes it once the chunk is written, and copies each
    finished chunk back to <pool>/asr-<tag>/chunks/ on dwnd, where transcribed_ledger.py counts it like any run;
  * lane does prepare + run for several steps, one after another.

It is a guest on somebody's laptop. By default it decodes only while the Mac is on AC power and nobody has
touched the keyboard or trackpad for --idle-seconds (checked before every batch; after a minute of waiting it also
unloads the model, about 7 GB in float16). It also waits for ten minutes when the Mac starts swapping, and while
the disk has less than --min-free-gib. Stop it: touch <local run dir>/STOP (pauses at the next chunk) or kill the process; a
later run resumes at the first chunk that has no result file.

Give it steps the dwnd lanes reach last (their order is in whisper_cpu_plan.sh): a dwnd step that starts later
leaves out the clips this lane has already sent back, but not the ones it is still working on.

  mac_lane.py lane --language ilo --model sapinsapin/whisper-large-v3-pld-ilo-norm --revision <sha> \\
      --exclude-sources subtle-ilokano-traits remote-ilo-asr-rss-v2:pub-mps-a:6 remote-ilo-asr-rss-v2:pub-mps-b:3
"""
import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=10']
REMOTE_REPO = 'chika-curation/repo'                   # both relative to the home directory on dwnd
REMOTE_OUTPUTS = 'chika-curation/curation/outputs'


def log(*parts):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), *parts, flush=True)


def attempt(run, what, tries=8, wait=20):
    """The link to dwnd drops often: try again a few times before giving up."""
    for n in range(1, tries + 1):
        try:
            return run()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError) as exc:
            log(f'{what}: try {n} of {tries} failed: {type(exc).__name__} {str(exc)[:160]}')
            if n == tries:
                raise
            time.sleep(wait)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def chunks_of(input_path, chunk_rows):
    """The chunks asr_batch.freeze_plan makes of this input: rows in file order, chunk_rows at a time."""
    with open(input_path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [rows[i:i + chunk_rows] for i in range(0, len(rows), chunk_rows)]


def local_audio(cache, row):
    return Path(cache) / os.path.basename(row['audio_path'])


def idle_seconds():
    """Seconds since the last keyboard or pointer input on this Mac (0 = in use, also when it cannot be read)."""
    try:
        out = subprocess.run(['ioreg', '-c', 'IOHIDSystem', '-d', '4'], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if 'HIDIdleTime' in line:
                return int(line.split('=')[-1].strip()) / 1e9
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return 0.0


def on_ac_power():
    try:
        return 'AC Power' in subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return True


def swapouts_mb():
    """Megabytes this Mac has written to swap since boot (0 if it cannot be read)."""
    try:
        out = subprocess.run(['vm_stat'], capture_output=True, text=True, timeout=10).stdout
        page = int(out.split('page size of')[1].split()[0])
        for line in out.splitlines():
            if line.startswith('Swapouts'):
                return int(line.split(':')[1].strip().rstrip('.')) * page / 2 ** 20
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        pass
    return 0.0


class SwapWatch:
    """True for hold seconds after the Mac wrote more than limit_mb to swap between two looks: memory is short,
    so the lane should wait (and, waiting, unload its model)."""

    def __init__(self, limit_mb=256.0, hold=600.0, read=swapouts_mb, clock=time.monotonic):
        self.limit_mb, self.hold, self.read, self.clock = limit_mb, hold, read, clock
        self.last, self.until = read(), None

    def __call__(self):
        now, value = self.clock(), self.read()
        if value - self.last > self.limit_mb:
            self.until = now + self.hold
        self.last = value
        return self.until is not None and now < self.until


def allowed(idle_min, need_ac, min_free_gib, where, idle=idle_seconds, ac=on_ac_power, free=None, swapping=None):
    """None if the lane may decode now, else the reason it has to wait."""
    free = free or (lambda: shutil.disk_usage(where).free / 2 ** 30)
    if free() < min_free_gib:
        return f'less than {min_free_gib:g} GiB free on disk'
    if swapping is not None and swapping():
        return 'the Mac is short of memory (swapping)'
    if need_ac and not ac():
        return 'on battery'
    if idle_min and idle() < idle_min:
        return 'the Mac is in use'
    return None


class Polite:
    """Wraps a transcriber: before every batch, wait until the lane is allowed to use the GPU. A wait longer than
    unload_after seconds also gives the model's memory back; it is loaded again when the wait ends."""

    def __init__(self, inner, check, sleep=time.sleep, poll=10, unload_after=60):
        self.inner, self.check, self.sleep, self.poll, self.unload_after = inner, check, sleep, poll, unload_after
        self.waited = 0.0

    def __call__(self, audios):
        reason = self.check()
        if reason:
            log('waiting:', reason)
            start, slept, unloaded = time.monotonic(), 0, False
            while self.check():
                self.sleep(self.poll)
                slept += self.poll
                if not unloaded and slept >= self.unload_after and hasattr(self.inner, 'unload'):
                    self.inner.unload()
                    unloaded = True
            self.waited += time.monotonic() - start
            log('resuming after %.0f s%s' % (time.monotonic() - start, ', model was unloaded' if unloaded else ''))
        return self.inner(audios)


class Feeder(threading.Thread):
    """Keeps the audio of the next chunks in the cache and sends finished chunks back to dwnd."""

    def __init__(self, out, cache, remote, remote_out, chunk_rows, ahead=3):
        super().__init__(daemon=True)
        self.out, self.cache, self.remote, self.remote_out = Path(out), Path(cache), remote, remote_out
        self.chunks, self.ahead = chunks_of(self.out / 'input.jsonl', chunk_rows), ahead
        self.stop_flag, self.error, self.pushed, self.cleaned = threading.Event(), None, set(), set()
        self.cache.mkdir(parents=True, exist_ok=True)

    def result(self, n):
        return self.out / 'chunks' / f'chunk-{n:05d}.jsonl'

    def fetch(self, rows):
        missing = [r for r in rows if not local_audio(self.cache, r).exists()]
        if not missing:
            return
        tmp = self.cache / '.incoming'
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        names = '\n'.join(r['audio_path'] for r in missing) + '\n'
        # GNU tar on dwnd: file names only (no directories), list on stdin
        remote = "tar -cf - --transform 's,.*/,,' -T -"
        with open(tmp / 'audio.tar', 'wb') as f:
            subprocess.run(SSH + [self.remote, remote], input=names.encode(), stdout=f, stderr=subprocess.PIPE,
                           check=True, timeout=1800)
        subprocess.run(['tar', '-xf', str(tmp / 'audio.tar'), '-C', str(tmp)], check=True)
        for r in missing:
            got = tmp / os.path.basename(r['audio_path'])
            if not got.exists() or file_sha256(got) != r['audio_sha256']:
                raise ValueError(f"fetched audio missing or checksum mismatch: {r['id']}")
        for r in missing:
            os.replace(tmp / os.path.basename(r['audio_path']), local_audio(self.cache, r))
        shutil.rmtree(tmp, ignore_errors=True)

    def push(self, done):
        files = [str(self.result(n)) for n in sorted(done - self.pushed)]
        if not files:
            return
        extra = [str(self.out / name) for name in ('plan.json', 'worker.json') if (self.out / name).exists()]
        subprocess.run(['rsync', '-az', '-e', ' '.join(SSH)] + files + [f'{self.remote}:{self.remote_out}/chunks/'],
                       check=True, timeout=900)
        if extra:
            subprocess.run(['rsync', '-az', '-e', ' '.join(SSH)] + extra + [f'{self.remote}:{self.remote_out}/'],
                           check=True, timeout=300)
        self.pushed |= done

    def step(self):
        done = {n for n in range(len(self.chunks)) if self.result(n).exists()}
        for n in sorted(done - self.cleaned):  # audio of written chunks is no longer needed
            for r in self.chunks[n]:
                local_audio(self.cache, r).unlink(missing_ok=True)
            self.cleaned.add(n)
        for n in [n for n in range(len(self.chunks)) if n not in done][:self.ahead]:
            attempt(lambda: self.fetch(self.chunks[n]), f'fetch chunk {n}')
        attempt(lambda: self.push(done), 'push results')
        return len(done) == len(self.chunks)

    def run(self):
        try:
            while not self.stop_flag.is_set():
                if self.step():
                    break
                self.stop_flag.wait(3)
        except BaseException as exc:  # the loader sees this and stops the run
            self.error = exc
            log('feeder stopped:', type(exc).__name__, str(exc)[:300])

    def finish(self):
        self.stop_flag.set()
        self.join(timeout=3600)
        done = {n for n in range(len(self.chunks)) if self.result(n).exists()}
        attempt(lambda: self.push(done), 'final push')


def make_loader(ab, feeder, cache, timeout=3600):
    def loader(row, path_map=()):
        path, start = local_audio(cache, row), time.monotonic()
        while not path.exists():
            if feeder.error is not None:
                raise RuntimeError(f'audio fetch failed: {feeder.error}')
            if time.monotonic() - start > timeout:
                raise RuntimeError(f"audio for {row['id']} did not arrive in {timeout} s")
            time.sleep(0.5)
        return ab.load_audio(row, ((os.path.dirname(row['audio_path']) + '/', str(cache) + '/'),))
    return loader


def prepare(a, pool, tag, min_seconds):
    """Freeze the input on dwnd and copy it here (None if no clip is left). An existing selection is kept."""
    out = Path(a.root) / 'runs' / pool / f'asr-{tag}'
    if (out / 'input.jsonl').exists() and (out / 'selection.json').exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    remote_out = f'{REMOTE_OUTPUTS}/{pool}/asr-{tag}'
    code = (
        'import json, os, sys\n'
        f'repo = os.path.expanduser("~/" + {REMOTE_REPO!r}); sys.path.insert(0, repo + "/curation/job_scripts/2026-12-06/coord")\n'
        'import whisper_pool as wp\n'
        'from pathlib import Path\n'
        f'pool = Path(os.path.expanduser("~/" + {REMOTE_OUTPUTS!r})) / {pool!r}\n'
        f'out = pool / {"asr-" + tag!r}\n'
        '(out / "chunks").mkdir(parents=True, exist_ok=True)\n'
        'try:\n'
        f'    sel = wp.build_input(pool / "input.jsonl", out, [str(pool / "asr*" / "chunks" / "chunk-*.jsonl")], {float(min_seconds)!r},'
        f' exclude_sources={tuple(x for x in a.exclude_sources.split(",") if x)!r})\n'
        '    (out / "MAC_LANE").write_text("this run is decoded on a Mac (mac_lane.py); chunks arrive by rsync\\n")\n'
        'except SystemExit as stop:\n'
        '    (out / "chunks").rmdir(); out.rmdir()\n'
        '    sel = {"nothing_left": str(stop)}\n'
        'print(json.dumps(sel))\n')
    done = attempt(lambda: subprocess.run(SSH + [a.remote, 'python3 -'], input=code, capture_output=True, text=True,
                                          check=True, timeout=1800), f'freeze {pool} {tag} on {a.remote}')
    log('selection', done.stdout.strip()[-400:])
    if 'nothing_left' in json.loads(done.stdout.strip().splitlines()[-1]):
        out.rmdir()
        return None
    for name in ('selection.json', 'input.jsonl'):
        attempt(lambda: subprocess.run(['rsync', '-az', '-e', ' '.join(SSH), f'{a.remote}:{remote_out}/{name}',
                                        str(out) + '/'], check=True, timeout=3600), f'copy {name}')
    selection = json.loads((out / 'selection.json').read_text())
    if file_sha256(out / 'input.jsonl') != selection['input_sha256']:
        raise SystemExit('input.jsonl does not match its selection')
    return out


def run(a, pool, tag, out):
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('HF_HUB_CACHE', str(Path(a.root) / 'hf-cache'))
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(HERE))
    from curation import asr_batch as ab
    import whisper_pool as wp
    config = wp.run_config(ab, a.language, 'mps', out, a.model, a.revision, a.checkpoint, a.whisper_language,
                           dtype=a.dtype)
    cache = Path(a.root) / 'audio-cache' / pool / tag
    feeder = Feeder(out, cache, a.remote, f'{REMOTE_OUTPUTS}/{pool}/asr-{tag}', a.chunk_rows)
    watch = SwapWatch()
    check = lambda: allowed(a.idle_seconds, not a.on_battery_too, a.min_free_gib, a.root, swapping=watch)
    transcriber = Polite(wp.Transcriber(ab, config, 'mps', 4), check)
    feeder.start()
    try:
        result = wp.run_slot(ab, out / 'input.jsonl', out, config, 'mps', 4, a.batch_size, a.chunk_rows, 0.0,
                             a.max_seconds, transcriber=transcriber, audio_loader=make_loader(ab, feeder, cache),
                             note={'device': 'mps', 'host': 'mac'})
    finally:
        feeder.finish()
        shutil.rmtree(cache, ignore_errors=True)
    result['waited_seconds'] = round(transcriber.waited)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['lane', 'prepare'])
    p.add_argument('steps', nargs='+', help='<pool>:<tag>:<min_seconds>, e.g. remote-ilo-asr-rss-v2:pub-mps-a:6')
    p.add_argument('--root', default=str(REPO / 'curation' / 'outputs' / 'whisper-mac'),
                   help='local folder for runs, the audio cache and the model cache')
    p.add_argument('--remote', default='dwnd')
    p.add_argument('--language', required=True)
    p.add_argument('--model')
    p.add_argument('--revision')
    p.add_argument('--checkpoint')
    p.add_argument('--whisper-language', default='tagalog')
    p.add_argument('--dtype', choices=['float16', 'float32'], default='float16')
    p.add_argument('--exclude-sources', default='')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--chunk-rows', type=int, default=64)
    p.add_argument('--max-seconds', type=float, help='time budget for each step (pauses at a chunk boundary)')
    p.add_argument('--idle-seconds', type=float, default=300.0,
                   help='decode only after this long without keyboard or pointer input (0 = also while in use)')
    p.add_argument('--on-battery-too', action='store_true', help='also decode on battery')
    p.add_argument('--min-free-gib', type=float, default=10.0)
    a = p.parse_args()
    for step in a.steps:
        pool, tag, min_seconds = step.split(':')
        log('step', step)
        out = prepare(a, pool, tag, min_seconds)
        if out is None:
            log('step', step, 'has nothing left')
        if out is None or a.cmd == 'prepare':
            continue
        result = run(a, pool, tag, out)
        log('step', step, 'ended', json.dumps(result))
        if result['status'] != 'complete':
            break


if __name__ == '__main__':
    main()
