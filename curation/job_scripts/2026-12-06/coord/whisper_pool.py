"""Trained-Whisper transcriber for a frozen ASR pool: the second transcriber beside the Gemini/Antigravity lanes.

The Gemini free tier drafts about 1 h of audio a day; the 500 h goal needs a transcriber that scales. This runs a
fine-tuned Whisper checkpoint over a frozen pool (remote-<lang>-asr-*/input.jsonl) with ``curation.asr_batch`` and
writes the same row contract (``asr_config.engine = local-batch``, draft, per-clip cache key), so its output sits
beside the Gemini results for the same pool and ``transcribed_ledger.py`` counts each clip once.

What it adds to ``python -m curation.asr_batch``:
  * the model can be a published revision (--model/--revision) or a local trained checkpoint directory
    (--checkpoint, e.g. a whisper-sota ``runs/<round>/sweep/<id>/best``), pinned by the SHA-256 of its weights;
  * --device cpu (CUDA hidden, own lock, N threads) as well as --device cuda;
  * the run input is the pool minus clips another Whisper run of this pool already finished, longest clips first:
    every clip costs one padded 30 s encoder pass, so long clips give the most hours per compute second;
  * --max-seconds and a STOP file end a run cleanly at a chunk boundary (status ``paused``); run it again to go on;
  * on CPU the decode length is capped by clip length (24 + 16 tokens per second of the longest clip in the batch,
    never above asr_batch's 440). About 3-4 % of clips make Whisper loop; uncapped, each loop and each of its up to
    five sampled retries runs to 440 tokens, which is seconds on the GPU but minutes on CPU. Real speech in the
    November runs stays under 30 characters (about 12 tokens) per second at the 99th percentile;
  * on CPU a clip whose output has become one phrase repeating (period up to 24 tokens over 32 tokens or more) is
    stopped at once, kept as text and flagged ``asr_decode.loop_stopped`` + ``repetition_unresolved``, and there
    are no sampled retries. Flagged clips do not count as transcribed in ``transcribed_ledger.py``; they are left
    for a GPU run with retries or for the Gemini lanes.

  * --cpu-autocast bfloat16 (CPU only) keeps float32 weights and runs the matrix products in bfloat16. On the GB10's
    Arm cores (bf16 and SVE2) that is 2.7x faster end to end: 16 Cebuano clips on 2 threads took 791 s in float32 and
    289 s with autocast; 12 of 16 drafts were identical and character agreement with float32 was 0.988 (lowest
    0.93). Loading the whole model in bfloat16 was 3.3x but drifted further (0.979, lowest 0.72), so it is not
    offered. The mode is part of asr_config (``autocast``), so these drafts have their own cache keys.
  * --cpu-autocast bfloat16-linear is the same for the encoder but decodes differently, because the token-by-token
    decode is not matrix-product work. Profiled per batch of 8 on the GB10 CPU: the encoder pass is about 25 s and
    each decoded token 0.8 s under autocast, of which a third is PyTorch's CPU attention kernel converting the
    cached cross-attention keys and values (8 x 1500 positions x 32 layers) out of bfloat16 at every token, and
    more goes to re-casting weights (autocast only caches cast weights under no_grad, not inference_mode). This
    mode gives the decoder's linear layers bfloat16 weights once and runs everything else in the decoder in
    float32: 0.5 s per token. 48 Cebuano clips of 2-25 s, 10 threads: float32 769 s, bfloat16 448 s,
    bfloat16-linear 364 s; against float32 it has 40 of 48 drafts identical and character agreement 0.997 (lowest
    0.97), bfloat16 39 of 48 and 0.997 (lowest 0.96).
    Not offered: a shorter encoder window for short clips. Cut to the clip length plus 1 s or 3 s, the published
    Kapampangan model added words (80 clips: 804 and 511 words against 451) and character agreement with its own
    full-window draft fell to 0.69 and 0.87. These models need the padded 30 s.
    Fixed 15 s and 10 s windows were tried on 64 Ilocano clips of 2-7 s on 2026-12-07 and rejected for the same
    reason (16 and 12 of 64 identical to the full-window draft, character agreement 0.89 and 0.91).
  * --device mps (an Apple GPU) loads float16 by default (--dtype) and keeps the CPU decode policy: the length cap,
    the loop stop and no sampled retries. ``mac_lane.py`` drives it on a Mac that pulls its audio from dwnd.

Layout: OUTPUT = <pool dir>/asr-<tag>/ with input.jsonl + selection.json (frozen run input), then the asr_batch
files plan.json, chunks/chunk-NNNNN.jsonl, worker.json and, when all chunks are done, manifest.jsonl + summary.json.

GPU rule (dwnd-01): the GB10 is reserved for TTS. Batch transcription on it needs the owner's explicit OK; pass the
date he gave it as --gb10-ok YYYY-MM-DD, run each slot through ~/work/chika-moss/gpu/gpu_job.sh (one job at a time
on ~/work/chika-moss/gpu.lock, TTS takes turns between slots) and post a board note first. CPU runs need no OK:
keep them niced with a modest --threads.

Usage (dwnd, cwd ~/chika-curation/repo):
  CPU:  HF_HUB_OFFLINE=1 nice -n 15 ~/chika-curation/.venv-batchasr/bin/python \
          curation/job_scripts/2026-12-06/coord/whisper_pool.py run --pool remote-ceb-asr-v5-v1 --tag r3-cpu \
          --language ceb --checkpoint ~/work/whisper-sota/runs/r3-ceb/sweep/sweep-20261204T095122/best \
          --device cpu --threads 8 --batch-size 8 --chunk-rows 64 --min-seconds 6
  GPU:  see whisper_gpu_slots.sh (one-hour slots).
  Stop: touch <pool dir>/asr-<tag>/STOP          Status: whisper_pool.py status --pool P --tag T
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

OUTPUTS = Path(os.path.expanduser('~/chika-curation/curation/outputs'))
REPO = Path(__file__).resolve().parents[4]
WINDOW_SECONDS = 30.0
CPU_AUTOCAST = ('bfloat16', 'bfloat16-linear')


class SlotOver(Exception):
    """Raised at a chunk boundary when the time budget is used or a STOP file exists."""


def atomic_json(path, data):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def checkpoint_identity(checkpoint, out):
    """SHA-256 of the checkpoint weights, cached in OUTPUT/checkpoint.json while size and mtime are unchanged."""
    weights = Path(checkpoint) / 'model.safetensors'
    st = weights.stat()
    cache = Path(out) / 'checkpoint.json'
    if cache.exists():
        old = json.loads(cache.read_text())
        if (old['path'], old['bytes'], old['mtime_ns']) == (str(weights), st.st_size, st.st_mtime_ns):
            return old['sha256']
    sha = file_sha256(weights)
    atomic_json(cache, {'path': str(weights), 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns, 'sha256': sha})
    return sha


def periodic_tail(ids, min_span=32, max_period=24):
    """True when a token list ends in one phrase repeating: some period k <= max_period holds over the last
    max(min_span, 3k) tokens. Speech does not do this; a stuck decoder does."""
    n = len(ids)
    for k in range(1, max_period + 1):
        span = max(min_span, 3 * k)
        if n >= span + k and ids[n - span:] == ids[n - span - k:n - k]:
            return True
    return False


def token_limit(config, audios, sample_rate=16000):
    """max_new_tokens for one batch: the config value, or less when the config caps tokens by clip length."""
    rate = config.get('max_new_tokens_per_second')
    if not rate:
        return config['max_new_tokens']
    longest = max(len(a) for a in audios) / sample_rate
    return max(1, min(config['max_new_tokens'], int(config.get('max_new_tokens_base', 0) + rate * longest)))


def run_config(ab, language, device, out, model=None, revision=None, checkpoint=None, whisper_language='tagalog',
               dtype=None, tokens_per_second=None, tokens_base=24, cpu_autocast=None):
    """asr_batch config. A published revision on CUDA gives exactly asr_batch.make_config (same cache keys as the
    earlier batch runs); CPU runs and local checkpoints are marked so their drafts are never confused with those."""
    if bool(checkpoint) == bool(model):
        raise ValueError('give either --checkpoint or --model with --revision')
    dtype = dtype or ('float16' if device == 'cuda' else 'float32')
    tokens = dict(ab.LANGUAGE_TOKENS)
    tokens.setdefault(language, whisper_language)
    if tokens[language] != whisper_language:
        raise ValueError(f'{language} is decoded with the {tokens[language]} token in asr_batch')
    if checkpoint:
        checkpoint = str(Path(checkpoint).expanduser().resolve())
        gen = Path(checkpoint) / 'generation_config.json'
        if gen.exists() and json.loads(gen.read_text()).get('language') not in (None, whisper_language):
            raise ValueError('checkpoint was trained with another language token')
        config = ab.make_config('local', '0' * 40, 'fil', dtype)  # borrow the validated decoding defaults
        config.update(model=checkpoint, revision='sha256:' + checkpoint_identity(checkpoint, out), language=language,
                      whisper_language=whisper_language)
    else:
        config = ab.make_config(model, revision, 'fil', dtype)
        config.update(language=language, whisper_language=whisper_language)
    if device != 'cuda':
        config['device'] = device
    if tokens_per_second is None:
        tokens_per_second = 0 if device == 'cuda' else 16
    if tokens_per_second:
        config.update(max_new_tokens_per_second=tokens_per_second, max_new_tokens_base=tokens_base)
    if device != 'cuda':  # cpu, mps: stop stuck decodes early and do not resample them (see the module docstring)
        config.update(loop_stop={'min_span': 32, 'max_period': 24}, fallback_temperatures=[])
    if cpu_autocast:
        if device != 'cpu' or cpu_autocast not in CPU_AUTOCAST:
            raise ValueError('cpu_autocast is one of %s, on cpu only' % ', '.join(CPU_AUTOCAST))
        config['autocast'] = cpu_autocast  # float32 weights, matrix products in bfloat16 (see the module docstring)
    return config


def jsonl(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield line


def build_input(pool_input, out, done_globs=(), min_seconds=0.0, max_rows=None, ids=None, order='longest-first',
                exclude_sources=()):
    """Freeze OUTPUT/input.jsonl once: pool rows up to 30 s, not yet done by another Whisper run, longest first."""
    out = Path(out)
    path, sel = out / 'input.jsonl', out / 'selection.json'
    if path.exists() and sel.exists():
        return json.loads(sel.read_text())
    done = set()
    for pattern in done_globs:
        for f in sorted(glob.glob(pattern)):
            if Path(f).resolve().parent.parent == out.resolve():
                continue
            for line in jsonl(f):
                try:
                    done.add(json.loads(line)['audio_sha256'])
                except ValueError:
                    pass
    keep, seen = [], set()
    c = {'pool_rows': 0, 'over_30s': 0, 'under_min_seconds': 0, 'done_by_other_whisper_run': 0, 'not_in_ids': 0,
         'duplicate_audio': 0, 'excluded_source': 0}
    for line in jsonl(pool_input):
        r = json.loads(line)
        d = float(r['duration'])
        c['pool_rows'] += 1
        if d > WINDOW_SECONDS:
            c['over_30s'] += 1
        elif ids is not None and r['id'] not in ids:
            c['not_in_ids'] += 1
        elif r.get('source_id') in exclude_sources:
            c['excluded_source'] += 1
        elif d < min_seconds:
            c['under_min_seconds'] += 1
        elif r['audio_sha256'] in done:
            c['done_by_other_whisper_run'] += 1
        elif r['audio_sha256'] in seen:
            c['duplicate_audio'] += 1
        else:
            seen.add(r['audio_sha256'])
            keep.append((d, line if line.endswith('\n') else line + '\n'))
    if order == 'longest-first':
        keep.sort(key=lambda x: -x[0])  # stable: pool order within equal durations
    if max_rows:
        keep = keep[:max_rows]
    if not keep:
        raise SystemExit('nothing to transcribe: every eligible clip of this pool is already done')
    tmp = out / 'input.jsonl.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.writelines(line for _, line in keep)
    tmp.replace(path)
    selection = dict(c, pool=str(pool_input), order=order, min_seconds=min_seconds,
                     exclude_sources=sorted(exclude_sources), selected_rows=len(keep),
                     selected_hours=round(sum(d for d, _ in keep) / 3600, 3), input_sha256=file_sha256(path))
    atomic_json(sel, selection)
    return selection


class Transcriber:
    """asr_batch.WhisperTranscriber for CPU or CUDA and for local checkpoints; loads on first use (inside the lock)."""

    def __init__(self, ab, config, device, threads):
        self.ab, self.config, self.device, self.threads, self.model = ab, config, device, threads, None

    def load(self):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        c = self.config
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available')
        if self.device == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('the Apple GPU (mps) is not available')
        if self.device == 'cpu':
            torch.set_num_threads(self.threads)
        kw = {} if c['revision'].startswith('sha256:') else {'revision': c['revision']}
        self.torch = torch
        self.processor = WhisperProcessor.from_pretrained(c['model'], **kw)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            c['model'], dtype=getattr(torch, c['dtype']), **kw).to(self.device).eval()
        if c.get('autocast') == 'bfloat16-linear':
            self.decoder_linears_to_bfloat16()

    def unload(self):
        """Give the memory back (a paused Mac lane); the next call loads the model again."""
        if self.model is not None:
            self.model = self.processor = None
            import gc
            gc.collect()
            if self.device == 'mps':
                self.torch.mps.empty_cache()

    def decoder_linears_to_bfloat16(self):
        """Give every linear layer of the decoder bfloat16 weights (cast once) with float32 in and out, so that the
        rest of the decoder (attention, layer norms, the residual stream) runs in float32 without autocast."""
        torch = self.torch

        class Bf16Linear(torch.nn.Module):
            def __init__(self, linear):
                super().__init__()
                cast = lambda t: torch.nn.Parameter(t.detach().to(torch.bfloat16), requires_grad=False)
                self.weight = cast(linear.weight)
                self.bias = None if linear.bias is None else cast(linear.bias)

            def forward(self, x):
                return torch.nn.functional.linear(x.to(torch.bfloat16), self.weight, self.bias).float()
        for layer in self.model.model.decoder.layers:
            for attention in (layer.self_attn, layer.encoder_attn):
                for name in ('q_proj', 'k_proj', 'v_proj', 'out_proj'):
                    setattr(attention, name, Bf16Linear(getattr(attention, name)))
            layer.fc1, layer.fc2 = Bf16Linear(layer.fc1), Bf16Linear(layer.fc2)
        self.model.proj_out = Bf16Linear(self.model.proj_out)  # a copy: the token embedding stays float32

    def _generate(self, inputs, mask, limit, **sampling):
        c = self.config
        loop = c.get('loop_stop')
        if loop:
            from transformers import StoppingCriteria, StoppingCriteriaList
            torch = self.torch

            class LoopStop(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return torch.tensor([periodic_tail(row, **loop) for row in input_ids.tolist()],
                                        dtype=torch.bool, device=input_ids.device)
            sampling = dict(sampling, stopping_criteria=StoppingCriteriaList([LoopStop()]))
        cast = c.get('autocast')
        decode = dict(attention_mask=mask, language=c['whisper_language'], task=c['task'], num_beams=c['num_beams'],
                      max_new_tokens=limit, return_timestamps=False, **sampling)
        if cast == 'bfloat16-linear':  # encoder under autocast, decoder as built by decoder_linears_to_bfloat16
            from transformers.modeling_outputs import BaseModelOutput
            with self.torch.inference_mode():
                with self.torch.autocast('cpu', dtype=self.torch.bfloat16):
                    encoded = self.model.model.encoder(inputs).last_hidden_state.float()
                ids = self.model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=encoded), **decode)
        else:
            with self.torch.inference_mode(), self.torch.autocast('cpu', dtype=self.torch.bfloat16,
                                                                  enabled=bool(cast)):
                ids = self.model.generate(inputs, **decode)
        self.loops = [False] * len(ids)
        if loop:
            special = set(self.processor.tokenizer.all_special_ids)
            self.loops = [periodic_tail([t for t in row if t not in special], **loop) for row in ids.tolist()]
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]

    def __call__(self, audios):
        if self.model is None:
            self.load()
        features = self.processor.feature_extractor(audios, sampling_rate=self.ab.SAMPLE_RATE, return_tensors='pt',
                                                    return_attention_mask=True)
        inputs = features.input_features.to(self.device, dtype=self.model.dtype)
        mask = features.attention_mask.to(self.device)
        limit = token_limit(self.config, audios, self.ab.SAMPLE_RATE)

        def regenerate(indices, temperature):
            self.torch.manual_seed(int(temperature * 1000))
            idx = self.torch.tensor(indices, device=self.device)
            return self._generate(inputs[idx], mask[idx], limit, do_sample=True, temperature=temperature)
        texts = self._generate(inputs, mask, limit)
        loops = list(self.loops)
        results = self.ab.with_fallback(texts, regenerate, self.config)
        for (_, meta), stuck in zip(results, loops):
            if stuck:
                meta.update(loop_stopped=True, repetition_unresolved=True)
        return results


def run_slot(ab, pool_input, out, config, device='cpu', threads=8, batch_size=8, chunk_rows=64, min_mem_gib=25.0,
             max_seconds=None, done_globs=(), min_seconds=0.0, max_rows=None, ids=None, order='longest-first',
             transcriber=None, audio_loader=None, clock=time.monotonic, note=None, exclude_sources=()):
    """One run (or one time-boxed slot) of a pool. Returns {'status': 'complete'|'paused', ...}."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    selection = build_input(pool_input, out, done_globs, min_seconds, max_rows, ids, order, exclude_sources)
    start = clock()

    def gate():  # asr_batch calls this before every chunk that is not done yet
        if (out / 'STOP').exists():
            raise SlotOver('STOP file present')
        if max_seconds is not None and clock() - start > max_seconds:
            raise SlotOver('time budget used')
        return ab.mem_available_gib()
    kw = {'audio_loader': audio_loader} if audio_loader else {}
    lock = ab.GPU_LOCK if device == 'cuda' else str(out / 'cpu.lock')
    try:
        summary = ab.run(out / 'input.jsonl', out, config, batch_size, chunk_rows, min_mem_gib,
                         transcriber=transcriber or Transcriber(ab, config, device, threads), gpu_lock=lock,
                         mem=gate, **kw)
        result = {'status': 'complete', 'rows': summary['rows'], 'transcribed': summary['transcribed'],
                  'empty': summary['empty'], 'audio_hours': round(summary['audio_hours'], 3)}
    except SlotOver as stop:
        state = json.loads((out / 'worker.json').read_text())
        state.update(status='paused', pause_reason=str(stop))
        state.pop('error', None)
        atomic_json(out / 'worker.json', state)
        result = {'status': 'paused', 'reason': str(stop), 'chunks_done': state['chunks_done'],
                  'chunks': state['chunks'], 'rows_done': state['rows_done']}
    result.update(selected_rows=selection['selected_rows'], selected_hours=selection['selected_hours'],
                  device=device)
    if note:
        state = json.loads((out / 'worker.json').read_text())
        state.update(note)
        atomic_json(out / 'worker.json', state)
    return result


def status(out):
    out = Path(out)
    state = json.loads((out / 'worker.json').read_text()) if (out / 'worker.json').exists() else {}
    rows = hours = empty = 0
    for f in sorted(glob.glob(str(out / 'chunks' / 'chunk-*.jsonl'))):
        for line in jsonl(f):
            r = json.loads(line)
            rows += 1
            empty += not r['sentence']
            hours += float(r['duration']) / 3600 if r['sentence'] else 0.0
    sel = json.loads((out / 'selection.json').read_text()) if (out / 'selection.json').exists() else {}
    return {'output': str(out), 'status': state.get('status'), 'pause_reason': state.get('pause_reason'),
            'error': state.get('error'), 'chunks_done': state.get('chunks_done'), 'chunks': state.get('chunks'),
            'rows_done': rows, 'empty': empty, 'transcribed_hours': round(hours, 3),
            'selected_rows': sel.get('selected_rows'), 'selected_hours': sel.get('selected_hours'),
            'slot_audio_seconds': state.get('audio_seconds'), 'slot_compute_seconds': state.get('compute_seconds')}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['run', 'status', 'audit'])
    p.add_argument('--pool', required=True, help='pool directory name under --outputs, e.g. remote-ceb-asr-v5-v1')
    p.add_argument('--tag', required=True, help='output is <pool>/asr-<tag>')
    p.add_argument('--outputs', default=str(OUTPUTS))
    p.add_argument('--output', help='write here instead of <pool>/asr-<tag> (sample tests)')
    p.add_argument('--language')
    p.add_argument('--model')
    p.add_argument('--revision')
    p.add_argument('--checkpoint')
    p.add_argument('--whisper-language', default='tagalog')
    p.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cpu',
                   help='mps = Apple GPU (a Mac lane, see mac_lane.py); decodes with the cpu policy')
    p.add_argument('--dtype', choices=['float16', 'float32'], help='default float16 on cuda, float32 elsewhere')
    p.add_argument('--gb10-ok', help='date (YYYY-MM-DD) of the owner\'s OK for batch ASR on the GB10; needed for cuda')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--chunk-rows', type=int, default=64)
    p.add_argument('--min-mem-gib', type=float, default=25.0)
    p.add_argument('--max-seconds', type=float)
    p.add_argument('--min-seconds', type=float, default=0.0, help='leave clips shorter than this for a later run')
    p.add_argument('--max-rows', type=int)
    p.add_argument('--ids-file', help='only these clip ids (one per line)')
    p.add_argument('--order', choices=['longest-first', 'pool'], default='longest-first')
    p.add_argument('--tokens-per-second', type=float,
                   help='cap decode length at 24 + this many tokens per second of clip (default 16 on cpu, 0 = off on cuda)')
    p.add_argument('--exclude-sources', default='', help='comma-separated source ids that are mostly another language')
    p.add_argument('--cpu-autocast', choices=CPU_AUTOCAST,
                   help='cpu only: bfloat16 = every matrix product in bfloat16 under autocast; bfloat16-linear = the '
                        'encoder the same way, in the decoder only the linear layers (the faster one, see the '
                        'docstring); recorded as asr_config.autocast')
    a = p.parse_args()
    pool = Path(a.outputs) / a.pool
    out = Path(a.output) if a.output else pool / f'asr-{a.tag}'
    if a.cmd == 'status':
        print(json.dumps(status(out), indent=2))
        return
    if a.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''  # before torch is imported
        os.environ.setdefault('OMP_NUM_THREADS', str(a.threads))
    elif a.device == 'cuda' and not a.gb10_ok:
        raise SystemExit('--device cuda needs --gb10-ok YYYY-MM-DD: the GB10 is reserved for TTS (see the docstring)')
    sys.path.insert(0, str(REPO))
    from curation import asr_batch as ab
    if a.cmd == 'audit':
        print(json.dumps(ab.audit(out / 'input.jsonl', out), indent=2))
        return
    if not a.language:
        raise SystemExit('--language is required')
    out.mkdir(parents=True, exist_ok=True)
    config = run_config(ab, a.language, a.device, out, a.model, a.revision, a.checkpoint, a.whisper_language,
                        dtype=a.dtype, tokens_per_second=a.tokens_per_second, cpu_autocast=a.cpu_autocast)
    ids = None
    if a.ids_file:
        ids = {line.strip() for line in open(a.ids_file) if line.strip()}
    note = {'device': a.device, 'gb10_ok': a.gb10_ok} if a.device == 'cuda' else {'device': a.device}
    result = run_slot(ab, pool / 'input.jsonl', out, config, a.device, a.threads, a.batch_size, a.chunk_rows,
                      a.min_mem_gib, a.max_seconds, [str(pool / 'asr*' / 'chunks' / 'chunk-*.jsonl')],
                      a.min_seconds, a.max_rows, ids, a.order, note=note,
                      exclude_sources=tuple(x for x in a.exclude_sources.split(',') if x))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
