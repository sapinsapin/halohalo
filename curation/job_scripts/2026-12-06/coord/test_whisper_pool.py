"""Tests for whisper_pool.py with a fake model (no torch). Run on dwnd from the repo root:
  ~/chika-curation/.venv-batchasr/bin/python -m unittest curation/job_scripts/2026-12-06/coord/test_whisper_pool.py
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from curation import asr_batch as ab  # noqa: E402
from curation.schema import VERSION, digest  # noqa: E402

spec = importlib.util.spec_from_file_location('whisper_pool', HERE / 'whisper_pool.py')
wp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wp)
spec = importlib.util.spec_from_file_location('transcribed_ledger', HERE / 'transcribed_ledger.py')
ledger = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ledger)

REV = 'b' * 40


class FakeModel:
    def __init__(self, empty=()):
        self.seen, self.empty = [], set(empty)

    def __call__(self, audios):
        self.seen += [len(a) for a in audios]
        return ['' if len(a) in self.empty else f'pulong {len(a)}' for a in audios]


class WhisperPoolTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.pool = self.root / 'remote-ceb-asr-x-v1'
        self.pool.mkdir()
        self.rows = []
        for i, seconds in enumerate([1.0, 8.0, 0.5, 12.0, 31.0, 6.0, 3.0]):
            wav = self.root / f'a{i}.wav'
            data = np.full(int(seconds * 16000), i, dtype='int16')  # distinct content, distinct sha
            sf.write(wav, data, 16000, subtype='PCM_16')
            self.rows.append(dict(
                schema_version=VERSION, id=f'r{i}', source_id='s', recording_id='rec', audio_path=str(wav),
                audio_sha256=digest(wav), sentence='', prompt=None, text_is_prompt=False, language='ceb',
                languages=['ceb'], speech_type='unknown', speaker_id='', duration=seconds, num_words=0,
                split='unassigned', review_status='draft',
                rights={k: 'unknown' for k in ('training', 'commercial', 'redistribution')},
                provenance={'source_url': 'u'}, asr_status='pending'))
        (self.pool / 'input.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in self.rows))
        self.globs = [str(self.pool / 'asr*' / 'chunks' / 'chunk-*.jsonl')]

    def config(self, out, device='cpu', **kw):
        return wp.run_config(ab, 'ceb', device, out, **(kw or {'model': 'sapinsapin/m', 'revision': REV}))

    def slot(self, tag, model, **kw):
        out = self.pool / f'asr-{tag}'
        out.mkdir(exist_ok=True)
        kw.setdefault('config', self.config(out))
        return out, wp.run_slot(ab, self.pool / 'input.jsonl', out, kw.pop('config'), batch_size=2, chunk_rows=2,
                                min_mem_gib=0, done_globs=self.globs, transcriber=model, **kw)

    def ids(self, out):
        return [json.loads(l)['id'] for l in (out / 'input.jsonl').read_text().splitlines()]

    def test_longest_first_and_over_30s_left_out(self):
        out, res = self.slot('a', FakeModel())
        self.assertEqual(self.ids(out), ['r3', 'r1', 'r5', 'r6', 'r0', 'r2'])  # 31 s clip r4 never enters
        self.assertEqual((res['status'], res['rows'], res['selected_rows']), ('complete', 6, 6))
        sel = json.loads((out / 'selection.json').read_text())
        self.assertEqual((sel['over_30s'], sel['pool_rows']), (1, 7))
        audit = ab.audit(out / 'input.jsonl', out)
        self.assertEqual(audit['rows'], 6)
        row = json.loads((out / 'manifest.jsonl').read_text().splitlines()[0])
        self.assertEqual(row['provenance']['asr_config']['device'], 'cpu')
        self.assertEqual(row['provenance']['asr_config']['dtype'], 'float32')
        self.assertEqual(row['provenance']['asr_config']['max_new_tokens_per_second'], 16)
        self.assertEqual((row['review_status'], row['asr_status']), ('draft', 'transcribed'))

    def test_time_budget_pauses_at_a_chunk_boundary_and_resumes(self):
        ticks = iter([0, 0, 100, 100, 100, 100])  # start, chunk 0 gate, then over budget

        out, res = self.slot('b', FakeModel(), max_seconds=50, clock=lambda: next(ticks))
        self.assertEqual((res['status'], res['chunks_done'], res['chunks']), ('paused', 1, 3))
        state = json.loads((out / 'worker.json').read_text())
        self.assertEqual((state['status'], state['pause_reason']), ('paused', 'time budget used'))
        self.assertNotIn('error', state)
        self.assertFalse((out / 'manifest.jsonl').exists())
        model = FakeModel()
        out, res = self.slot('b', model)
        self.assertEqual((res['status'], res['rows']), ('complete', 6))
        self.assertEqual(len(model.seen), 4)  # the finished chunk was not decoded again

    def test_stop_file(self):
        out = self.pool / 'asr-c'
        out.mkdir()
        (out / 'STOP').write_text('')
        out, res = self.slot('c', FakeModel())
        self.assertEqual((res['status'], res['reason'], res['chunks_done']), ('paused', 'STOP file present', 0))

    def test_second_run_skips_clips_another_run_finished_and_min_seconds(self):
        out1, res1 = self.slot('long', FakeModel(), min_seconds=6)
        self.assertEqual(self.ids(out1), ['r3', 'r1', 'r5'])
        out2, res2 = self.slot('rest', FakeModel())
        self.assertEqual(self.ids(out2), ['r6', 'r0', 'r2'])
        sel = json.loads((out2 / 'selection.json').read_text())
        self.assertEqual(sel['done_by_other_whisper_run'], 3)
        with self.assertRaises(SystemExit):
            self.slot('none', FakeModel())

    def test_exclude_sources(self):
        rows = [dict(r, source_id='other-language-show') if r['id'] in ('r3', 'r6') else r for r in self.rows]
        (self.pool / 'input.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        out, res = self.slot('e', FakeModel(), exclude_sources=('other-language-show',))
        self.assertEqual(self.ids(out), ['r1', 'r5', 'r0', 'r2'])
        self.assertEqual(json.loads((out / 'selection.json').read_text())['excluded_source'], 2)

    def test_periodic_tail(self):
        speech = list(range(100, 160))
        self.assertFalse(wp.periodic_tail(speech))
        self.assertFalse(wp.periodic_tail(speech + [7, 8, 9] * 6))        # 18 repeated tokens: could be speech
        self.assertTrue(wp.periodic_tail(speech + [7, 8, 9] * 12))        # 36 tokens with period 3
        self.assertTrue(wp.periodic_tail(speech + [5] * 33))              # one token over and over
        self.assertFalse(wp.periodic_tail(speech + [5] * 32))             # needs min_span + period tokens
        self.assertTrue(wp.periodic_tail(speech + list(range(24)) * 4))   # a 24-token phrase four times
        self.assertFalse(wp.periodic_tail(speech + list(range(24)) * 3))
        self.assertFalse(wp.periodic_tail(speech + list(range(30)) * 5))  # longer phrases are left to the ratio rule
        self.assertFalse(wp.periodic_tail([]))

    def test_cpu_config_stops_loops_and_does_not_resample(self):
        out = self.pool / 'asr-l'
        out.mkdir()
        cpu, gpu = self.config(out), self.config(out, 'cuda')
        self.assertEqual((cpu['loop_stop'], cpu['fallback_temperatures']), ({'min_span': 32, 'max_period': 24}, []))
        self.assertNotIn('loop_stop', gpu)
        self.assertEqual(gpu['fallback_temperatures'], [0.2, 0.4, 0.6, 0.8, 1.0])
        looping = 'balik balik ' * 60
        got = ab.with_fallback([looping, 'maayong buntag'], lambda idx, t: self.fail('no retries on cpu'), cpu)
        self.assertTrue(got[0][1]['repetition_unresolved'])
        self.assertNotIn('repetition_unresolved', got[1][1])

    def test_token_limit_follows_the_longest_clip_on_cpu_only(self):
        out = self.pool / 'asr-t'
        out.mkdir()
        cpu, gpu = self.config(out), self.config(out, 'cuda')
        two, thirty = [np.zeros(16000), np.zeros(32000)], [np.zeros(30 * 16000)]
        self.assertEqual(wp.token_limit(cpu, two), 24 + 16 * 2)
        self.assertEqual(wp.token_limit(cpu, thirty), 440)  # never above asr_batch's ceiling
        self.assertEqual(wp.token_limit(gpu, two), 440)     # unchanged decoding on the GPU path
        self.assertNotIn('max_new_tokens_per_second', gpu)

    def test_configs(self):
        out = self.pool / 'asr-cfg'
        out.mkdir()
        gpu = self.config(out, 'cuda')
        self.assertEqual(gpu, dict(ab.make_config('sapinsapin/m', REV, 'ceb')))  # same keys as the earlier runs
        ckpt = self.root / 'ckpt'
        ckpt.mkdir()
        (ckpt / 'model.safetensors').write_bytes(b'weights')
        (ckpt / 'generation_config.json').write_text(json.dumps({'language': 'tagalog'}))
        local = self.config(out, checkpoint=str(ckpt))
        self.assertEqual(local['model'], str(ckpt.resolve()))
        self.assertTrue(local['revision'].startswith('sha256:') and len(local['revision']) == 71)
        self.assertEqual(local, self.config(out, checkpoint=str(ckpt)))  # cached identity is stable
        (ckpt / 'generation_config.json').write_text(json.dumps({'language': 'japanese'}))
        with self.assertRaises(ValueError):
            self.config(out, checkpoint=str(ckpt))
        with self.assertRaises(ValueError):
            wp.run_config(ab, 'ceb', 'cpu', out)

    def test_cpu_autocast_is_recorded_and_cpu_only(self):
        out = self.pool / 'asr-bf16'
        out.mkdir()
        plain = self.config(out)
        self.assertNotIn('autocast', plain)  # unchanged config, so a float32 run resumes with the same cache keys
        fast = wp.run_config(ab, 'ceb', 'cpu', out, model='sapinsapin/m', revision=REV, cpu_autocast='bfloat16')
        self.assertEqual(fast, dict(plain, autocast='bfloat16'))
        self.assertEqual(fast['dtype'], 'float32')
        row = {'audio_sha256': 'a' * 64}
        self.assertNotEqual(ab.cache_key(row, fast), ab.cache_key(row, plain))
        with self.assertRaises(ValueError):
            wp.run_config(ab, 'ceb', 'cuda', out, model='sapinsapin/m', revision=REV, cpu_autocast='bfloat16')
        with self.assertRaises(ValueError):
            wp.run_config(ab, 'ceb', 'cpu', out, model='sapinsapin/m', revision=REV, cpu_autocast='float16')
        split = wp.run_config(ab, 'ceb', 'cpu', out, model='sapinsapin/m', revision=REV, cpu_autocast='bfloat16-linear')
        self.assertEqual(split, dict(plain, autocast='bfloat16-linear'))  # its own mode, so its own cache keys
        self.assertEqual(len({ab.cache_key(row, x) for x in (plain, fast, split)}), 3)
        with self.assertRaises(ValueError):
            wp.run_config(ab, 'ceb', 'cuda', out, model='sapinsapin/m', revision=REV, cpu_autocast='bfloat16-linear')

    def test_ledger_counts_each_clip_once_across_engines(self):
        out, _ = self.slot('a', FakeModel(empty={int(0.5 * 16000)}))  # r2 comes back empty
        res = self.root / 'remote-ceb-gemini-x-v1' / 'mac' / 'results'
        res.mkdir(parents=True)
        (res / '00000.jsonl').write_text(
            json.dumps({'id': 'r3', 'hypothesis': 'usa ka pulong'}) + '\n' +
            json.dumps({'id': 'r2', 'hypothesis': 'ha', 'source': 'antigravity-read-file'}) + '\n' +
            json.dumps({'id': 'r0', 'hypothesis': ''}) + '\n')
        got = ledger.ledger(str(self.root), 'ceb')
        total = sum(r['duration'] for r in self.rows) / 3600
        self.assertAlmostEqual(got['clip_hours_in_pools_or_transcribed'], total, places=3)
        self.assertAlmostEqual(got['transcribed_hours'], (total * 3600 - 31.0) / 3600, places=3)  # all but r4
        self.assertAlmostEqual(got['whisper_and_gemini_hours'], 12.0 / 3600, places=3)  # r3 only: r2 has no Whisper text
        self.assertEqual(sorted(got['per_engine_hours']), ['antigravity-native', 'gemini-api', f'whisper:m@{REV[:8]}'])
        # a Whisper row flagged as a stuck decode is not a transcript unless another engine drafted the clip
        chunk = sorted((out / 'chunks').glob('chunk-*.jsonl'))[0]
        rows = [json.loads(l) for l in chunk.read_text().splitlines()]
        for r in rows:
            if r['id'] in ('r1', 'r3'):
                r['provenance']['asr_decode'] = {'repetition_unresolved': True, 'loop_stopped': True}
        chunk.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        (out / 'manifest.jsonl').unlink()
        got = ledger.ledger(str(self.root), 'ceb')
        self.assertAlmostEqual(got['whisper_flagged_loop_hours'], 8.0 / 3600, places=3)   # r1; r3 has a Gemini draft
        self.assertAlmostEqual(got['transcribed_hours'], (total * 3600 - 31.0 - 8.0) / 3600, places=3)


if __name__ == '__main__':
    unittest.main()
