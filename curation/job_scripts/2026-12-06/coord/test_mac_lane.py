"""Tests for mac_lane.py with a fake model and a fake link to dwnd (no torch, no ssh). Run from the repo root:
  python -m unittest curation/job_scripts/2026-12-06/coord/test_mac_lane.py
"""
import importlib.util
import json
import shutil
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


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wp, ml = load('whisper_pool'), load('mac_lane')
REV = 'b' * 40


class FakeModel:
    def __init__(self):
        self.batches = self.unloads = 0

    def unload(self):
        self.unloads += 1

    def __call__(self, audios):
        self.batches += 1
        return [f'pulong {len(a)}' for a in audios]


class LocalFeeder(ml.Feeder):
    """The link to dwnd replaced by a local copy; counts what it would have sent."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.fetched, self.sent = [], []

    def fetch(self, rows):
        for r in rows:
            if not ml.local_audio(self.cache, r).exists():
                shutil.copy(r['audio_path'], ml.local_audio(self.cache, r))
                self.fetched.append(r['id'])

    def push(self, done):
        self.sent += sorted(done - self.pushed)
        self.pushed |= done


class MacLaneTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        (self.root / 'remote').mkdir()
        self.out = self.root / 'runs' / 'remote-ilo-asr-x-v1' / 'asr-pub-mps-a'
        self.out.mkdir(parents=True)
        rows = []
        for i, seconds in enumerate([9.0, 8.0, 7.0, 6.0, 5.0]):
            wav = self.root / 'remote' / f'a{i}.wav'
            sf.write(wav, np.full(int(seconds * 16000), i, dtype='int16'), 16000, subtype='PCM_16')
            rows.append(dict(
                schema_version=VERSION, id=f'r{i}', source_id='s', recording_id='rec', audio_path=str(wav),
                audio_sha256=digest(wav), sentence='', prompt=None, text_is_prompt=False, language='ilo',
                languages=['ilo'], speech_type='unknown', speaker_id='', duration=seconds, num_words=0,
                split='unassigned', review_status='draft',
                rights={k: 'unknown' for k in ('training', 'commercial', 'redistribution')},
                provenance={'source_url': 'u'}, asr_status='pending'))
        (self.out / 'input.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        (self.out / 'selection.json').write_text(json.dumps({'selected_rows': 5, 'selected_hours': 0.01}))
        self.rows, self.cache = rows, self.root / 'cache'

    def test_mps_config_uses_the_cpu_decode_policy_and_its_own_cache_keys(self):
        cpu = wp.run_config(ab, 'ilo', 'cpu', self.out, model='sapinsapin/m', revision=REV)
        mps = wp.run_config(ab, 'ilo', 'mps', self.out, model='sapinsapin/m', revision=REV, dtype='float16')
        self.assertEqual(mps, dict(cpu, device='mps', dtype='float16'))
        self.assertEqual(mps['fallback_temperatures'], [])
        self.assertIn('loop_stop', mps)
        self.assertEqual(mps['max_new_tokens_per_second'], 16)
        self.assertNotEqual(ab.cache_key(self.rows[0], mps), ab.cache_key(self.rows[0], cpu))
        with self.assertRaises(ValueError):
            wp.run_config(ab, 'ilo', 'mps', self.out, model='sapinsapin/m', revision=REV, cpu_autocast='bfloat16')

    def test_chunks_follow_the_input_order(self):
        chunks = ml.chunks_of(self.out / 'input.jsonl', 2)
        self.assertEqual([[r['id'] for r in c] for c in chunks], [['r0', 'r1'], ['r2', 'r3'], ['r4']])

    def test_allowed_needs_power_idle_time_and_disk(self):
        ok = dict(idle=lambda: 900.0, ac=lambda: True, free=lambda: 50.0)
        self.assertIsNone(ml.allowed(300, True, 10, '.', **ok))
        self.assertEqual(ml.allowed(300, True, 10, '.', **dict(ok, idle=lambda: 20.0)), 'the Mac is in use')
        self.assertIsNone(ml.allowed(0, True, 10, '.', **dict(ok, idle=lambda: 0.0)))
        self.assertEqual(ml.allowed(300, True, 10, '.', **dict(ok, ac=lambda: False)), 'on battery')
        self.assertIsNone(ml.allowed(300, False, 10, '.', **dict(ok, ac=lambda: False)))
        self.assertIn('free on disk', ml.allowed(300, True, 10, '.', **dict(ok, free=lambda: 9.0)))

    def test_swap_watch_holds_the_lane_after_the_mac_swapped(self):
        swapped, now = [1000.0], [0.0]
        watch = ml.SwapWatch(limit_mb=256, hold=600, read=lambda: swapped[0], clock=lambda: now[0])
        self.assertFalse(watch())
        swapped[0] += 100
        self.assertFalse(watch())  # a little swap is normal
        swapped[0] += 900
        self.assertTrue(watch())
        ok = dict(idle=lambda: 900.0, ac=lambda: True, free=lambda: 50.0)
        self.assertIn('swapping', ml.allowed(300, True, 10, '.', swapping=watch, **ok))
        now[0] = 599.0
        self.assertTrue(watch())
        now[0] = 601.0
        self.assertFalse(watch())
        self.assertIsNone(ml.allowed(300, True, 10, '.', swapping=watch, **ok))

    def test_polite_waits_until_allowed(self):
        answers, naps = ['the Mac is in use', 'the Mac is in use', 'the Mac is in use', None, None], []
        polite = ml.Polite(FakeModel(), lambda: answers.pop(0), sleep=naps.append, poll=7)
        self.assertEqual(polite([np.zeros(3)]), ['pulong 3'])
        self.assertEqual(naps, [7, 7])
        self.assertEqual(polite([np.zeros(4)]), ['pulong 4'])  # allowed: no wait
        self.assertEqual(naps, [7, 7])

    def test_polite_unloads_the_model_once_in_a_long_wait(self):
        answers, model = ['the Mac is in use'] * 20 + [None], FakeModel()
        polite = ml.Polite(model, lambda: answers.pop(0), sleep=lambda s: None, poll=10, unload_after=60)
        self.assertEqual(polite([np.zeros(3)]), ['pulong 3'])
        self.assertEqual(model.unloads, 1)
        answers += ['on battery', 'on battery', None]  # a short wait keeps the model
        polite([np.zeros(3)])
        self.assertEqual(model.unloads, 1)

    def test_run_fetches_ahead_deletes_audio_and_sends_every_chunk(self):
        feeder = LocalFeeder(self.out, self.cache, 'nowhere', 'nowhere', 2, ahead=2)
        config = wp.run_config(ab, 'ilo', 'mps', self.out, model='sapinsapin/m', revision=REV, dtype='float16')
        model = FakeModel()
        feeder.start()
        try:
            result = wp.run_slot(ab, self.out / 'input.jsonl', self.out, config, 'mps', 4, 2, 2, 0.0,
                                 transcriber=ml.Polite(model, lambda: None),
                                 audio_loader=ml.make_loader(ab, feeder, self.cache, timeout=20))
        finally:
            feeder.finish()
        self.assertEqual((result['status'], result['rows'], result['transcribed']), ('complete', 5, 5))
        self.assertEqual(sorted(feeder.fetched), ['r0', 'r1', 'r2', 'r3', 'r4'])
        self.assertEqual(feeder.sent, [0, 1, 2])
        feeder.step()
        self.assertEqual([p.name for p in self.cache.iterdir() if p.suffix == '.wav'], [])  # nothing left behind
        rows = [json.loads(l) for l in (self.out / 'chunks' / 'chunk-00000.jsonl').read_text().splitlines()]
        self.assertEqual(rows[0]['audio_path'], self.rows[0]['audio_path'])  # rows keep the dwnd path
        self.assertEqual(rows[0]['provenance']['asr_config']['device'], 'mps')

    def test_loader_stops_when_the_feeder_failed(self):
        feeder = LocalFeeder(self.out, self.cache, 'nowhere', 'nowhere', 2)
        feeder.error = OSError('link down')
        with self.assertRaises(RuntimeError):
            ml.make_loader(ab, feeder, self.cache, timeout=5)(self.rows[0])

    def test_resume_skips_written_chunks(self):
        config = wp.run_config(ab, 'ilo', 'mps', self.out, model='sapinsapin/m', revision=REV, dtype='float16')
        for budget in (15.0, None):  # first slot: the budget ends after one chunk; second: the rest
            feeder = LocalFeeder(self.out, self.cache, 'nowhere', 'nowhere', 2)
            feeder.start()
            ticks = iter(range(0, 1000, 10))
            try:
                result = wp.run_slot(ab, self.out / 'input.jsonl', self.out, config, 'mps', 4, 2, 2, 0.0, budget,
                                     transcriber=FakeModel(), audio_loader=ml.make_loader(ab, feeder, self.cache, 20),
                                     clock=lambda: next(ticks))
            finally:
                feeder.finish()
            if budget is not None:
                self.assertEqual((result['status'], result['chunks_done']), ('paused', 1))
        self.assertEqual((result['status'], result['rows']), ('complete', 5))
        self.assertEqual(feeder.sent, [0, 1, 2])  # a new feeder sends what an earlier one may have missed


if __name__ == '__main__':
    unittest.main()
