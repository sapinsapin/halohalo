import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from curation.transcribe_batch import check, main, make_queue, next_batch, read_queue, read_results, save

LID = {'primary_language': 'pam', 'languages_spoken': ['pam'], 'code_switched': False, 'matches_expected': True,
       'confidence': 'high', 'audio_type': 'speech'}


class TranscribeBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rows = []
        for name in ('a', 'b', 'c'):
            data = name.encode() * 100
            (self.root / f'{name}.flac').write_bytes(data)
            rows.append({'id': name, 'audio_path': f'{name}.flac', 'audio_sha256': hashlib.sha256(data).hexdigest(),
                         'duration': 0.5 if name == 'c' else 2.0, 'language': 'pam', 'source_id': 'show'})
        self.pool = self.root / 'input.jsonl'
        self.pool.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        self.queue = self.root / 'q.jsonl'
        self.results = self.root / 'r.jsonl'
        self.queue.write_text(''.join(json.dumps(r) + '\n' for r in make_queue(self.pool, 'pam')[0]))

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, *items):
        return save(list(items), self.queue, self.results, 'test-model', 'unit-test')

    def test_queue_next_save_check(self):
        queue = read_queue(self.queue)
        self.assertEqual([r['id'] for r in queue], ['a', 'b'])  # c is shorter than one second
        self.assertEqual(next_batch(queue, [], self.root, 1)['remaining'], 2)
        self.assertEqual(self.put({'id': 'a', 'hypothesis': ' one  two ', 'translation_en': 'x', 'lid': LID})['saved'], 1)
        self.assertEqual(self.put({'id': 'a', 'hypothesis': 'other', 'translation_en': 'x', 'lid': LID})['saved'], 0)
        self.assertEqual([c['id'] for c in next_batch(queue, read_results(self.results), self.root, 5)['batch']], ['b'])
        self.assertFalse(check(queue, read_results(self.results))['ok'])
        self.put({'id': 'b', 'hypothesis': '', 'translation_en': 'ignored', 'lid': dict(LID)})
        report = check(queue, read_results(self.results))
        self.assertTrue(report['ok'])
        self.assertEqual((report['no_speech'], report['expected_language']), (1, 1))
        first, second = read_results(self.results)
        self.assertEqual(first['hypothesis'], 'one two')
        self.assertEqual((second['translation_en'], second['lid']['audio_type']), ('', 'no_speech'))

    def test_a_bad_batch_writes_nothing(self):
        good = {'id': 'a', 'hypothesis': 'one', 'translation_en': 'x', 'lid': LID}
        for bad in ({'id': 'zzz'}, {'id': 'b', 'hypothesis': 'one', 'lid': LID},
                    {'id': 'b', 'hypothesis': 'one', 'translation_en': 'x', 'lid': {**LID, 'audio_type': 'podcast'}}):
            with self.assertRaises(ValueError):
                self.put(good, bad)
        self.assertEqual(read_results(self.results), [])

    def test_changed_audio_is_refused(self):
        (self.root / 'a.flac').write_bytes(b'different')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            next_batch(read_queue(self.queue), [], self.root, 1)

    def test_wrong_path_or_language_is_an_error_not_an_empty_pass(self):
        for args in (['queue', '--clips', 'OUTPUTS/none.jsonl', '--language', 'pam', '--output', str(self.root / 'n.jsonl')],
                     ['queue', '--clips', str(self.pool), '--language', 'xyz', '--output', str(self.root / 'n.jsonl')],
                     ['check', '--queue', str(self.root / 'none.jsonl'), '--results', str(self.results)]):
            with self.assertRaises(SystemExit) as caught:
                main(args)
            self.assertNotIn(caught.exception.code, (0, None))
        self.assertFalse((self.root / 'n.jsonl').exists())

    def test_limits_report_what_was_left_out(self):
        rows, left = make_queue(self.pool, 'pam', per_source=1)
        self.assertEqual(([r['id'] for r in rows], left), (['a'], {'over_the_limit': 1, 'too_short': 1}))

    def test_damaged_results_line_is_named(self):
        self.results.write_text('{"id": "a"')
        with self.assertRaisesRegex(SystemExit, 'line 1 is damaged'):
            read_results(self.results)


if __name__ == '__main__':
    unittest.main()
