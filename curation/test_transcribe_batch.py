import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from curation.transcribe_batch import check, compare, fetch, main, make_queue, next_batch, read_queue, read_results, save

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

    def test_fetch_stays_inside_the_root_and_checks_hashes(self):
        import io
        from unittest import mock
        import pyarrow as pa
        import pyarrow.parquet as pq
        data = b'a' * 100
        def hub(audio):
            buf = io.BytesIO()
            pq.write_table(pa.Table.from_pylist([{'audio_sha256': hashlib.sha256(data).hexdigest(),
                                                  'audio': {'bytes': audio, 'path': 'a.flac'}}]), buf)
            fs = mock.Mock(**{'glob.return_value': ['shard'], 'open.side_effect': lambda p: io.BytesIO(buf.getvalue())})
            return mock.patch('huggingface_hub.HfFileSystem', return_value=fs)
        row = read_queue(self.queue)[0]
        twins = [{**row, 'audio_path': 'x/1.flac'}, {**row, 'audio_path': 'x/2.flac'}]
        root = self.root / 'new'
        with hub(b'other'), self.assertRaisesRegex(SystemExit, 'SHA-256'):
            fetch(twins, root, 'org/name')
        self.assertEqual(list(root.rglob('*.flac')), [])
        with hub(data):
            self.assertEqual(fetch(twins, root, 'org/name'), {'ok': True, 'fetched': 1, 'not_in_the_dataset': 0})
            for bad in ('../out.flac', str(self.root / 'out.flac')):
                with self.assertRaisesRegex(SystemExit, 'outside'):
                    fetch([{**row, 'audio_path': bad}], root, 'org/name')
        self.assertEqual([p.read_bytes() for p in sorted(root.rglob('*'))[1:]], [data, data])

    def test_compare_counts_clips_not_versions(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        drafts = self.root / 'drafts.parquet'
        def table(clips, versions):
            pq.write_table(pa.Table.from_pylist([{'audio_sha256': f'c{c}', 'transcriber': 'whisper', 'transcript': 'one two' if v == 0 else 'xyz',
                                                  'counts_as_draft': True} for c in range(clips) for v in range(versions)]), drafts)
        answers = [{'audio_sha256': f'c{c}', 'hypothesis': 'one two'} for c in range(8)]
        table(1, 6)
        self.assertFalse(compare(answers, drafts)['ok'])
        table(5, 2)
        out = compare(answers, drafts)
        self.assertTrue(out['ok'])
        self.assertEqual(out['per_transcriber']['whisper']['compared'], 5)

    def test_answers_must_be_a_list(self):
        with self.assertRaisesRegex(SystemExit, 'JSON list'):
            save({'id': 'a'}, self.queue, self.results, 'm', 's')

    def test_limits_report_what_was_left_out(self):
        rows, left = make_queue(self.pool, 'pam', per_source=1)
        self.assertEqual(([r['id'] for r in rows], left), (['a'], {'over_the_limit': 1, 'too_short': 1}))

    def test_damaged_results_line_is_named(self):
        self.results.write_text('{"id": "a"')
        with self.assertRaisesRegex(SystemExit, 'line 1 is damaged'):
            read_results(self.results)


if __name__ == '__main__':
    unittest.main()
