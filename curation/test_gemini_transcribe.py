import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import wave

from .cli import export, write_jsonl
from .gemini_transcribe import attach, build_request_body, job, parse_response, summarize_lid, validate_lid
from .schema import VERSION, digest, validate
from .translations import sentence_sha


class GeminiTranscribeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.wav = Path(self.tmp.name) / 'clip.wav'
        with wave.open(str(self.wav), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b'\0\0' * 1600)

    def tearDown(self):
        self.tmp.cleanup()

    def test_request_body_includes_json_schema_and_lid(self):
        body = build_request_body(self.wav, 'bik')
        cfg = body['generationConfig']
        self.assertEqual(cfg['responseMimeType'], 'application/json')
        self.assertEqual(cfg['temperature'], 0)
        props = cfg['responseSchema']['properties']
        self.assertEqual(set(props), {'transcript', 'lid', 'translation_en'})
        self.assertIn('`bcl`', body['contents'][0]['parts'][1]['text'])

    def test_parse_response_binds_sha_and_validates_lid(self):
        payload = {
            'transcript': 'Halimbawa nga teksto lang ini.',
            'lid': {
                'primary_language': 'hil',
                'languages_spoken': ['hil'],
                'code_switched': False,
                'matches_expected': True,
                'confidence': 'high',
                'audio_type': 'speech',
            },
            'translation_en': 'This is only example text.',
        }
        resp = {
            'modelVersion': 'gemini-test-1',
            'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': json.dumps(payload)}]}}],
        }
        rec = parse_response(resp, 'abc123', 'hil', 'fallback-model')
        self.assertEqual(rec['hypothesis'], 'Halimbawa nga teksto lang ini.')
        self.assertEqual(rec['source_sentence_sha256'], hashlib.sha256(rec['hypothesis'].encode()).hexdigest())
        self.assertEqual(rec['translation_en'], 'This is only example text.')
        self.assertTrue(rec['lid']['matches_expected'])
        self.assertEqual(rec['lid']['primary_language'], 'hil')
        self.assertEqual(rec['lid']['status'], 'machine_draft')

    def test_rejects_mismatched_emptiness_and_bad_lid(self):
        bad_payload = {
            'transcript': 'Hello world',
            'lid': {
                'primary_language': 'eng',
                'languages_spoken': ['eng'],
                'code_switched': False,
                'matches_expected': False,
                'confidence': 'high',
                'audio_type': 'speech',
            },
            'translation_en': '',
        }
        resp = {'candidates': [{'content': {'parts': [{'text': json.dumps(bad_payload)}]}}]}
        with self.assertRaisesRegex(ValueError, 'emptiness'):
            parse_response(resp, 'x1', 'fil', 'm')

        with self.assertRaisesRegex(ValueError, 'invalid primary_language'):
            validate_lid({'primary_language': 'xx', 'languages_spoken': ['eng'], 'code_switched': False,
                          'matches_expected': False, 'confidence': 'high', 'audio_type': 'speech'}, 'fil', True)

    def test_empty_speech_and_summary(self):
        empty = {
            'transcript': '',
            'lid': {
                'primary_language': 'none',
                'languages_spoken': [],
                'code_switched': False,
                'matches_expected': False,
                'confidence': 'high',
                'audio_type': 'no_speech',
            },
            'translation_en': '',
        }
        r1 = parse_response({'candidates': [{'content': {'parts': [{'text': json.dumps(empty)}]}}]}, 'e1', 'ceb', 'm')
        stale_empty = {
            'transcript': '',
            'lid': {
                'primary_language': 'hil',
                'languages_spoken': ['hil'],
                'code_switched': False,
                'matches_expected': True,
                'confidence': 'low',
                'audio_type': 'speech',
            },
            'translation_en': '',
        }
        r_norm = parse_response({'candidates': [{'content': {'parts': [{'text': json.dumps(stale_empty)}]}}]}, 'e2', 'hil', 'm')
        self.assertEqual(r_norm['lid']['primary_language'], 'none')
        self.assertEqual(r_norm['lid']['languages_spoken'], [])
        self.assertFalse(r_norm['lid']['matches_expected'])
        self.assertEqual(r_norm['lid']['audio_type'], 'no_speech')
        r2 = parse_response({'candidates': [{'content': {'parts': [{'text': json.dumps({
            'transcript': 'Halimbawa ra ni guys.',
            'lid': {'primary_language': 'ceb', 'languages_spoken': ['ceb', 'eng'], 'code_switched': True,
                    'matches_expected': True, 'confidence': 'high', 'audio_type': 'speech'},
            'translation_en': 'Only an example, guys.',
        })}]}}]}, 'c1', 'ceb', 'm')
        s = summarize_lid([r1, r2], 'ceb')
        self.assertEqual(s['matches_expected'], 1)
        self.assertEqual(s['off_target'], 1)
        self.assertEqual(s['code_switched'], 1)
        self.assertEqual(s['off_target_ids'], ['e1'])

    def test_attach_and_export_lid_and_translation_columns(self):
        import pyarrow.parquet as pq
        row = dict(
            schema_version=VERSION, id='r1', source_id='src', recording_id='rec-1',
            audio_path=str(self.wav), audio_sha256=digest(self.wav),
            sentence='Halimbawa nga teksto lang ini.', prompt=None, text_is_prompt=False,
            language='hil', languages=['hil'], speech_type='unknown', speaker_id='',
            duration=0.1, num_words=5, split='unassigned', review_status='draft',
            rights=dict(training='unknown', commercial='unknown', redistribution='unknown'),
            provenance={},
        )
        todo = job([row])
        self.assertEqual([x['id'] for x in todo], ['r1'])
        done = [{
            'id': 'r1',
            'audio_sha256': row['audio_sha256'],
            'source_sentence_sha256': sentence_sha(row['sentence']),
            'translation_en': 'This is only example text.',
            'model': 'gemini-4-neon',
            'lid': {
                'primary_language': 'hil',
                'languages_spoken': ['hil'],
                'code_switched': False,
                'matches_expected': True,
                'confidence': 'high',
                'audio_type': 'speech',
            },
        }]
        out, counts = attach([row], done, created_at='2026-11-19T00:00:00+00:00')
        self.assertEqual(counts['lid_attached'], 1)
        self.assertEqual(counts['translation_attached'], 1)
        self.assertEqual(out[0]['sentence'], row['sentence'])
        # Stale audio_sha256 rejected by schema.validate
        stale = copy.deepcopy(out[0])
        stale['lid']['audio_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'stale lid'):
            validate(stale)
        # Export verifies flat nullable columns
        manifest = Path(self.tmp.name) / 'm.jsonl'
        write_jsonl(manifest, out)
        args = SimpleNamespace(manifest=str(manifest), audio_root=None, output=str(Path(self.tmp.name) / 'export'),
                               profile='curation', shard_size=10)
        with contextlib.redirect_stdout(io.StringIO()):
            export(args)
        table = pq.read_table(next((Path(self.tmp.name) / 'export').glob('*.parquet')))
        self.assertIn('lid_language', table.schema.names)
        self.assertIn('lid_matches_expected', table.schema.names)
        self.assertIn('translation_en', table.schema.names)
        py = table.to_pylist()[0]
        self.assertEqual(py['lid_language'], 'hil')
        self.assertEqual(py['lid_matches_expected'], True)
        self.assertEqual(py['translation_en'], 'This is only example text.')


if __name__ == '__main__':
    unittest.main()
