import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import wave

from .cli import export,write_jsonl
from .schema import VERSION,digest


class ExportTests(unittest.TestCase):
    def test_pld_filter_and_pending_label_guard(self):
        import pyarrow.parquet as pq
        import soundfile as sf
        from datasets import load_dataset,Audio
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);audio=root/'audio.wav'
            with wave.open(str(audio),'wb') as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b'\0\0'*16000)
            row=dict(schema_version=VERSION,id='one',source_id='source',recording_id='recording',audio_path=str(audio),
                     audio_sha256=digest(audio),sentence='Maayong aga.',prompt='Source question',text_is_prompt=False,
                     language='hil',languages=['hil'],speech_type='spontaneous',speaker_id='',duration=1.,num_words=2,
                     split='reserved_test',review_status='draft',rights=dict(training='unknown',commercial='unknown',redistribution='unknown'),provenance={})
            manifest=root/'manifest.jsonl';write_jsonl(manifest,[row])
            args=SimpleNamespace(manifest=str(manifest),audio_root=None,output=str(root/'export'),profile='curation',shard_size=10)
            with contextlib.redirect_stdout(io.StringIO()):export(args)
            file=next((root/'export').glob('*.parquet'))
            result=pq.read_table(file).to_pylist()[0]
            self.assertIs(result['text_is_prompt'],False)
            self.assertEqual(result['prompt'],'Source question')
            self.assertEqual(result['sentence'],'Maayong aga.')
            ds=load_dataset('parquet',data_files=str(file),split='train',streaming=True).cast_column('audio',Audio(decode=False))
            filtered=ds.filter(lambda x:not x['text_is_prompt'])
            loaded=next(iter(filtered));samples,rate=sf.read(io.BytesIO(loaded['audio']['bytes']))
            self.assertEqual(rate,16000);self.assertEqual(len(samples),16000)
            # Even an attributed review cannot promote empty pending text to training.
            row.update(sentence='',num_words=0,review_status='audio_verified')
            row['rights'].update(training='allowed',evidence='test permission')
            row['audio_review']=dict(reviewer='tester',reviewed_at='2026-11-14',audio_sha256=row['audio_sha256'],sentence_sha256=hashlib.sha256(b'').hexdigest())
            write_jsonl(manifest,[row]);args.profile='asr';args.output=str(root/'rejected')
            with self.assertRaisesRegex(ValueError,'nonempty verified transcript'):export(args)
            self.assertFalse(Path(args.output).exists())


    def test_asr_pseudo_profile(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def clip(name,recording,**kw):
                audio=root/(name+'.wav')
                with wave.open(str(audio),'wb') as w:
                    w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes((name.encode()*32000)[:32000])
                row=dict(schema_version=VERSION,id=name,source_id='show',recording_id=recording,audio_path=str(audio),
                         audio_sha256=digest(audio),sentence='Maayong aga.',prompt=None,text_is_prompt=False,
                         language='hil',languages=['hil'],speech_type='unknown',speaker_id='',duration=1.,num_words=2,
                         split='train',review_status='draft',rights=dict(training='unknown',commercial='unknown',redistribution='unknown'),
                         provenance=dict(original_audio_sha256='a'*64 if recording=='ep1' else 'b'*64,
                                         recording_pcm_sha256='c'*64 if recording=='ep1' else 'd'*64))
                row.update(kw);return row
            gold=root/'gold.jsonl';write_jsonl(gold,[clip('g',recording='ep9',source_id='other',split='test',
                provenance=dict(original_audio_sha256='e'*64,recording_pcm_sha256='f'*64))])
            def run(rows,out,profile='asr_pseudo',reserved=(str(gold),),exclude=None):
                m=root/(out+'.jsonl');write_jsonl(m,rows)
                args=SimpleNamespace(manifest=str(m),audio_root=None,output=str(root/out),profile=profile,shard_size=10,
                                     reserved_manifest=list(reserved) if reserved else None,exclude_source=exclude)
                with contextlib.redirect_stdout(io.StringIO()):export(args)
                return root/out
            out=run([clip('t1','ep1'),clip('v1','ep2',split='validation')],'ok')
            summary=json.loads((out/'summary.json').read_text())
            self.assertTrue(summary['pseudo_label']);self.assertTrue(summary['private_only'])
            self.assertEqual(summary['review_status_counts'],{'draft':2})
            self.assertEqual(summary['reserved_manifests'][0]['sha256'],digest(gold))
            self.assertIn('PRIVATE',(out/'README.md').read_text())
            rows=[r for f in sorted(out.glob('*.parquet')) for r in pq.read_table(f).to_pylist()]
            self.assertEqual({r['review_status'] for r in rows},{'draft'})
            refused={
                'nonempty reserved':dict(rows=[clip('t2','ep1')],reserved=None),
                'held-out recording':dict(rows=[clip('t3','ep7',provenance=dict(recording_pcm_sha256='f'*64))]),
                'train or validation':dict(rows=[clip('t4','ep1',split='test')]),
                'denied':dict(rows=[clip('t5','ep1',rights=dict(training='denied',commercial='unknown',redistribution='unknown'))]),
                'nonempty':dict(rows=[clip('t6','ep1',sentence='',num_words=0)]),
                'held out':dict(rows=[clip('t7','ep1')],exclude=['show']),
            }
            for i,(message,kw) in enumerate(refused.items()):
                with self.subTest(message),self.assertRaisesRegex(ValueError,message):
                    run(kw['rows'],f'bad{i}',reserved=kw.get('reserved',(str(gold),)),exclude=kw.get('exclude'))
                self.assertFalse((root/f'bad{i}').exists())
            with self.assertRaisesRegex(ValueError,'apply only to asr_pseudo'):
                run([clip('t8','ep1')],'wrongprofile',profile='curation')

if __name__=='__main__':unittest.main()
