import contextlib
import fcntl
import hashlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

DRAFTS = Path(__file__).parent / 'job_scripts/2026-12-30/drafts'
sys.path.insert(0, str(DRAFTS))
import quiet  # noqa: E402

START = '- 15:00  T3  timed run starting: speed checks\n'


class QuietTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log, self.lock = self.root / 'log.md', self.root / 'gpu.lock'
        self.log.write_text('- 14:00  T1  started\n')
        self.lock.touch()
        self.out = io.StringIO()
        redirect = contextlib.redirect_stdout(self.out)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def test_wording(self):
        on = lambda *lines: quiet.timed_runs([START, *(f'- 15:09  {x}\n' for x in lines)])
        for end in ('ended (rc 0)', 'ended rc=0', 'ended at 16:18', 'ended for T3 (second retest)', 'finished', 'done | 0.1 GPU-h', ': ended', 'is complete.',
                    'has stopped'):
            self.assertEqual(on('T3  timed run ' + end), set(), end)
        self.assertEqual(on('T3  second timed retest ended'), set())
        for other in ('finished loading the model, measuring', 'done with step 1 of 3', 'done for step 1',
                      'starting now', 'extended to 16:00'):
            self.assertEqual(on('T3  timed run ' + other), {'T3'}, other)
        for start in ('second timed retest has the lock', 'starting now: timed run', 'timed run starting now', 'timed run',
                      'the 2nd timed check', 'timed  runs queued', 'timed run finished loading the model, measuring'):
            self.assertEqual(quiet.timed_runs([f'- 15:00  T5  {start}\n']), {'T5'}, start)
        for unrelated in ('report on the timed run', 'MISTAKE: a job ran in the timed run', 'speed check done', 'waits for T3: timed run'):
            self.assertEqual(quiet.timed_runs([f'- 15:00  T5  {unrelated}\n']), set(), unrelated)
        self.assertEqual(on('T3  timed runs ended'), set())
        for other in ('T3  timed run extended to 16:00', 'T3  timed run starting, T5 has ended', 'T5  notes on the timed run',
                      'T3  report: the timed run is fine'):
            self.assertEqual(on(other), {'T3'}, other)
        self.assertEqual(on('T5  timed run ended', 'T5  timed chain queued'), {'T3', 'T5'})

    def test_lock_is_seen_and_not_taken(self):
        self.assertEqual(quiet.busy(self.log, self.lock), '')
        with open(self.lock) as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertIn('is held', quiet.busy(self.log, self.lock))
        self.assertEqual(quiet.busy(self.log, self.lock), '')

    def test_wait_has_a_limit_and_then_stops(self):
        self.log.write_text(START)
        with self.assertRaisesRegex(SystemExit, 'STOP'):
            quiet.wait_quiet(self.log, max_hours=0.0001, poll=0.05)
        self.assertIn('waiting: timed run of T3', self.out.getvalue())
        self.assertIn('STOP: still not quiet', self.out.getvalue())

    def test_wrong_paths_are_errors(self):
        for paths in ((self.root / 'no.md', None), (None, self.root / 'no.lock')):
            with self.assertRaises(FileNotFoundError):
                quiet.wait_quiet(*paths)

    def test_guard_ends_a_running_job_and_starts_it_again(self):
        marks = self.root / 'marks'
        code = ("import sys, time; f = open(sys.argv[1], 'a'); f.write('start\\n'); f.flush()\n"
                "if open(sys.argv[1]).read().count('start') == 1:\n"
                "    open(sys.argv[2], 'a').write(sys.argv[3]); time.sleep(60); f.write('went on during the timed run\\n')")
        said = []

        def say(text):
            said.append(text.split(':')[0])
            if text.startswith('waiting'):
                with open(self.log, 'a') as f:
                    f.write('- 15:09  T3  timed run ended\n')
        with mock.patch.object(quiet, 'say', say):
            rc = quiet.guard([sys.executable, '-c', code, str(marks), str(self.log), START], self.log, poll=0.05)
        self.assertEqual((rc, marks.read_text()), (0, 'start\nstart\n'))
        self.assertEqual(said, ['ending the job in progress', 'waiting', 'the wait is over'])

    def test_guard_starts_nothing_during_a_timed_run(self):
        self.log.write_text(START)
        with mock.patch.object(quiet.subprocess, 'Popen') as popen, self.assertRaises(SystemExit):
            quiet.guard(['true'], self.log, max_hours=0, poll=0.01)
        popen.assert_not_called()

    def test_publish_private_loads_without_pyarrow(self):
        code = f"import sys; sys.modules['pyarrow'] = None; sys.path.insert(0, {str(DRAFTS)!r}); import publish_private"
        run = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, env={**os.environ})
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_a_job_does_not_outlive_its_guard(self):
        pidfile = self.root / 'pid'
        child = (f"import os, sys, time; sys.path.insert(0, {str(DRAFTS)!r}); import quiet; quiet.tie_to_parent(int(sys.argv[1]))\n"
                 f"open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(60)")
        parent = (f"import os, sys; sys.path.insert(0, {str(DRAFTS)!r}); import quiet\n"
                  f"quiet.guard([sys.executable, '-B', '-c', {child!r}, str(os.getpid())], {str(self.log)!r}, poll=0.05)")
        for how in (signal.SIGKILL, signal.SIGHUP, signal.SIGQUIT, signal.SIGTERM):
            pidfile.unlink(missing_ok=True)
            guard = subprocess.Popen([sys.executable, '-B', '-c', parent], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.wait_for(lambda: pidfile.is_file() and pidfile.read_text())
            pid = int(pidfile.read_text())
            guard.send_signal(how)
            guard.wait(10)
            self.wait_for(lambda: not self.alive(pid), how)

    def wait_for(self, true, what='the job'):
        end = time.monotonic() + 10
        while not true():
            self.assertLess(time.monotonic(), end, what)
            time.sleep(0.02)

    def alive(self, pid):
        try:
            return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
        except (FileNotFoundError, ProcessLookupError):
            return False

    def test_a_job_whose_guard_is_gone_does_not_start(self):
        code = f"import sys; sys.path.insert(0, {str(DRAFTS)!r}); import quiet; quiet.tie_to_parent(1); print('ran')"
        run = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(run.stdout, '')

    def publish(self, *options, env=None):
        import publish_private
        argv = ['publish_private.py', '--repo', 'org/name', '--token-file', str(self.root / 'no-token'), 'tables', '--dir', 'x', *options]
        with mock.patch.object(sys, 'argv', argv), mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(publish_private.signal, 'signal'), mock.patch.object(publish_private, 'guard', return_value=7) as g, \
                mock.patch.object(publish_private, 'tie_to_parent') as tie:
            try:
                return publish_private.main(), g, tie
            except (SystemExit, FileNotFoundError) as e:
                return e, g, tie

    def test_the_guard_cannot_be_turned_off_by_accident(self):
        self.assertIn('--no-pause', str(self.publish()[0]))
        self.assertIn('--no-pause', str(self.publish('--no-pause', '--pause-log', str(self.log))[0]))
        for left_over in ('1', str(os.getpid()), ''):
            result, guard, _ = self.publish('--pause-log', str(self.log), env={'UPLOAD_GUARD_PID': left_over, 'UPLOAD_IS_GUARDED': '1'})
            self.assertEqual(result, 7, left_over)
            self.assertEqual(guard.call_args.kwargs['env']['UPLOAD_GUARD_PID'], str(os.getpid()))
        result, guard, tie = self.publish('--pause-log', str(self.log), env={'UPLOAD_GUARD_PID': str(os.getppid())})
        guard.assert_not_called()  # the guarded job itself: tied to its parent, then on to the token file
        tie.assert_called_once_with(os.getppid())
        self.assertIsInstance(result, FileNotFoundError)

    def hub(self):
        """An invented one-clip pool and a stand-in for the Hub."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        import publish_private
        (self.root / 'c.flac').write_bytes(b'clip')
        clips = self.root / 'hf/clips/pam'
        clips.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist([{'clip_id': 'c', 'audio_sha256': hashlib.sha256(b'clip').hexdigest(), 'audio_bytes': 4,
                                              'audio_path': 'c.flac', 'language': 'pam', 'source_id': 's', 'duration': 1.0,
                                              'in_local_publish_folder': False}]), clips / 'train.parquet')
        files, api = {}, SimpleNamespace(private=True, commits=0)
        api.dataset_info = lambda repo: SimpleNamespace(private=api.private)
        api.list_repo_tree = lambda *a, **k: list(files.values())

        def create_commit(repo, operations, **k):
            api.commits += 1
            for op in operations:
                data = Path(op.path_or_fileobj).read_bytes()
                files[op.path_in_repo] = SimpleNamespace(path=op.path_in_repo, size=len(data), blob_id='',
                                                         lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()))
            return SimpleNamespace(oid='commit')
        api.create_commit = create_commit
        a = SimpleNamespace(repo='org/name', dir=self.root / 'hf', language='pam', max_gib=1, scratch=self.root / 'scratch',
                            outputs=self.root)
        return api, files, lambda: publish_private.audio(api, a), a

    def done(self):
        text = self.out.getvalue()
        self.out.truncate(0)
        self.out.seek(0)
        return 'AUDIO-DONE' in text, text

    def test_audio_is_uploaded_checked_and_then_skipped(self):
        api, files, audio, a = self.hub()
        audio()
        self.assertTrue(self.done()[0])
        self.assertEqual([p.name for p in a.scratch.iterdir()], ['checked.jsonl'])
        with mock.patch.object(Path, 'read_bytes', side_effect=AssertionError('read a clip again')):
            audio()
        self.assertTrue(self.done()[0])
        self.assertEqual(api.commits, 1)
        next(iter(files.values())).lfs.sha256 = 'changed'
        with self.assertRaisesRegex(SystemExit, 'no longer the file'):
            audio()
        self.assertFalse(self.done()[0])

    def test_a_shard_without_a_record_is_built_again_and_compared(self):
        api, files, audio, a = self.hub()
        audio()
        a.scratch = self.root / 'another-scratch'
        self.done()
        audio()
        done, text = self.done()
        self.assertTrue(done)
        self.assertIn('already there, hash checked', text)
        self.assertEqual(api.commits, 1)
        a.scratch = self.root / 'third-scratch'
        next(iter(files.values())).lfs.sha256 = 'other'
        with self.assertRaisesRegex(SystemExit, '1 of 1 shards could not be checked'):
            audio()
        done, text = self.done()
        self.assertFalse(done)
        self.assertIn('present, not checked', text)
        self.assertEqual(api.commits, 1)

    def test_audio_asks_whether_the_dataset_is_private_at_the_start_and_at_the_end(self):
        api, files, audio, a = self.hub()
        audio()  # now every shard is there, so nothing below uploads
        self.done()
        api.private = False
        with self.assertRaisesRegex(SystemExit, 'not private'):
            audio()
        answers = iter([True, False])
        api.dataset_info = lambda repo: SimpleNamespace(private=next(answers))
        with self.assertRaisesRegex(SystemExit, 'not private'):
            audio()
        self.assertFalse(self.done()[0])


if __name__ == '__main__':
    unittest.main()
