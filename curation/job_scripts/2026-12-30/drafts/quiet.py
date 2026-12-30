"""Keep heavy jobs away from timed runs on a shared machine. Standard library only.

A timed run is on while a task's own last line about it in the shared log ('- HH:MM  TASK  timed run ...') does not say that
it ended, or while another process holds the lock file. Waiting has a limit. At the limit the job stops with a message; it
never goes on during a timed run.
"""
import ctypes
import datetime
import os
import re
import signal
import subprocess
import sys
import time

# A line is about a timed run only if the task's text starts with it. After "ended" and the like the sentence has to stop or give
# a detail such as a time or rc: "timed run finished loading the model" is not an end. Any other wording keeps the job waiting.
LINE = re.compile(r'- \S+\s+(\S+)\s+(?:(?:starting|started|start|now|queued)[\s:,-]+){0,2}'
                  r'(?:(?:the|a|my|new|next|last|final|another|first|second|third|fourth|fifth|\d+(?:st|nd|rd|th))\s+){0,2}'
                  r'timed\s+(?:run|retest|check|chain)s?\b'
                  r'([\s:,;-]+(?:(?:is|are|has|have)\s+)?(?:ended|finished|done|completed?|stopped)'
                  r'(?=\s*(?:$|[.,;:(|]|\d|(?:at|rc|ok|for\s+T\d+)\b)))?', re.I)


def say(text):
    print(f'{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S} UTC', text, flush=True)


def timed_runs(lines):
    """The tasks that have a timed run on."""
    running = set()
    for line in lines:
        m = LINE.match(line)
        if m:
            (running.discard if m[2] else running.add)(m[1])
    return running


def lock_held(path):
    """Is the lock file locked? Reads /proc/locks and never takes the lock, so it cannot get in the way of a timed run."""
    st = os.stat(path)
    key = f'{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}'
    with open('/proc/locks', encoding='ascii') as f:
        return any(key in line.split() for line in f if '->' not in line)  # '->' marks a process that waits for the lock


def busy(log=None, lock=None):
    """Why a heavy job must not run now, or an empty string. A wrong path is an error, not a quiet machine."""
    why = []
    if log:
        with open(log, encoding='utf-8') as f:
            why = [f'timed run of {t}' for t in sorted(timed_runs(f))]
    if lock and lock_held(lock):
        why.append(f'{lock} is held')
    return ', '.join(why)


def wait_quiet(log=None, lock=None, max_hours=6, poll=30):
    """Return when no timed run is on. After max_hours, stop the job."""
    start, last = time.monotonic(), None
    while True:
        why = busy(log, lock)
        if not why:
            if last:
                say('the wait is over')
            return
        if why != last:
            say(f'waiting: {why} (limit {max_hours:g} h)')
            last = why
        if time.monotonic() - start >= max_hours * 3600:
            say(f'STOP: still not quiet after {max_hours:g} h: {why}')
            raise SystemExit('STOP: nothing was done during the wait. If the timed run is over, let its task log '
                             '"timed run ended"; then start the same command again.')
        time.sleep(poll)


def tie_to_parent(parent):
    """Linux: the kernel kills this process when its parent ends, however the parent ends."""
    if not sys.platform.startswith('linux') or ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise SystemExit('STOP: this process cannot be tied to its guard, so it does not run')
    if os.getppid() != parent:  # the parent ended before the line above
        raise SystemExit('STOP: the guard of this job is gone')


def guard(command, log=None, lock=None, max_hours=6, poll=2, env=None):
    """Run a command that can be started again, only while the machine is quiet. End it when a timed run begins, then start it
    again. Returns its exit code. The command must call tie_to_parent, so that it does not go on without its guard."""
    while True:
        wait_quiet(log, lock, max_hours, min(poll * 15, 30))
        child = subprocess.Popen(command, env=env)
        try:
            while True:
                try:
                    return child.wait(poll)
                except subprocess.TimeoutExpired:
                    why = busy(log, lock)
                if why:
                    say(f'ending the job in progress: {why}')
                    break
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
