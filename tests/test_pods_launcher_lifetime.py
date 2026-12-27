"""Simulate loss of a launcher group with two disposable local FIFO brokers.

No trial, model, user-supplied PID or live queue is involved. The temporary
launcher signals only its own new group. The two workers exit on stdin EOF.
"""

import errno
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]

BROKER = """
import os, sys
from pathlib import Path
from orchestrator.local_broker import channel
with channel(Path(sys.argv[1]), lambda action, data: 'ok', 'test-only') as address:
    print(address, flush=True)
    sys.stdin.readline()
"""

LAUNCHER = """
import json, os, signal, subprocess, sys
from orchestrator.local_broker import post
if os.getpid() != os.getpgrp() or os.getsid(0) != os.getpid():
    raise RuntimeError('Expected a private test session')
def worker(isolated):
    argv = [sys.executable, '-B', '-c', sys.argv[1], sys.argv[2]]
    if not isolated:
        argv.insert(0, 'nohup')
    return subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, start_new_session=isolated)
def check(address):
    try:
        return post(address, 'test-only', 'ping', {})
    except OSError as exc:
        return exc.errno
with worker(False) as legacy, worker(True) as isolated:
    addresses = [p.stdout.readline().strip() for p in (legacy, isolated)]
    if os.getpgid(legacy.pid) != os.getpgrp() or os.getpgid(isolated.pid) != isolated.pid:
        raise RuntimeError('Unexpected test process groups')
    def ping():
        return [post(a, 'test-only', 'ping', {}) for a in addresses]
    before = ping()
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.killpg(os.getpgrp(), signal.SIGHUP)
    hangup = ping()
    os.killpg(os.getpgrp(), signal.SIGTERM)
    code = legacy.wait(timeout=3)
    after = [check(a) for a in addresses]
    isolated.stdin.close()
    isolated.wait(timeout=3)
    print(json.dumps(dict(before=before, hangup=hangup, exit=code, after=after)))
"""


@pytest.mark.skipif(
    os.name != "posix" or not shutil.which("nohup"), reason="POSIX FIFO launch"
)
def test_disposable_launch_group(tmp_path):
    run = subprocess.run(
        [sys.executable, "-B", "-c", LAUNCHER, BROKER, str(tmp_path)],
        cwd=ROOT,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=12,
    )
    assert run.returncode == 0, run.stderr
    actual = json.loads(run.stdout)
    assert actual == dict(
        before=["ok", "ok"],
        hangup=["ok", "ok"],
        exit=-signal.SIGTERM,
        after=[errno.ENXIO, "ok"],
    )
