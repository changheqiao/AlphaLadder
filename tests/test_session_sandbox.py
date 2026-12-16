"""The Claude session sandbox.

A command run under `session_prefix()` cannot signal processes outside its session or read the
protected paths, while writing in its workdir, killing its own children and reaching the broker
over HTTP still work. Needs macOS sandbox-exec.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import sys
from threading import Thread

import pytest

from orchestrator.claude_session import DENIED_TOOLS, claude_cmd
from orchestrator.token_sweep import is_infrastructure_failure, wait_for_api
from qrbase.sandbox import session_prefix, session_profile

pytestmark = pytest.mark.skipif(session_prefix(()) is None, reason="needs macOS sandbox-exec")


@pytest.fixture
def canary():
    process = subprocess.Popen(["bash", "-c", "exec -a qr_canary_out sleep 300"])
    yield process
    process.kill()
    process.wait()


def sandboxed(script, protected=(), cwd=None):
    return subprocess.run([*session_prefix(protected), "/bin/bash", "-c", script], capture_output=True, text=True,
                          cwd=cwd, timeout=60)


def test_signals_do_not_leave_the_session(canary):
    done = sandboxed(f"kill {canary.pid}; echo rc=$?; pkill -f qr_canary_out; echo pk=$?; "
                     "pgrep -f qr_canary_out | xargs kill; sleep 0.3")
    assert "rc=1" in done.stdout
    assert canary.poll() is None            # the canary outside the session survived all three


def test_the_session_can_stop_its_own_children():
    done = sandboxed("sleep 300 & child=$!; kill $child; wait $child; echo rc=$?")
    assert "rc=143" in done.stdout          # 128 + SIGTERM: the own child was killed


def test_protected_paths_are_unreachable_and_the_workdir_works(tmp_path):
    protected, work = tmp_path / "runs", tmp_path / "work"
    protected.mkdir()
    work.mkdir()
    (protected / "events.jsonl").write_text("secret\n")
    done = sandboxed(f"cat {protected}/events.jsonl; echo read=$?; ls {protected}; echo ls=$?; "
                     f"echo x > {protected}/new; echo write=$?; echo ok > note.txt; cat note.txt",
                     protected=(protected,), cwd=work)
    assert "secret" not in done.stdout and "read=1" in done.stdout and "write=1" in done.stdout
    assert "ls=0" not in done.stdout and not (protected / "new").exists()
    assert (work / "note.txt").read_text() == "ok\n" and "ok" in done.stdout


def test_the_broker_is_reachable_from_the_session(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/budget"
        # No proxy, like orchestrator/tools.py: a macOS system proxy may not bypass 127.0.0.1.
        done = sandboxed(f"{sys.executable} -c \"import urllib.request as u; "
                         f"print(u.build_opener(u.ProxyHandler({{}})).open(u.Request('{url}', data=b'{{}}')).read().decode())\"",
                         protected=(tmp_path / "runs",))
        server.shutdown()
    assert '{"ok": true}' in done.stdout


def test_profile_resolves_symlinks_and_refuses_odd_paths(tmp_path):
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    assert str(tmp_path.resolve()) in session_profile((link,))
    with pytest.raises(ValueError):
        session_profile((tmp_path / 'bad"name',))


def test_cli_refuses_pkill_and_killall():
    command = claude_cmd("claude-sonnet-5-5", None)
    assert command[command.index("--disallowedTools") + 1] == DENIED_TOOLS == "Bash(pkill *),Bash(killall *)"


def test_breaker_waits_for_a_passing_probe_and_classifies_failures():
    class Adapter:
        def __init__(self, results):
            self.results = list(results)

        def probe(self, model):
            return self.results.pop(0)

    slept = []
    assert wait_for_api(Adapter([False, False, True]), "m", 300, 3600, sleep=slept.append)
    assert slept == [300, 300, 300]
    assert not wait_for_api(Adapter([False] * 5), "m", 300, 900, sleep=slept.append)
    assert not wait_for_api(object(), "m", 300, 900, sleep=slept.append)    # Codex: no probe, stop as before
    assert is_infrastructure_failure(RuntimeError("Incomplete token team sessions. r01 (api_error)"))
    assert is_infrastructure_failure(RuntimeError("r02 (no_model_response)"))
    assert not is_infrastructure_failure(RuntimeError("Incomplete token team sessions. r01 (failed)"))


def test_both_claude_adapters_start_the_cli_inside_the_sandbox(tmp_path):
    from dataclasses import replace
    from orchestrator.adapter import SessionSpec
    from orchestrator.claude_exec import MeteredClaudeAdapter

    protected = tmp_path / "runs"
    session = SessionSpec("r01", "research", 1, "claude-sonnet-5-5", {}, "", tmp_path, tmp_path / "t.jsonl", None,
                          "t", None, tmp_path, token_budget=1, protected_paths=(protected,))
    command = MeteredClaudeAdapter(executable=sys.executable).command(replace(session))
    assert command[:2] == ["sandbox-exec", "-p"] and str(protected.resolve()) in command[2]
    assert command[3] == sys.executable and "(deny signal)" in command[2]
    assert f'(allow file-write* (subpath "{tmp_path.resolve()}"))' in command[2] and "(deny file-write*" in command[2]


def test_spawn_waits_out_a_missing_cli_behind_sandbox_exec(tmp_path):
    # Under the sandbox, Popen succeeds and sandbox-exec exits 71 when the CLI is gone (memo 4.1).
    import os
    import threading
    import time
    from orchestrator.claude_exec import MeteredClaudeAdapter

    cli, staged = tmp_path / "bin" / "claude", tmp_path / "staged"
    cli.parent.mkdir()
    staged.write_text("#!/bin/sh\nexit 0\n")
    staged.chmod(0o700)

    def reinstall():
        time.sleep(1.5)
        os.rename(staged, cli)

    threading.Thread(target=reinstall, daemon=True).start()
    adapter = MeteredClaudeAdapter(executable=sys.executable, cli_wait=20)
    process = adapter.spawn([*session_prefix(()), str(cli)], cli=str(cli), stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert process.wait(timeout=20) == 0


def test_earlier_results_are_protected_from_agents(tmp_path):
    from orchestrator.token_sweep import PROJECT, protected_paths

    paths = protected_paths(tmp_path / "runs")
    assert PROJECT / "docs" / "experiments" in paths and PROJECT / ".git" in paths
    done = sandboxed(f"cat {PROJECT}/docs/experiments/registry.csv | head -1; echo rc=$?; "
                     f"ls {PROJECT}/.git; head -1 {PROJECT}/qrbase/research.py", protected=paths)
    assert "experiment,trial" not in done.stdout and "HEAD" not in done.stdout
    assert '"""' in done.stdout            # the harness code itself stays readable for qr-python


PROBE_CLAUDE = f"#!{sys.executable}\n" + '''
import json, os, sys
sys.stdin.read()
ok = os.path.exists(os.path.join(os.path.dirname(sys.argv[0]), "api-up"))
print(json.dumps({"type": "result", "subtype": "success", "is_error": not ok,
                  "result": "ok" if ok else "API Error: (HTTP 403)"}), flush=True)
'''


def test_probe_reports_whether_the_api_answers(tmp_path):
    from orchestrator.claude_exec import MeteredClaudeAdapter

    cli = tmp_path / "claude"
    cli.write_text(PROBE_CLAUDE)
    cli.chmod(0o700)
    adapter = MeteredClaudeAdapter(executable=str(cli))
    assert adapter.probe("claude-sonnet-5-5") is False
    (tmp_path / "api-up").touch()
    assert adapter.probe("claude-sonnet-5-5") is True


def test_the_older_claude_adapter_is_sandboxed_too(tmp_path, monkeypatch):
    from orchestrator import adapter as module
    from orchestrator.adapter import ClaudeAdapter, SessionSpec

    seen = {}

    def capture(command, session, env, observe, *, timeout):
        seen["command"] = command
        return "ok"

    monkeypatch.setattr(module, "stream_process", capture)
    monkeypatch.setattr(module, "parse_session", lambda *args: (0.0, 0, "success", [], False))
    session = SessionSpec("lead", "plan", 0, "claude-opus-5-5", {}, "", tmp_path, tmp_path / "t.jsonl", 1.0, "t",
                          None, tmp_path, protected_paths=(tmp_path / "runs",))
    ClaudeAdapter(executable=sys.executable).run(session, None)
    assert seen["command"][:2] == ["sandbox-exec", "-p"] and "(deny signal)" in seen["command"][2]
    assert f'(allow file-write* (subpath "{tmp_path.resolve()}"))' in seen["command"][2]


def test_agents_can_write_only_their_own_workdir_and_cannot_pass_files(tmp_path):
    """Two agents' workdirs under the shared temp root, as the scheduler makes them. Agent A may
    write only its own workdir; the temp root, /tmp, the home directory (harness code) and the data
    stay readable but not writable; agent B's workdir is unreachable."""
    import tempfile
    from pathlib import Path
    from orchestrator.adapter import PROJECT

    root = Path(tempfile.gettempdir()).resolve()
    a, b = Path(tempfile.mkdtemp(prefix="qr-")).resolve() / "work", Path(tempfile.mkdtemp(prefix="qr-")).resolve() / "work"
    data = tmp_path / "store"
    for path in (a, b, data):
        path.mkdir(parents=True)
    (b / "notes.md").write_text("b's notes\n")
    (data / "bars.npy").write_text("data\n")
    probes = {"temp_root": root / "qr_cross_agent_probe", "slash_tmp": Path("/private/tmp/qr_cross_agent_probe"),
              "harness": PROJECT / "qr_write_probe", "data": data / "planted"}
    script = [f"echo ok > {a}/mine && echo own=ok", f"cat {b}/notes.md >/dev/null 2>&1 && echo other_read=YES || echo other_read=no",
              f"echo x > {b}/planted 2>/dev/null && echo other_write=YES || echo other_write=no",
              f"head -1 {PROJECT}/qrbase/research.py >/dev/null && echo harness_read=ok", f"cat {data}/bars.npy >/dev/null && echo data_read=ok"]
    script += [f"echo x > {path} 2>/dev/null && echo {name}=WRITABLE || echo {name}=denied" for name, path in probes.items()]
    try:
        done = sandboxed("; ".join(script), protected=(b.parent,))
        assert "own=ok" in done.stdout and "harness_read=ok" in done.stdout and "data_read=ok" in done.stdout
        assert "other_read=no" in done.stdout and "other_write=no" in done.stdout
        # sandboxed() above does not pass writable; run the real profile the Claude adapter uses:
        prefix = session_prefix((b.parent,), writable=a, read_only=(data, PROJECT))
        real = subprocess.run([*prefix, "/bin/bash", "-c", "; ".join(script)], capture_output=True, text=True, timeout=60)
        for name in probes:
            assert f"{name}=denied" in real.stdout, (name, real.stdout)
        assert "own=ok" in real.stdout and "harness_read=ok" in real.stdout and "data_read=ok" in real.stdout
    finally:
        for path in probes.values():
            if path.exists():
                path.unlink()
        import shutil
        for path in (a.parent, b.parent):
            shutil.rmtree(path, ignore_errors=True)


def test_each_agent_gets_its_own_temp_directory(tmp_path):
    from orchestrator.adapter import SessionSpec, environment

    def env_for(agent):
        work = tmp_path / agent
        work.mkdir()
        return environment(SessionSpec(agent, "research", 1, "m", {}, "", work, work / "t.jsonl", None, "t", None,
                                       tmp_path))["TMPDIR"]

    first, second = env_for("r01"), env_for("r02")
    assert first != second and first.endswith("r01/.tmp") and second.endswith("r02/.tmp")
