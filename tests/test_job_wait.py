"""A single agent command can outlast the short wait without re-issuing a scoring job."""
from io import BytesIO
import json
import os
import subprocess
import sys

import pytest

from orchestrator import local_broker, tools


class Clock:
    now = 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        assert 0 < seconds <= tools.POLL_SECONDS
        self.now += seconds


def test_one_command_waits_beyond_legacy_limit_and_skips_completed_jobs(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(tools, "time", clock)
    calls = []

    def request(action, data):
        assert action == "job"
        calls.append(data["job"])
        if data["job"] == "slow" and clock.now < 120:
            return {"status": "pending"}
        return {"status": "done", "result": data["job"]}

    result = tools.run_tool(["wait", "slow", "fast", "slow"], request)
    assert calls[:2] == ["slow", "fast"] and calls.count("fast") == 1
    assert 120 <= clock.now <= 121
    assert result == {"status": "done", "pending": [], "timed_out": False, "jobs": {
        job: {"status": "done", "result": job} for job in ("slow", "fast")}}


def test_shared_deadline_preserves_terminal_results_and_lists_unfinished(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(tools, "time", clock)

    def request(action, data):
        if data["job"] == "bad":
            return {"status": "failed", "error": "bad input"}
        return {"status": "pending", "trial_jobs_queued_or_running": 2}

    result = tools.run_tool(["wait", "bad", "a", "b", "--timeout", "2.5"], request)
    assert result["pending"] == ["a", "b"] and result["timed_out"]
    assert result["jobs"]["bad"]["error"] == "bad input"
    assert result["jobs"]["a"]["trial_jobs_queued_or_running"] == 2
    assert clock.now == 2.5


@pytest.mark.parametrize("command", ["submit", "quick", "evaluate"])
def test_wait_for_enqueues_once_and_preserves_existing_fields(command, tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(tools, "time", clock)
    calls = []
    source = tmp_path / "example.py"
    source.write_text("# factor")
    argv = {"submit": ["submit", str(source), "--name", "a", "--why", "b"],
            "quick": ["quick", str(source)], "evaluate": ["evaluate", "a"]}[command]

    def request(action, data):
        calls.append(action)
        assert "wait" not in data and "wait_for" not in data
        if action == command:
            return {"job": "one", "factor_id": "a"}
        assert action == "job" and data == {"job": "one"}
        return {"status": "pending"} if clock.now < 95 else {"status": "done", "result": 9}

    result = tools.run_tool([*argv, "--wait-for", "100"], request)
    assert result == {"job": "one", "factor_id": "a", "status": "done", "result": 9}
    assert calls.count(command) == 1
    calls.clear()
    tools.run_tool([*argv, "--no-wait"] if command == "quick" else argv, request)
    assert calls == [command]


@pytest.mark.parametrize("argv", [
    ["wait"], ["wait", "a", "--timeout", "inf"], ["wait", "a", "--timeout", "-1"],
    ["quick", "a", "--wait-for", "10", "--no-wait"], ["evaluate", "a", "--wait-for", "nan"],
    ["evaluate", "a", "--wait-for", "0"],
])
def test_bad_arguments_never_enqueue(argv):
    with pytest.raises(SystemExit) as error:
        tools.run_tool(argv, lambda *_: pytest.fail("unexpected broker call"))
    assert error.value.code == 2


def test_qr_wait_private_channel_exit_codes_and_session_auth(tmp_path):
    tools.install_tools(tmp_path)

    def request(action, data):
        assert action == "job"
        if data["job"] == "bad":
            return {"status": "failed", "error": "bad factor"}
        if data["job"] == "slow":
            return {"status": "pending"}
        return {"status": "done", "result": 42}

    with local_broker.channel(tmp_path, request, "token") as endpoint:
        def run(*argv, token="token"):
            env = {**os.environ, "QR_BROKER_URL": endpoint, "QR_TOKEN": token}
            return subprocess.run([tmp_path / "qr-wait", *argv], cwd=tmp_path, env=env,
                                  capture_output=True, text=True, timeout=10)

        done = run("good")
        assert done.returncode == 0 and json.loads(done.stdout)["jobs"]["good"]["result"] == 42
        failed = run("bad", "good")
        assert failed.returncode == 1 and json.loads(failed.stdout)["jobs"]["bad"]["error"] == "bad factor"
        pending = run("slow", "--timeout", "0.05")
        assert pending.returncode == 124 and json.loads(pending.stdout)["pending"] == ["slow"]
        denied = run("good", token="invalid")
        assert denied.returncode == 2 and "Invalid session token" in denied.stderr and not denied.stdout


def test_lookup_http_uses_authenticated_job_request_and_explicit_timeout(monkeypatch, capsys):
    monkeypatch.setattr(tools, "time", Clock())
    monkeypatch.setenv("QR_BROKER_URL", "http://test.invalid")
    monkeypatch.setenv("QR_TOKEN", "test-token")
    monkeypatch.setattr(sys, "argv", ["qr-evaluate", "--job", "one", "--wait-for", "0.25"])

    class FakeBroker:
        def open(self, req, timeout):
            assert req.full_url == "http://test.invalid/job"
            assert req.get_header("Authorization") == "Bearer test-token"
            assert json.loads(req.data) == {"job": "one"}
            return BytesIO(b'{"status": "pending"}')

    monkeypatch.setattr(tools, "build_opener", lambda proxy: FakeBroker())
    assert tools.main() == 124
    result = json.loads(capsys.readouterr().out)
    assert result["timed_out"] and result["job"] == "one"
    assert "qr-wait one" in result["note"]
