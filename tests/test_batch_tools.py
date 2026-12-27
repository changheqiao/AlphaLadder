"""Local-only tests for session-scoped scoring clients and admission backpressure."""
import json
import os
import subprocess

import pytest

from orchestrator import batch_tools as client, local_broker, tools


READY = {"available": 1, "paused": False, "blocked": False}
BUSY = "busy: the scoring queue is full. Retry in a minute; this refusal is not counted as a try"


class Clock:
    now = 0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        assert 0 < seconds <= tools.POLL_SECONDS
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    value = Clock()
    monkeypatch.setattr(client, "time", value)
    monkeypatch.setattr(tools, "time", value)
    return value


@pytest.fixture
def run(tmp_path):
    def batch(rows, request, *flags):
        path = tmp_path / "batch.json"
        path.write_text(json.dumps(rows))
        return client.run_batch([str(path), *flags], request)
    return batch


def test_mixed_rows_keep_all_template_arguments_and_broker_results(run, clock, tmp_path):
    source = tmp_path / "test.py"
    source.write_text("# example")
    rows = [
        ["quick", str(source), "--days", "12", "--item", "idea"],
        ["submit", str(source), "--name", "a", "--why", "b", "--builds-on", "id", "--item", "idea",
         "--scope", "team", "--skip-gate", "--directive", "d", "--hypothesis", "h", "--family", "f"],
        ["evaluate", "id", "--scope", "template", "--folds", "[1, 2]"],
    ]
    expected = [tools.run_tool([*row, "--no-wait"] if row[0] == "quick" else row, lambda op, data: (op, data))
                for row in rows]
    sent, polls = [], []

    def request(action, data):
        if action == "capacity":
            assert data == {}
            return READY
        if action == "job":
            job = data["job"]
            polls.append(job)
            if job == "quick" and clock.now < 2:
                return {"status": "pending"}
            if job == "evaluate":
                return {"status": "failed", "error": "score failed"}
            return {"status": "done", "result": job}
        sent.append((action, data))
        if action == "quick":
            source.write_text("# changed after preflight")
        if action == "evaluate":
            assert polls == ["quick", "submit"]
        return {"job": action, "factor_id": "id"}

    result = run(rows, request)
    assert sent == expected and polls.count("submit") == polls.count("evaluate") == 1
    assert result == {"status": "failed", "timed_out": False, "pending": [], "not_started": [], "rows": [
        {"job": "quick", "factor_id": "id", "status": "done", "result": "quick"},
        {"job": "submit", "factor_id": "id", "status": "done", "result": "submit"},
        {"job": "evaluate", "factor_id": "id", "status": "failed", "error": "score failed"},
    ]}


def test_deadline_includes_full_queue_pause_and_busy_race(run, clock):
    attempts = []

    def request(action, data):
        if action == "capacity":
            return {**READY, "available": int(clock.now > 0), "paused": clock.now < 0.2}
        if action == "job":
            assert data == {"job": "one"}
            return {"status": "pending"}
        attempts.append(data["ids"])
        if len(attempts) == 1:
            raise ValueError(BUSY)
        return {"job": "one"}

    result = run([["evaluate", "a"], ["evaluate", "b"]], request, "--parallel", "1", "--timeout", "1")
    assert attempts == [["a"], ["a"]] and clock.now == 1
    assert result == {"status": "pending", "timed_out": True, "pending": ["one"], "not_started": [1],
                      "rows": [{"status": "pending", "job": "one"}, {"status": "not_started"}]}


def test_capacity_latency_cannot_start_a_late_job(run, clock):
    def request(action, data):
        assert action == "capacity"
        clock.now += 1
        return READY

    result = run([["evaluate", "a"]], request, "--timeout", "1")
    assert result["timed_out"] and not result["pending"] and result["not_started"] == [0]


def test_late_receipt_preserved_even_when_deadline_passes_during_submission(run, clock):
    def request(action, data):
        if action == "capacity":
            return READY
        assert action == "evaluate"
        clock.now += 1
        return {"job": "late"}

    result = run([["evaluate", "a"], ["evaluate", "b"]], request, "--timeout", "1")
    assert result["timed_out"] and result["pending"] == ["late"] and result["not_started"] == [1]
    assert result["rows"][0]["job"] == "late"


@pytest.mark.parametrize("response", [{**READY, "blocked": True}, {"available": 2}, {**READY, "available": True}])
def test_blocked_or_invalid_capacity_is_terminal(run, clock, response):
    def request(action, data):
        assert action == "capacity"
        return response

    result = run([["evaluate", "a"]], request)
    assert result["status"] == "failed" and result["not_started"] == [0] and clock.now == 0


@pytest.mark.parametrize("reason", [
    "Downstream capacity: no factor slots remaining for you this step",
    "Your seat does not submit factors", "busy: another error", "busy: the scoring queue is full.",
])
def test_no_retry_for_template_rejections_or_unknown_busy(run, tmp_path, reason):
    source = tmp_path / "a.py"
    source.write_text("# factor")
    sent = []

    def request(action, data):
        if action == "capacity":
            return READY
        sent.append(action)
        raise ValueError(reason)

    result = run([["submit", str(source), "--name", "a", "--why", "w"]], request)
    assert sent == ["submit"]
    assert result["rows"] == [{"status": "failed", "error": reason}]


def test_batch_preserves_hard_stage_restriction_and_records_one_refusal(run, tmp_path, engine, clock):
    from orchestrator.adapter import SessionResult
    from orchestrator.events import read_events
    from orchestrator.org import broker as org, template
    from orchestrator.org.rules import Rules
    from orchestrator.org.scripted import noise

    rules = Rules(template.load("functional"))
    broker = org.OrgBroker(tmp_path / "team", engine, structure="token_team", researchers=rules.workers,
                           visibility="shared_ledger", rules=rules, binding="hard", shared_runtime=True)
    try:
        broker.open_round(1)
        broker.open_step("idea", 1)
        token = broker.open_session("r01", "research", None)
        try:
            def request(action, data):
                broker.paused = "test" if clock.now < 1 else None
                return broker.call(token, action, data)

            source = tmp_path / "factor.py"
            source.write_text(noise(5))
            result = run([["submit", str(source), "--name", "a", "--why", "b"]], request)
            assert result["status"] == "failed" and "Refused:" in result["rows"][0]["error"]
            assert broker.counts["submit", "refused"] == 1
            assert broker.submits == 0 and not broker.jobs
            waits = [e for e in read_events(broker.directory / "events.jsonl") if e["type"] == "queue_backpressure"]
            assert len(waits) == 1 and waits[0]["paused"] and 1 <= clock.now < 2
        finally:
            broker.close_session(token, SessionResult(broker.directory / "transcript"))
    finally:
        broker.close()


@pytest.mark.parametrize("lost", ["submit", "job"])
def test_transport_failure_keeps_admitted_ids_and_does_not_retry(run, tmp_path, lost):
    source = tmp_path / "a.py"
    source.write_text("# factor")
    sent = []

    def request(action, data):
        if action == "capacity":
            return READY
        sent.append(action)
        if action == lost:
            raise TimeoutError("reply lost")
        return {"job": action}

    rows = [["evaluate", "id"], ["submit", str(source), "--name", "a", "--why", "w"], ["evaluate", "other"]]
    result = run(rows, request)
    assert result["status"] == "failed" and sent.count("submit") == 1 and result["not_started"] == [2]
    assert result["pending"] == (["evaluate"] if lost == "submit" else ["evaluate", "submit"])
    if lost == "submit":
        assert "uncertain" in result["error"] and result["rows"][1]["status"] == "failed"


@pytest.mark.parametrize("invalid", [
    {}, [], [["evaluate", "a"]] * 33, ["evaluate"], [[]], [["budget"]], [["evaluate", 1]],
    [["evaluate", "a", "--wait"]], [["evaluate", "--job=foo"]], [["evaluate", "a", "--wait-for", "1"]],
    [["evaluate", "a", "--sc", "team"]], [["evaluate", "a", "--unknown"]],
    [["evaluate", "a", "--folds", "{"]], [["evaluate"]], [["submit", "no.py"]],
    [["quick", "a.py", "--no-wait"]], [["quick", "missing.py"]],
])
def test_validation_of_all_rows_precedes_any_broker_call(run, invalid):
    rows = [["evaluate", "valid"], *invalid] if isinstance(invalid, list) and invalid else invalid
    with pytest.raises(ValueError):
        run(rows, lambda *_: pytest.fail("should not send any request"))


@pytest.mark.parametrize("flags", [["--parallel", "0"], ["--parallel", "3"], ["--timeout", "inf"],
                                   ["--timeout", "0"], ["--time", "1"]])
def test_invalid_cli_settings_never_admit(run, flags):
    with pytest.raises(SystemExit):
        run([["evaluate", "id"]], lambda *_: pytest.fail("unexpected request"), *flags)


@pytest.mark.parametrize("action", ["quick", "submit", "evaluate"])
def test_single_waiting_clients_share_capacity_and_scoring_time(clock, tmp_path, action):
    source = tmp_path / "factor.py"
    source.write_text("# factor")
    argv = {"quick": ["quick", str(source)], "evaluate": ["evaluate", "id", "--wait"],
            "submit": ["submit", str(source), "--name", "a", "--why", "w", "--wait-for=2"]}[action]
    calls = []

    def request(operation, data):
        calls.append(operation)
        if operation == "capacity":
            return {**READY, "available": int(clock.now >= 1)}
        if operation == "job":
            return {"status": "pending"}
        return {"job": "one", "factor_id": "id"}

    result = client.run_scoring_tool(argv, request)
    assert result["job"] == "one" and result["timed_out"] and "qr-wait one" in result["note"]
    assert calls[0] == "capacity" and calls.count(action) == 1 and calls.count("job") > 0
    assert clock.now == (2 if action == "submit" else tools.JOB_WAIT_SECONDS)


def test_async_commands_and_lookups_unchanged(tmp_path):
    source = tmp_path / "factor.py"
    source.write_text("# factor")
    calls = []

    def request(action, data):
        calls.append(action)
        return {"status": "done"} if action == "job" else {"job": "one"}

    for argv in (["quick", str(source), "--no-wait"], ["evaluate", "id"],
                 ["submit", str(source), "--name", "a", "--why", "w"],
                 ["evaluate", "--job", "one", "--wait-for", "1"]):
        client.run_scoring_tool(argv, request)
    assert calls == ["quick", "evaluate", "submit", "job"]


def test_single_capacity_timeout_has_no_id_or_polling_instructions(clock):
    def request(action, data):
        assert action == "capacity"
        return {**READY, "available": 0}

    result = client.run_scoring_tool(["evaluate", "id", "--wait-for", "2"], request)
    assert clock.now == 2 and result["status"] == "not_started" and result["timed_out"]
    assert "job" not in result and "qr-wait" not in result["note"]


def test_single_submit_preserves_refusals_and_resumes_only_confirmed_busy_races(tmp_path, clock):
    source = tmp_path / "factor.py"
    source.write_text("# factor")
    attempts = []

    def request(action, data):
        if action == "capacity":
            return READY
        assert action == "submit"
        attempts.append(data)
        raise ValueError(BUSY if len(attempts) == 1 else "Refused: stage rule")

    argv = ["submit", str(source), "--name", "x", "--why", "test", "--wait-for", "1"]
    with pytest.raises(ValueError, match="Refused: stage rule"):
        client.run_scoring_tool(argv, request)
    assert len(attempts) == 2 and attempts[0] == attempts[1] and 0 < clock.now < 1


def test_opt_in_shell_shims_and_session_auth(tmp_path):
    tools.install_tools(tmp_path)
    assert not (tmp_path / "qr-batch").exists()
    client.install_batch_tools(tmp_path)
    path = tmp_path / "batch.json"
    admissions = []

    def request(action, data):
        if action == "capacity":
            return READY
        if action == "job":
            return {"status": {"good": "done", "bad": "failed", "slow": "pending"}[data["job"]]}
        assert action == "evaluate"
        admissions.append(data["ids"][0])
        return {"job": data["ids"][0]}

    with local_broker.channel(tmp_path, request, "token") as endpoint:
        def invoke(*args, token="token"):
            env = {**os.environ, "QR_BROKER_URL": endpoint, "QR_TOKEN": token}
            return subprocess.run([tmp_path / args[0], *args[1:]], cwd=tmp_path, env=env,
                                  text=True, capture_output=True, timeout=10)

        path.write_text('[["evaluate","good"]]')
        denied = invoke("qr-batch", path, token="wrong")
        assert denied.returncode != 0 and "Invalid session token" in denied.stdout and not admissions
        assert invoke("qr-batch", path).returncode == 0
        assert invoke("qr-evaluate", "good", "--wait").returncode == 0
        path.write_text('[["evaluate","bad"]]')
        assert invoke("qr-batch", path).returncode == 1
        path.write_text('[["evaluate","slow"]]')
        pending = invoke("qr-batch", path, "--timeout", "0.2")
        assert pending.returncode == 124 and json.loads(pending.stdout)["pending"] == ["slow"]
        assert admissions == ["good", "good", "bad", "slow"]
