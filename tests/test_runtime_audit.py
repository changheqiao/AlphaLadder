import csv
import json

from analysis.runtime_audit import report


def save(trial, events, adapter="OfflineCodex", finished=True):
    rows = [dict(type="trial_started", adapter=adapter), *events]
    if finished:
        rows.append(dict(type="trial_finished"))
    (trial / "events.jsonl").write_text("".join(json.dumps(dict(seq=i, **e)) + "\n"
                                                for i, e in enumerate(rows, 1)))


def sessions():
    manager = dict(agent="m", phase="direct", round=0)
    worker = dict(agent="w", phase="research", round=1)
    guard = dict(foreground_calls=8, foreground_timeouts=1)
    return [
        dict(type="rolling_grant", stage="direct", grants={"m": 240}, work_targets={"m": 100}),
        dict(type="session_started", token_budget=240, **manager),
        dict(type="session_ended", tokens={"charged_tokens": 60, "total_tokens": 90}, **manager),
        dict(type="org_phase", agent="m", phase="direct", round=1, target=100, charged=60),
        dict(type="session_started", token_budget=600, **worker),
        dict(type="token_usage", tokens={"charged_tokens": 200}, **worker),
        dict(type="token_usage", tokens={"charged_tokens": 300}, **worker),
        dict(type="session_ended", tokens={"charged_tokens": 300}, guard=guard, **worker),
        dict(type="guard_hit", **worker, **guard),
        dict(type="agent_done", agent="w", charged_tokens=300),
    ]


def test_refusals_waits_and_job_outcomes_are_separate_from_closed_session_costs(tmp_path):
    worker = dict(agent="w", phase="research", round=1)
    save(tmp_path, [
        *sessions()[:5],
        dict(type="job_queued", job="j1", action="quick", **worker),
        dict(type="job_started", job="j1", action="quick", queue_seconds=0.5, **worker),
        dict(type="job_queued", job="j2", action="submit", **worker),
        dict(type="rejected", action="evaluate", reason="busy: private queue", **worker),
        dict(type="rejected", action="evaluate", reason="invalid input", **worker),
        dict(type="queue_backpressure", available=0, paused=False, blocked=False, **worker),
        dict(type="job_failed", job="j2", action="submit", error="private contents", **worker),
        dict(type="queue_backpressure", available=0, paused=True, blocked=True, **worker),
        dict(type="job_finished", job="j1", action="quick", seconds=3, **worker),
        *sessions()[5:],
    ])
    out = tmp_path / "runtime"
    result = report(tmp_path, out)
    assert result == json.loads((out / "summary.json").read_text())
    assert result["status"] == "event_only" and not result["partial"]
    assert result["closed_sessions"] == 2 and result["charged_tokens"] == 360
    assert result["manager_assigned"] == 100 and result["manager_charged"] == 60
    assert result["foreground_sessions"] == result["foreground_timeouts"] == 1
    assert result["foreground_calls"] == 8
    assert result["job_timings"]["quick"]["queue_seconds"]["sum"] == .5
    assert result["job_timings"]["quick"]["job_seconds"] == {
        "n": 1, "sum": 3.5, "p95": 3.5, "above_90s": 0, "above_600s": 0}
    assert result["job_timings"]["quick"]["scoring_seconds"]["p95"] == 3
    assert result["queued"] == 2 and result["completed"] == result["failed"] == result["busy_refusals"] == 1
    assert result["by_action"]["quick"] == dict(queued=1, completed=1, failed=0, busy_refusals=0)
    assert result["by_action"]["submit"] == dict(queued=1, completed=0, failed=1, busy_refusals=0)
    assert result["by_action"]["evaluate"] == dict(queued=0, completed=0, failed=0, busy_refusals=1)
    assert result["queue_backpressure"] == 2 and result["paused_waits"] == result["blocked_waits"] == 1
    assert result["poll_requests"] is result["poll_charged"] is None
    with (out / "by_phase.csv").open() as stream:
        direct, research = csv.DictReader(stream)
    assert direct["phase"] == "direct" and direct["manager_assigned"] == "100"
    assert research["phase"] == "research" and research["queued"] == "2" and research["poll_requests"] == ""
    assert all("private" not in file.read_text() for file in out.iterdir())


def test_only_verified_pure_polls_carry_over_and_session_breakdown_must_reconcile(tmp_path):
    save(tmp_path, sessions())
    root = tmp_path / "behavior"
    root.mkdir()
    out = root / "runtime"
    data = dict(behavior_status="verified", behavior_poll_requests=1, behavior_poll_charged=10,
                totals=dict(sessions=2, charged_tokens=360, job_wait_requests=4, job_wait_charged=200))
    (root / "summary.json").write_text(json.dumps(data))
    rows = "phase,charged_tokens,poll_requests,poll_charged\ndirect,60,0,0\nresearch,300,1,10\n"
    (root / "sessions.csv").write_text(rows)
    verified = report(tmp_path, out)
    assert verified["status"] == "verified" and verified["poll_requests"] == 1 and verified["poll_charged"] == 10
    assert verified["by_phase"]["direct"]["poll_requests"] == 0
    assert verified["by_phase"]["research"]["poll_charged"] == 10
    (root / "sessions.csv").write_text(rows.replace("300,1,10", "300,2,10"))
    assert report(tmp_path, out)["by_phase"]["research"]["poll_requests"] is None
    data["behavior_status"] = "incomplete"
    (root / "summary.json").write_text(json.dumps(data))
    assert report(tmp_path, out)["poll_requests"] is None
    data["behavior_status"] = "verified"
    (root / "summary.json").write_text(json.dumps(data))
    save(tmp_path, sessions(), adapter="PipedScriptedOrg")
    assert report(tmp_path, out)["poll_requests"] is None


def test_truncated_events_and_dangling_work_leave_partial_evidence(tmp_path):
    records = [*sessions()[:7], dict(type="job_queued", job="j1", action="submit", phase="research")]
    save(tmp_path, records, finished=False)
    with (tmp_path / "events.jsonl").open("a") as stream:
        stream.write('{"seq":')
    out = tmp_path / "runtime"
    result = report(tmp_path, out)
    assert result["partial"] and not result["finished"] and result["event_error"] == "JSONDecodeError"
    assert result["closed_sessions"] == 1 and result["charged_tokens"] == 60
    assert result["open_sessions"] == result["pending_jobs"] == 1
    assert result["poll_requests"] is None and result["failed"] == 0
    save(tmp_path, records)
    assert report(tmp_path, out)["partial"]


def test_conflicting_job_terminals_cannot_double_count(tmp_path):
    job = dict(job="j1", action="quick", phase="research")
    save(tmp_path, [dict(type=kind, **job) for kind in ("job_queued", "job_finished", "job_failed")])
    result = report(tmp_path, tmp_path / "runtime")
    assert result["status"] == "incomplete" and result["event_error"] == "ValueError"
    assert result["completed"] == 1 and result["failed"] == 0
