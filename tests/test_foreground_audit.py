"""Recorded Codex schema fixtures only. No shell commands or model calls run."""
import json

import pytest

from analysis import agent_behavior as ab
from analysis import functional_behavior as fb
from analysis.leakage_audit import network_hits, transcript_texts
from orchestrator import audit, foreground_audit as fg, trajectory


def write(path, data):
    path.write_text("".join(json.dumps(x) + "\n" for x in data))


def item(command, key="item_0", **result):
    payload = dict(exit_code=0, timed_out=False, truncated=False, output="ok") | result
    return dict(type="mcp_tool_call", id=key, server="qr_foreground", tool="run",
                arguments=dict(command=command, timeout_seconds=60), status="completed", error=None,
                result={"content": [{"type": "text", "text": json.dumps(payload)}]})


def lifecycle(done):
    return [dict(type="item.started", item=dict(done, result=None, status="in_progress")),
            dict(type="item.completed", item=done)]


def stamp(ms):
    return f"1970-01-01T00:00:00.{ms:03d}+00:00"


def completion(done, start=20, end=85):
    return dict(type="event_msg", timestamp=stamp(end), payload=dict(
        type="item_completed", started_at_ms=start, completed_at_ms=end,
        item=dict(done, id="call_1", type="McpToolCall")))


def test_result_keeps_transport_and_exit_failures_separate():
    good = item("qr-budget")
    assert fg.foreground_command(good) == "qr-budget"
    assert fg.foreground_result(good)["aggregated_output"] == "ok"
    assert not fg.foreground_result(good)["is_error"]
    for other in (dict(good, server="other"), dict(good, tool="read"), dict(good, type="unknown"),
                  dict(good, arguments="invalid json")):
        assert fg.foreground_command(other) is None and fg.foreground_result(other) is None
    failure = item("qr-quick f.py", exit_code=124, timed_out=True, truncated=True, output="Permission denied")
    decoded = fg.foreground_result(failure)
    assert decoded["is_error"] and decoded["timed_out"] and decoded["truncated"]
    assert decoded["exit_code"] == 124 and decoded["aggregated_output"] == "Permission denied"
    blocked = dict(good, status="failed", result=None, error={"message": "requires approval"})
    assert fg.foreground_result(blocked)["is_error"]
    assert fg.foreground_result(dict(good, result={"content": [{"text": "invalid"}]}))["is_error"]


def test_inspect_and_network_audit_include_interrupted_attempts_once(tmp_path):
    path = tmp_path / "transcript.jsonl"
    done = item("qr-python /outside/project.py", output="https://result.invalid")
    pending = item("echo https://example.invalid", key="item_1")
    write(path, lifecycle(done) + lifecycle(pending)[:1])
    result = audit.inspect(path, tmp_path, tmp_path)
    assert result["scratch_analyses"] == 1 and len(result["flagged"]) == 1
    commands = list(transcript_texts(path))
    assert commands == [("command", done["arguments"]["command"]), ("command", pending["arguments"]["command"])]
    assert len([hit for _, text in commands for hit in network_hits(text)]) == 1
    first, second = trajectory.parse_transcript(path)
    assert first["tool_calls"][0]["result"]["line"] == 2
    assert second["tool_calls"][0]["result"] is None


def test_script_submissions_and_decisions_share_the_launch_step(tmp_path):
    root = tmp_path / "sessions" / "batch"
    root.mkdir(parents=True)
    done = item("qr-python batch.py")
    write(root / "transcript.jsonl", lifecycle(done))
    # The CLI clock was polled after the work. Rollout has the actual interval.
    write(root / "line-times.jsonl", [dict(time=stamp(90)), dict(time=stamp(91))])
    write(root / "rollout.jsonl", [completion(done)])
    records = [
        dict(type="session_started", agent="r01", session="batch", round=1, phase="research"),
        dict(type="submit", agent="r01", round=1, factor_id="a"),
        dict(type="submit", agent="r01", round=1, factor_id="b"),
        dict(type="handover", agent="r01", round=1, kind="results", results={}),
        dict(type="session_ended", agent="r01", round=1),
    ]
    write(tmp_path / "events.jsonl", [dict(row, time=stamp(i * 18), seq=i) for i, row in enumerate(records, 1)])
    write(tmp_path / "trial.json", [dict(code={"fixture": True})])
    result = [r for _, r in trajectory.read_jsonl(trajectory.build(tmp_path))]
    step, = [r for r in result if r["kind"] == "step"]
    call, = step["tool_calls"]
    assert call["input"] == done["arguments"] and call["name"] == fg.NAME
    assert call["rollout_id"] == "call_1" and call["result"]["aggregated_output"] == "ok"
    assert step["line"] == 1 and call["result"]["line"] == 2
    assert [r["step"] for r in result if r["kind"] == "signal"] == [0, 0]
    assert [r["inputs"]["step"] for r in result if r["kind"] == "decision"] == [0]


def rollout(command):
    usage = dict(input_tokens=100, cached_input_tokens=80, output_tokens=10, reasoning_output_tokens=4)
    launch = dict(type="function_call", name="run", namespace="mcp__qr_foreground", call_id="call_1",
                  arguments=json.dumps(dict(command=command, timeout_seconds=60)))
    return [dict(type="session_meta", payload=dict(id="t")),
            dict(type="response_item", payload=launch, timestamp=stamp(5)),
            dict(type="token_usage_record", payload=dict(usage=usage)),
            dict(type="event_msg", timestamp=stamp(10), payload=dict(
                type="token_count", info=dict(total_token_usage=usage)))], [dict(usage, charged_tokens=38)]


def test_meter_links_broker_events_by_call_identity_and_reports_failed_child(tmp_path):
    command = "qr-python run.py"
    rows, snapshots = rollout(command)
    rows.append(completion(item(command, exit_code=124, timed_out=True, truncated=True)))
    path = tmp_path / "rollout.jsonl"
    write(path, rows)
    with path.open() as stream:
        requests, missed = ab.parse(stream, "t", snapshots, [(25, "evaluate", "evaluate")], {})
    assert not any(missed.values())
    req, = requests
    assert req.tokens["charged_tokens"] == 38
    assert req.actions["commands"] == req.actions["failed_commands"] == req.actions["evaluate"] == 1
    assert req.actions["foreground_timeout"] == req.actions["foreground_truncated"] == 1
    assert not req.actions["background_evals"]
    (_, _, tools), = fb.tool_windows(path)
    assert tools == [(fg.NAME, command)]
    assert fb.operation(tools, {"activity": ab.classify(req, set())[0]}) == "evaluate"
    rows[-1]["payload"]["item"]["id"] = "other"
    with pytest.raises(ValueError, match="Unmatched foreground"):
        ab.parse(map(json.dumps, rows), "t", snapshots, [], {})


def test_meter_reports_unfinished_without_guessing_a_successful_job():
    rows, snapshots = rollout("qr-wait job-1")
    requests, missed = ab.parse(map(json.dumps, rows), "t", snapshots, [], {})
    assert missed["CommandExecution"] == 1
    _, tags = ab.classify(requests[0], set())
    assert fb.operation([(fg.NAME, "qr-wait job-1")], dict(activity="no_action", tags=tags)) == "foreground_unfinished"


def test_normal_foreground_meter_arrives_after_completion_only_once():
    rows, snapshots = rollout("qr-quick f.py --wait-for 120")
    rows[-1]["timestamp"] = stamp(90)
    rows.insert(-1, completion(item("qr-quick f.py --wait-for 120")))
    requests, missed = ab.parse(map(json.dumps, rows), "t", snapshots, [(25, "quick", "quick")], {})
    req, = requests
    assert not any(missed.values())
    assert req.actions["commands"] == req.actions["quick"] == 1 and not req.actions["failed_commands"]
    assert req.tokens["charged_tokens"] == 38


@pytest.mark.parametrize("command,expected", [
    ("qr-wait job-1 job-2", "job_wait"), ("qr-submit x.py --wait-for 60", "scoring_command"),
    ("sleep 2", "wait"), ("sleep 2 && qr-direct update.json", "coordinate"),
    ("cat > note.json <<'EOF'\n{}\nEOF", "coordination_file"),
    ("echo 'tools.write_stdin({})'", "inspect"),
])
def test_foreground_shell_commands_are_not_javascript(command, expected):
    assert fb.operation([(fg.NAME, command)], {"activity": "other_command"}) == expected
