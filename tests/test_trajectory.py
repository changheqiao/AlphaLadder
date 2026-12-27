"""Trajectory logging: every run writes trajectory.jsonl with its header, sessions, agent steps,
control decisions, messages and per-submission outcomes; holdout scores join only afterwards."""
import json

import pytest

from orchestrator import trajectory
from tests.test_lead_team import run_team


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="module")
def team(engine, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("trajectory")
    reading = tmp / "reading"
    reading.mkdir()
    (reading / "paper.md").write_text("A paper on closing auctions.")
    scheduler, _ = run_team(engine, tmp, reading, n=3, rounds=2, name="lead-team")
    return scheduler.directory


def test_a_finished_run_writes_every_record_kind(team):
    rows = records(team / trajectory.FILE)
    kinds = {row["kind"] for row in rows}
    assert {"run", "session", "step", "decision", "message", "signal", "run_outcome"} <= kinds
    header = rows[0]
    assert header["kind"] == "run" and header["status"] == "finished"
    assert header["knobs"]["visibility"] == "lead_team" and header["structure"] == "token_team"
    assert header["code"]["source_sha256"] and header["data"]["data_id"] and header["seed"] is not None
    assert [row["seq_in_file"] for row in rows] == list(range(1, len(rows) + 1))


def test_sessions_keep_the_exact_input_and_steps_link_to_them(team):
    rows = records(team / trajectory.FILE)
    sessions = {row["session"]: row for row in rows if row["kind"] == "session"}
    assert {row["role"] for row in sessions.values()} == {"manager", "worker"}
    for label, session in sessions.items():
        prompt = (team / "sessions" / label / "prompt.txt").read_text()
        assert session["input"]["prompt"] == prompt and session["input"]["brief"] is not None
        steps = [row for row in rows if row["kind"] == "step" and row["session"] == label]
        assert len(steps) == session["steps"] and [s["step"] for s in steps] == list(range(len(steps)))
    calls = [call for row in rows if row["kind"] == "step" for call in row["tool_calls"]]
    assert calls and all(call["result"] is not None for call in calls)


def test_decisions_messages_and_outcomes_are_joined(team):
    rows = records(team / trajectory.FILE)
    decisions = [row for row in rows if row["kind"] == "decision"]
    assert {"assign", "accept_reject", "reallocate_pivot"} <= {row["decision"] for row in decisions}
    by_lead = [row for row in decisions if row["decider"] == "lead"]
    assert by_lead and all(row["inputs"]["session"] for row in by_lead)
    assert all(row["inputs"]["step"] is not None for row in by_lead)
    assert any(row["options"] for row in decisions)
    messages = [row for row in rows if row["kind"] == "message"]
    assert any(row["channel"] == "cards" and row["sender"] == "lead" for row in messages)
    signals = [row for row in rows if row["kind"] == "signal"]
    assert signals and all(row["session"] for row in signals)
    steps = {(row["session"], row["step"]): row for row in rows if row["kind"] == "step"}
    for signal in signals:     # the linked step is the accepted submit that returned this factor id
        call = steps[(signal["session"], signal["step"])]["tool_calls"][0]
        assert call["name"] == "qr-submit" and signal["factor_id"] in json.dumps(call["result"])
    assert any(row["validation"]["score"] for row in signals)
    final = next(row for row in rows if row["kind"] == "run_outcome")["final_set"]
    assert {row["factor_id"] for row in signals if row["in_final_set"]} == set(final)


def test_rebuilding_gives_the_same_records(team):
    first = records(team / trajectory.FILE)
    trajectory.build(team)
    second = records(team / trajectory.FILE)
    strip = lambda rows: [{k: v for k, v in row.items() if k != "built_at"} for row in rows]
    assert strip(first) == strip(second)


def test_holdout_joins_once_after_the_run_and_only_from_a_published_score(team, tmp_path):
    signals = [row for row in records(team / trajectory.FILE) if row["kind"] == "signal"]
    factor = signals[0]["factor_id"]
    published = {"manifest_sha256": "abc", "rehearsal": False,
                 "runs": {team.name: {"final_set": [], "score": {"pnl_bps": 1.0, "daily": [1, 2]}, "pool_score": None}},
                 "factors": {factor: {"pnl_bps": 2.0}}}
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps(published))
    assert not (team / trajectory.HOLDOUT_FILE).exists()
    target = trajectory.join(team, scores)
    joined = records(target)
    assert joined[0]["kind"] == "holdout_run" and "daily" not in joined[0]["score"]
    assert any(row["kind"] == "holdout_signal" and row["factor_id"] == factor for row in joined)
    with pytest.raises(ValueError, match="already joined"):
        trajectory.join(team, scores)
    scores.write_text(json.dumps({**published, "manifest_sha256": "def", "rehearsal": True}))
    with pytest.raises(ValueError, match="rehearsal"):
        trajectory.join(team, scores)
    # The build never contains holdout records.
    assert not any(row["kind"].startswith("holdout") for row in records(team / trajectory.FILE))


def test_an_aborted_run_still_builds(team, tmp_path):
    copy = tmp_path / "killed"
    copy.mkdir()
    lines = (team / "events.jsonl").read_text().splitlines()
    (copy / "events.jsonl").write_text("\n".join(lines[: len(lines) // 2]) + "\n")
    (copy / "trial.json").write_text((team / "trial.json").read_text())
    header = records(trajectory.build(copy))[0]
    assert header["status"] == "aborted"
    with pytest.raises(ValueError, match="did not finish"):
        trajectory.join(copy, tmp_path / "unused.json")


def test_claude_transcripts_become_model_steps_with_results_and_times(tmp_path):
    lines = [
        {"type": "system", "subtype": "init", "model": "m"},
        {"type": "stream_event", "event": {}},
        {"type": "assistant", "message": {"id": "a1", "content": [{"type": "text", "text": "plan"}]}},
        {"type": "assistant", "message": {"id": "a1", "content": [
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "qr-submit f.py"}}],
            "usage": {"output_tokens": 7}}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}},
        {"type": "result", "subtype": "success", "num_turns": 1},
    ]
    path = tmp_path / "transcript.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    steps = trajectory.parse_transcript(path, {3: "t3", 5: "t5"})
    model = [step for step in steps if step["type"] == "model"]
    assert len(model) == 1 and model[0]["time"] == "t3" and model[0]["tokens"] == {"output_tokens": 7}
    assert model[0]["output"] == [{"type": "text", "text": "plan"}]
    assert model[0]["tool_calls"][0]["result"]["content"] == "ok"
    assert [step for step, _ in trajectory.submit_steps(steps)] == [model[0]["step"]]
