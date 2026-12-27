import csv
import hashlib
import json

import pytest

from analysis.tool_adoption import report


SOURCE = "def combine(x):\n    return x\n"
DIGEST = hashlib.sha256(SOURCE.encode()).hexdigest()
START = dict(type="trial_started", adapter="OfflineCodex", seed=17)
END = dict(type="trial_finished")
SCORE = dict(type="submission_scored", agent="r01", status="scored")
WORKER = dict(agent="r01", session="01-r01-research-1", phase="research", round=1)
DEV = dict(agent="r03", session="01-r03-support-1", phase="support", round=1)
GET = dict(type="toolbox", op="get", name="shared", sha256=DIGEST, time="2026-02-01T00:00:04+00:00", **WORKER)
SKIP = dict(type="tool_skipped", name="shared", reason="already_local", sha256=DIGEST, **WORKER)


def begin(**seat):
    return dict(type="session_started", **seat)


def finish(cost, **seat):
    return dict(type="session_ended", tokens={"charged_tokens": cost}, **seat)


def write_events(root, events):
    (root / "events.jsonl").write_text("".join(json.dumps(dict(seq=i, **e)) + "\n"
                                              for i, e in enumerate(events, 1)))


def publish(root, fetched=False, feedback=None):
    entry = dict(source=SOURCE, author="r03", sha256=DIGEST, fetches={"r01": 1} if fetched else {},
                 feedback={"r01": feedback} if feedback else {})
    catalog = dict(tickets=dict(shared=dict(status="published", requesters=["lead1"])), tools=dict(shared=entry))
    (root / "tool_library.json").write_text(json.dumps(catalog))
    return [START, dict(type="toolbox", op="request", agent="lead1", name="shared", round=1),
            begin(**DEV), dict(type="toolbox", op="claim", name="shared", **DEV),
            dict(type="toolbox", op="publish", name="shared", sha256=DIGEST, role="code", **DEV),
            finish(30, **DEV), begin(**WORKER)]


def session(root, seat=WORKER, text="Use shared after review", code="import local as m\nx = m.combine(2)",
            exit_code=0, body=SOURCE, command="python worker.py"):
    directory = root / "sessions" / seat["session"]
    work = directory / "work"
    work.mkdir(parents=True)
    brief = json.dumps(dict(org=dict(directive=dict(text=text), toolbox=dict(
        tools=[dict(name="shared", sha256=DIGEST)], can_pause=True))))
    (directory / "brief.json").write_text(brief)
    (directory / "prompt.txt").write_text("prompt\n\n" + brief)
    (work / "local.py").write_text(body)
    (work / "worker.py").write_text(code)
    item = dict(type="mcp_tool_call", id="cmd1", server="qr_foreground", tool="run",
                arguments={"command": command})
    result = dict(content=[dict(text=json.dumps(dict(exit_code=exit_code, output="private results")))])
    lines = [dict(type="item.started", item=item),
             dict(type="item.completed", item=dict(item, status="completed", result=result))]
    (directory / "transcript.jsonl").write_text("".join(json.dumps(e) + "\n" for e in lines))
    (directory / "line-times.jsonl").write_text("".join(
        json.dumps(dict(line=i, time=f"2026-02-01T00:00:0{i+4}+00:00")) + "\n" for i in (1, 2)))
    return directory


def test_delivery_list_skip_and_cost_are_independent(tmp_path):
    session(tmp_path)
    write_events(tmp_path, [*publish(tmp_path), dict(type="toolbox", op="list", **WORKER), SKIP,
                            SCORE, dict(SCORE, status="invalid"), finish(90, **WORKER), END])
    out = tmp_path / "out"
    result = report(tmp_path, out)
    assert json.loads((out / "summary.json").read_text()) == result
    assert result["status"] == "verified"
    assert result["research_sessions"] == result["delivered_sessions"] == result["recommended_sessions"] == 1
    assert result["pause_enabled_sessions"] == result["list_calls"] == 1
    assert result["skipped"] == 1 and result["skip_reasons"] == {"already_local": 1}
    assert result["fetches"] == result["inferred_use_pairs"] == result["reported_use_pairs"] == 0
    assert result["verified_use_pairs"] is None
    assert result["scored"] == 1 and result["charged_per_scored"] == result["team_charged_tokens"] == 120
    assert result["support_charged_tokens"] == 30
    with (out / "by_seat.csv").open() as stream:
        seats = {r["agent"]: r for r in csv.DictReader(stream)}
    assert seats["lead1"]["requests"] == seats["r01"]["list_calls"] == seats["r01"]["skipped"] == "1"
    assert seats["r03"]["charged_tokens"] == seats["r03"]["support_charged_tokens"] == "30"
    with (out / "by_session_tool.csv").open() as stream:
        row, = csv.DictReader(stream)
    assert row["skip_reason"] == "already_local" and row["delivered"] == "True"
    assert row["fetched_by_end"] == row["inferred_use"] == "False"
    for path in out.rglob("*"):
        if path.is_file():
            assert all(secret not in path.read_text()
                       for secret in ("private results", "Use shared", "def combine", "local.py"))


def test_reuse_after_fetch_deduplicates_sessions_and_keeps_self_report_separate(tmp_path):
    other = dict(WORKER, session="02-r01-research-1", round=2)
    session(tmp_path, text="shared_large", code="import json\njson.dumps(2)\nfrom local import combine as run\nrun(3)")
    session(tmp_path, other, command="qr-python worker.py")
    write_events(tmp_path, [*publish(tmp_path, True, "failed"), GET,
                            dict(GET, op="feedback", feedback="failed"), finish(90, **WORKER),
                            begin(**other), finish(80, **other), END])
    out = tmp_path / "out"
    s = report(tmp_path, out)
    assert s["status"] == "verified" and s["charged_per_scored"] is None
    assert s["delivered_sessions"] == 2 and s["recommended_sessions"] == 1
    assert s["reported_use_pairs"] == 0 and s["failed_feedback"] == s["inferred_use_pairs"] == 1
    assert s["verified_use_pairs"] is None
    with (out / "by_session_tool.csv").open() as stream:
        first, second = csv.DictReader(stream)
    assert first["inferred_use"] == second["inferred_use"] == "True"
    assert first["fetched_by_start"] == "False" and second["fetched_by_start"] == "True"
    assert first["feedback"] == "failed" and second["feedback"] == ""


@pytest.mark.parametrize("kwargs,get,link", [
    (dict(exit_code=1), GET, False),
    (dict(body=SOURCE + "# altered"), GET, False),
    (dict(code="import local\nif False: local.combine(1)"), GET, False),
    (dict(code="import local\nlocal.wrong(1)"), GET, False),
    ({}, dict(GET, time="2026-02-01T00:00:06+00:00"), False),
    ({}, GET, True),
])
def test_no_inference_when_evidence_is_weak(tmp_path, kwargs, get, link):
    path = session(tmp_path, **kwargs)
    if link:
        script = path / "work" / "local.py"
        script.rename(tmp_path / "private.py")
        script.symlink_to(tmp_path / "private.py")
    write_events(tmp_path, [*publish(tmp_path, True, "used"), get,
                            dict(GET, op="feedback", feedback="used"), finish(90, **WORKER), END])
    s = report(tmp_path, tmp_path / "out")
    assert s["status"] == "verified" and s["reported_use_pairs"] == 1 and s["inferred_use_pairs"] == 0


def test_bad_prompt_skip_and_ledger_fail_closed(tmp_path):
    directory = session(tmp_path)
    (directory / "prompt.txt").write_text("shared " + DIGEST + "\n{}")
    (tmp_path / "summary.json").write_text('{"charged_tokens": 1}')
    write_events(tmp_path, [*publish(tmp_path), dict(SKIP, sha256="wrong"), dict(SKIP, reason="private"),
                            dict(SKIP, round=2), SCORE, finish(90, **WORKER), END])
    s = report(tmp_path, tmp_path / "out")
    assert s["status"] == "incomplete" and s["charged_per_scored"] is None
    assert s["skipped"] == s["delivered_sessions"] == s["recommended_sessions"] == 0
    assert s["issues"] == {"invalid_skip": 3, "charge_mismatch": 1, "unverified_briefs": 1}


def test_cost_comparison_in_trial_without_toolbox(tmp_path):
    events = [START, begin(**WORKER), SCORE, SCORE, finish(100, **WORKER)]
    write_events(tmp_path, [*events, END])
    out = tmp_path / "out"
    s = report(tmp_path, out)
    assert s["status"] == "no_library" and s["charged_per_scored"] == 50
    assert s["research_sessions"] == 1 and not s["library_enabled"]
    assert not (out / "by_session_tool.csv").read_text()
    write_events(tmp_path, events)
    s = report(tmp_path, out)
    assert s["status"] == "incomplete" and s["charged_per_scored"] is None
