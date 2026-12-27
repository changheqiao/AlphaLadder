import csv
import hashlib
import json

from analysis.org_tool_behavior import report


SOURCE = "def helper(x):\n    return x\n"
DIGEST = hashlib.sha256(SOURCE.encode()).hexdigest()


def save(trial, events):
    (trial / "events.jsonl").write_text("".join(json.dumps(dict(seq=i, **e)) + "\n"
                                                for i, e in enumerate(events, 1)))


def op(action, agent, name="batch", **extra):
    return dict(type="toolbox", op=action, agent=agent, name=name, round=1, **extra)


def published():
    return [
        dict(type="trial_started", adapter="OfflineCodex"),
        op("request", "r01"), op("request", "r02"), op("claim", "r03"),
        op("publish", "r03", phase="support", role="code", sha256=DIGEST),
    ]


def test_reuse_is_reported_by_a_different_seat_and_only_when_fetched(tmp_path):
    out = tmp_path / "report"
    save(tmp_path, [
        *published(),
        dict(type="toolbox", op="list", agent="r04", round=1),
        op("get", "r03", sha256=DIGEST), op("feedback", "r03", feedback="used"),
        op("get", "r01", sha256=DIGEST), op("get", "r01", sha256=DIGEST),
        op("feedback", "r01", feedback="used"), op("feedback", "r01", feedback="used"),
        op("get", "r05", sha256=DIGEST), op("get", "r06", sha256=DIGEST),
        op("feedback", "r06", feedback="used"), op("feedback", "r06", feedback="failed"),
        op("request", "r01", "panel"), op("claim", "r04", "panel"), op("decline", "r04", "panel"),
        op("request", "r02", "retry"), op("claim", "r04", "retry"),
        dict(type="tool_budget", round=1, target=40, maximum=80),
        dict(type="rolling_grant", round=1, stage="support", grants={"r03": 50, "r04": 30}),
        dict(type="session_ended", phase="support", round=1, tokens={"charged_tokens": 15}),
        dict(type="session_ended", phase="support", round=1, tokens={"charged_tokens": 20}),
        dict(type="session_ended", phase="research", round=1, tokens={"charged_tokens": 100}),
        dict(type="tool_budget", round=2, target=0, maximum=80),
        dict(type="trial_finished"),
    ])
    catalog = dict(
        tickets={
            "batch": dict(status="published", requesters=["r02", "r01"], text="secret request"),
            "panel": dict(status="declined", requesters=["r01"], decision="private deliberation"),
            "retry": dict(status="pending", requesters=["r02"]),
        },
        tools={"batch": dict(source=SOURCE, author="r03", sha256=DIGEST,
                             fetches={"r03": 1, "r01": 2, "r05": 1, "r06": 1},
                             feedback={"r03": "used", "r01": "used", "r06": "failed"})},
    )
    path = tmp_path / "tool_library.json"
    path.write_text(json.dumps(catalog))
    result = report(tmp_path, out)
    assert result == json.loads((out / "summary.json").read_text())
    assert result["status"] == "verified" and not result["simulated"]
    assert result["requests"] == 4 and result["requested_tools"] == result["claims"] == 3
    assert result["requesters"] == 2 and result["list_calls"] == 1
    assert result["published_tools"] == result["declined_tools"] == result["open_requests"] == 1
    assert result["fetches"] == 5 and result["fetched_tools"] == 1
    assert result["used_feedback"] == 4 and result["failed_feedback"] == 1
    assert result["used_tools"] == result["cross_seat_tools"] == result["cross_seat_pairs"] == 1
    assert result["support_sessions"] == 2 and result["support_charged_tokens"] == 35
    with (out / "by_round.csv").open() as f:
        first, second = csv.DictReader(f)
    assert (first["target"], first["maximum"], first["granted"]) == ("40", "80", "80")
    assert second["target"] == second["support_charged_tokens"] == "0"
    with (out / "by_tool.csv").open() as f:
        tool = next(csv.DictReader(f))
    assert tool["users"] == "r01|r03" and tool["cross_seat_users"] == "r01"
    assert tool["requesters"] == "r01|r02"
    for file in out.iterdir():
        assert all(needle not in file.read_text() for needle in ("secret request", "private deliberation", "def helper"))
    catalog["tools"]["batch"]["source"] += "# changed"
    path.write_text(json.dumps(catalog))
    changed = report(tmp_path, out)
    assert changed["catalog_status"] == "mismatch" and changed["status"] == "incomplete"


def test_partial_run_no_catalog_or_feedback_does_not_claim_reuse(tmp_path):
    save(tmp_path, [*published(), op("get", "r01", sha256=DIGEST)])
    out = tmp_path / "report"
    with (tmp_path / "events.jsonl").open("a") as f:
        f.write('{"seq":')
    result = report(tmp_path, out)
    assert not result["finished"] and result["catalog_status"] == "missing"
    assert result["status"] == "incomplete" and result["event_error"] == "JSONDecodeError"
    assert result["published_tools"] == result["fetches"] == 1
    assert result["cross_seat_pairs"] == result["used_tools"] == 0
    save(tmp_path, [dict(type="trial_started", adapter="PipedScriptedOrg"), dict(type="trial_finished")])
    rerun = report(tmp_path, out)
    assert rerun["status"] == "event_only" and rerun["simulated"]
    assert (out / "by_round.csv").read_text() == (out / "by_tool.csv").read_text() == ""


def test_wrong_digest_and_feedback_with_no_valid_get_are_not_reuse(tmp_path):
    save(tmp_path, [*published(), op("get", "r01", sha256="wrong"), op("feedback", "r01", feedback="used"),
                    dict(type="trial_finished")])
    result = report(tmp_path, tmp_path / "report")
    assert result["status"] == "incomplete" and result["cross_seat_pairs"] == 0
    assert result["fetches"] == result["used_feedback"] == 0


def test_real_catalog_round_trip_with_shared_request_and_owner_change(tmp_path):
    from orchestrator.org.tool_library import ToolLibrary

    book = ToolLibrary()
    events = [dict(type="trial_started", adapter="PipedScriptedOrg")]

    def invoke(agent, role, action, **data):
        result = book.call(agent, role, 1, dict(op=action, name="batch", **data))
        events.append(op(action, agent, role=role, phase="support" if role == "code" else "research",
                         sha256=result.get("sha256"), feedback=result.get("feedback")))

    invoke("r01", "idea", "request", text="Group similar items")
    invoke("r03", "code", "claim")
    book.release("r03")
    invoke("r04", "code", "claim")
    invoke("r04", "code", "publish", text="Call helper with values", source=SOURCE)
    invoke("r02", "idea", "request", text="Group similar items")
    invoke("r02", "idea", "get")
    invoke("r02", "idea", "feedback", text="used")
    save(tmp_path, [*events, dict(type="trial_finished")])
    (tmp_path / "tool_library.json").write_text(json.dumps(book.export()))
    summary = report(tmp_path, tmp_path / "report")
    assert summary["status"] == "verified" and summary["simulated"]
    assert summary["claims"] == 2 and summary["requests"] == 2 and summary["open_requests"] == 0
    assert summary["cross_seat_pairs"] == summary["requested_tools"] == 1
