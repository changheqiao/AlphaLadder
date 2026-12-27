"""Synthetic role handoffs through the V3 broker and local qr-context client."""
from contextlib import contextmanager
from dataclasses import replace
import json

import pytest

from functional_v3 import client
from functional_v3.host.broker import FocusBroker
from orchestrator import local_broker
from orchestrator.adapter import SessionResult
from orchestrator.events import read_events
from orchestrator.org import template
from orchestrator.org.rules import Rules
from orchestrator.org.scripted import noise
from qrbase.runner import factor_id
from tests.test_rolling_broker import idea, session
from tests.test_rolling_disposition import quick, stop


@pytest.fixture
def broker(tmp_path, engine, monkeypatch):
    t = template.load("functional")
    rules = Rules(replace(t, knob={**t.knob, "developer_tools": True}))
    b = FocusBroker(tmp_path / "trial", engine, structure="token_team", researchers=rules.workers,
                    visibility="shared_ledger", rules=rules, binding="hard",
                    budget_policy="rolling", shared_runtime=True)
    try:
        monkeypatch.setattr(b, "_gate", lambda *args: None)
        monkeypatch.setattr(b, "_similar", lambda *args: {})
        monkeypatch.setattr(b.compute, "evaluate", lambda sources: dict(pnl_bps=1.25, se_bps=.5, ic=.02))
        yield b
    finally:
        b.close()


@contextmanager
def management(b, agent, phase):
    token = b.open_session(agent, phase, None, token_budget=100_000)
    try:
        yield token
    finally:
        b.close_session(token, SessionResult(b.directory / "transcript"))


def test_weights_and_tool_grant_validate_before_issuing_directions(broker):
    b = broker
    weights = dict(idea=1, code=4, test=3, validation=2)
    b.tool_maximum = 100_000
    with management(b, "lead1", "direct") as token:
        for bad in [None, [], {}, {"idea": 2}, dict(weights, extra=2),
                    *(dict(weights, code=w) for w in (False, True, "3", 2.5, 0, -1, 5))]:
            with pytest.raises(ValueError, match="stage_weights"):
                b.call(token, "direct", dict(all="go", stage_weights=bad))
        for budget in [True, -1, 1, 49_999, 100_001]:
            with pytest.raises(ValueError):
                b.call(token, "direct", dict(all="go", stage_weights=weights, tool_budget=budget))
        with pytest.raises(ValueError):
            b.call(token, "direct", dict(seats={"r99": "unknown"}, stage_weights=weights))
        assert not b.weights and not b.directives.directions and b.tool_budget == 0
        payload = dict(all="go", stage_weights=weights, tool_budget=50_000)
        assert not b.call(token, "direct", payload)["pending_seats"]
        assert b.weights == {1: weights} and b.tool_budget == 50_000
        b.call(token, "direct", dict(seats={"r02": "update"}, tool_budget=0))
        assert b.weights == {1: weights} and b.tool_budget == 0
    event, = [e for e in read_events(b.directory / "events.jsonl") if e["type"] == "stage_weights"]
    assert event["weights"] == weights and event["round"] == 1


@pytest.mark.parametrize("agent,phase", [("lead1", "direct"), ("r03", "support")])
def test_management_has_no_research_channel(broker, agent, phase):
    b = broker
    if phase == "support":
        b.open_round(1)
        b.support_agent = agent
    with management(b, agent, phase) as token:
        assert b.call(token, "budget", {})["remaining_tokens"] == 100_000
        b.call(token, "toolbox", {"op": "list"})
        for action in ("context", "ledger", "library", "board", "submit", "evaluate", "research_check"):
            with pytest.raises(ValueError, match="Only budget"):
                b.call(token, action, {})
        if phase == "support":
            with pytest.raises(ValueError):
                b.call(token, "direct", {"all": "test"})


def start_code(b, *proposals):
    b.open_round(b.round + 1)
    b.open_step("idea", b.round)
    items = []
    for agent, proposal in zip(b.rules.stage_seats("idea"), proposals):
        with session(b, agent) as token:
            items.extend(b.call(token, "handover", {"ideas": [proposal]})["items"])
    b.close_step("idea", b.round)
    b.open_step("code", b.round)
    return items


def submit(b, agent, item, source):
    with session(b, agent) as token:
        b.call(token, "submit", dict(source=source, item=item, name="synthetic", why="fixture"))
    assert not b.seat_brief(agent)["inbox"]


def close_round(b):
    b.close_step("validation", b.round)
    b.finish_round()
    b.close_gate(b.round)


def test_context_is_stage_local_and_only_assigned_detail_is_expanded(broker):
    b = broker
    hyp = "market mechanism " * 19 + "end"
    left, right = start_code(b, dict(idea(1), hypothesis=hyp, note="specific construction"), idea(2))
    brief, = b.seat_brief("r03")["inbox"]
    assert brief["item"] == left and "note" not in brief and len(brief["hypothesis"]) < len(hyp)
    with session(b, "r03") as token:
        row = b.call(token, "context", {"key": left})
        assert row["hypothesis"] == hyp and row["note"] == "specific construction"
        for bad in [dict(key=right), {}, dict(key=left, source=True), dict(key=left, source=1),
                    dict(key=left, scope="team"), dict(key=[left])]:
            with pytest.raises(ValueError):
                b.call(token, "context", bad)
        with pytest.raises(ValueError, match="evaluate"):
            b.call(token, "evaluate", {"ids": [left]})
        for wrong in ({}, {"item": right}):
            with pytest.raises(ValueError):
                b.call(token, "quick", dict(source=noise(3), **wrong))
        assert not b.quick_checks
    with pytest.raises(PermissionError):
        b.call(token, "context", {"key": left})
    with session(b, "r01") as token:
        for action in ("context", "submit", "quick", "evaluate"):
            with pytest.raises(ValueError):
                b.call(token, action, {"key": left})

    submit(b, "r03", left, noise(1))
    submit(b, "r04", right, noise(2))
    b.close_step("code", 1)
    note = "measured test evidence " * 23 + "end"
    for stage in ("test", "validation"):
        seats = b.open_step(stage, 1)
        assert len(seats) == 2
        for seat, peer in (seats, seats[::-1]):
            row, = b.seat_brief(seat)["inbox"]
            key = row["id"]
            assert row["pnl_bps"] == 1.25 and "source" not in row and "idea" not in row
            with session(b, seat) as token:
                other, = b.pipeline.factors(peer)
                with pytest.raises(ValueError):
                    b.call(token, "context", dict(key=other, source=True))
                with pytest.raises(ValueError, match="unavailable"):
                    b.call(token, "evaluate", {"ids": [other]})
                detail = b.call(token, "context", {"key": key})
                assert "source" not in detail and detail["idea"]["title"] in {"idea 1", "idea 2"}
                library = b.call(token, "library", {})["factors"]
                assert library and all("source" not in entry for entry in library)
                assert b.call(token, "context", dict(key=key, source=True)) == dict(detail, source=b.sources[key])
                if stage == "test":
                    b.call(token, "handover", {"results": {key: dict(result="pass", note=note)}})
                else:
                    assert detail["stages"][0]["note"] == note and len(row["stages"][0]["note"]) < len(note)
                    b.call(token, "vote", {"votes": {key: dict(vote="approve", reason="consistent")}})
                    assert b.seat_brief(seat)["my_votes"] == [key]
                assert not b.seat_brief(seat)["inbox"]
        b.close_step(stage, 1)
    events = [e for e in read_events(b.directory / "events.jsonl") if e["type"] == "context_read"]
    assert len(events) == 9 and sum(e["source"] for e in events) == 4
    assert all(e["chars"] > 0 and "specific construction" not in str(e) for e in events)


def test_duplicate_is_not_given_another_proposers_feedback_and_history_is_frozen(broker):
    b = broker
    own, duplicate = start_code(b, idea(1), idea(2))
    source = noise(3)
    key = factor_id(source)
    submit(b, "r04", duplicate, source)
    submit(b, "r03", own, source)
    b.close_step("code", 1)
    tester, = b.open_step("test", 1)
    note = "evidence " * 42 + "end"
    with session(b, tester) as token:
        b.call(token, "handover", {"results": {key: dict(result="pass", note=note)}})
    b.close_step("test", 1)
    judge, = b.open_step("validation", 1)
    vote = dict(vote="reject", reason="Broke on the second fold. Recheck the timing.")
    with session(b, judge) as token:
        b.call(token, "vote", {"votes": {key: vote}})
    close_round(b)
    assert b.research_summary()["other"] == dict(proposed=2, implemented=2, scored=1, test_failed=0,
                                                  validated=1, joined=0, stopped=0, best_pnl_bps=1.25)
    path = b.directory / "feedback" / "round-01" / "r01.json"
    frozen = json.loads(path.read_text())[own]
    factor, = frozen["factors"]
    assert factor["validation"] == vote and factor["gate"] == "rejected" and factor["reviewed"]
    assert factor["stages"][0]["note"] == note
    assert b.feedback["r02", 1][duplicate]["factors"] == [
        dict(factor_id=key, duplicate=True, gate=None, stages=[])]
    for number in (2, 3):
        b.open_round(number)
        b.open_step("idea", number)
        assert b.team_view("r01") == {"factors": [], "digest_omitted": True}
        with session(b, "r01") as token:
            history = b.seat_brief("r01")["my_ideas"]
            if number == 2:
                result = history[0]["factors"][0]
                assert result["validation"] == vote and len(result["stages"][0]["note"]) < len(note)
            else:
                assert not history
            assert b.call(token, "context", {"key": own}) == frozen
            for bad in [dict(key=own, source=True), dict(key=duplicate), dict(key=key)]:
                with pytest.raises(ValueError):
                    b.call(token, "context", bad)
        with session(b, "r02") as token:
            with pytest.raises(ValueError):
                b.call(token, "context", {"key": own})
            assert vote["reason"] not in str(b.call(token, "context", {"key": duplicate}))
        b.close_step("idea", number)
        for stage in ("code", "test"):
            b.open_step(stage, number)
            b.close_step(stage, number)
        b.open_step("validation", number)
        close_round(b)
        assert not b.research_summary()
    assert json.loads(path.read_text())[own] == frozen


def test_reused_source_keeps_first_item_when_both_came_from_same_code_seat(broker):
    b = broker
    b.open_round(1)
    b.open_step("idea", 1)
    with session(b, "r01") as token:
        first, _, third = b.call(token, "handover", {"ideas": [idea(i) for i in range(3)]})["items"]
    b.close_step("idea", 1)
    b.open_step("code", 1)
    source = noise(42)
    key = factor_id(source)
    with session(b, "r03") as token:
        # First submission wins even when assignment order is different.
        for item in (third, first):
            receipt = b.call(token, "submit", dict(source=source, item=item, name="same", why="fixture"))
            b.jobs[receipt["job"]][1].result(timeout=5)
    b.close_step("code", 1)
    seat, = b.open_step("test", 1)
    with session(b, seat) as token:
        assert b.call(token, "context", {"key": key})["idea"]["title"] == "idea 2"
        b.call(token, "handover", {"results": {key: dict(result="fail", note="only for the first submission")}})
    b.close_step("test", 1)
    b.open_step("validation", 1)
    close_round(b)
    rows = b.feedback["r01", 1]
    assert rows[third]["factors"][0]["stages"][0]["result"] == "fail"
    assert rows[first]["factors"] == [dict(factor_id=key, duplicate=True, gate=None, stages=[])]
    assert b.research_summary()["other"]["scored"] == 1


def test_earlier_round_source_cannot_attach_old_evidence_to_a_new_item(broker):
    b = broker
    item, = start_code(b, idea(1))
    source = noise(11)
    submit(b, "r03", item, source)
    b.close_step("code", 1)
    tester, = b.open_step("test", 1)
    with session(b, tester) as token:
        result = dict(result="fail", note="private previous result")
        b.call(token, "handover", {"results": {factor_id(source): result}})
    b.close_step("test", 1)
    b.open_step("validation", 1)
    close_round(b)
    _, new = start_code(b, idea(2), idea(3))
    with session(b, "r04") as token:
        with pytest.raises(ValueError, match="earlier round"):
            b.call(token, "submit", dict(source=source, item=new, name="repeat", why="fixture"))
        assert not b.pending and b.step_progress("r04") == 0
        assert b.seat_brief("r04")["inbox"][0]["item"] == new
    submit(b, "r04", new, noise(12))
    b.close_step("code", 2)
    tester, = b.open_step("test", 2)
    with session(b, tester) as token:
        with pytest.raises(ValueError):
            b.call(token, "context", {"key": factor_id(source)})
        row = b.call(token, "context", {"key": factor_id(noise(12))})
        assert row["round"] == 2 and row["idea"]["title"] == "idea 3" and row["stages"] == []


def test_test_failure_and_missing_validation_vote_have_different_evidence(broker):
    b = broker
    items = start_code(b, idea(1), idea(2))
    for seat, item, salt in zip(("r03", "r04"), items, (31, 32), strict=True):
        submit(b, seat, item, noise(salt))
    b.close_step("code", 1)
    for agent, verdict in zip(b.open_step("test", 1), ("fail", "pass"), strict=True):
        with session(b, agent) as token:
            key, = b.pipeline.factors(agent)
            b.call(token, "handover", {"results": {key: dict(result=verdict, note="fold evidence")}})
    b.close_step("test", 1)
    assert len(b.open_step("validation", 1)) == 1
    close_round(b)
    summary = b.research_summary()["other"]
    assert summary["test_failed"] == 1 and summary["validated"] == summary["joined"] == 0
    b.open_round(2)
    b.open_step("idea", 2)
    for agent in ("r01", "r02"):
        row, = b.seat_brief(agent)["my_ideas"]
        f, = row["factors"]
        assert "validation" not in f
        if f["stages"][0]["result"] == "fail":
            assert f["gate"] is None and "reviewed" not in f
        else:
            assert f["gate"] == "rejected" and not f["reviewed"]
        with session(b, agent) as token:
            for refs in (items, [row["item"], row["item"]], ["unknown"]):
                with pytest.raises(ValueError, match="feedback_refs"):
                    b.call(token, "handover", {"ideas": [dict(idea(3), feedback_refs=refs)]})
            proposal = dict(idea(3), feedback_refs=[row["item"]])
            receipt = b.call(token, "handover", {"ideas": [proposal]})
            assert receipt["accepted"] and "feedback_refs" not in receipt
            assert "feedback_refs" not in b.pipeline.items[receipt["items"][0]]


def test_no_synthetic_vote_when_a_stage_was_skipped_or_a_screen_stopped(broker, monkeypatch):
    b = broker
    a, skipped = start_code(b, idea(1), idea(2))
    monkeypatch.setattr(b.compute, "quick", lambda *args: dict(summary={"days": 30}, values=None, positions=None))
    monkeypatch.setattr(b, "_similar", lambda *args: {"max_abs_corr_seen": .86})
    with session(b, "r03") as token:
        jobs = [quick(b, token, a, salt) for salt in (4, 5)]
        b.call(token, "handover", stop(a, *jobs, reason="Same signal twice"))
    assert b.seat_brief("r03")["stopped_this_round"] == [a] and not b.seat_brief("r03")["inbox"]
    b.close_step("code", 1)
    assert not b.open_step("test", 1)
    b.close_step("test", 1)
    assert not b.open_step("validation", 1)
    close_round(b)
    b.open_round(2)
    b.open_step("idea", 2)
    row, = b.seat_brief("r01")["my_ideas"]
    assert row["stopped"] == {"reason": "Same signal twice"} and not row["factors"]
    with session(b, "r01") as token:
        evidence = b.call(token, "context", {"key": a})["stopped"]["evidence"]
        assert [e["job"] for e in evidence] == jobs
    blank = b.feedback["r02", 1][skipped]
    assert not blank["taken_up"] and not blank["factors"] and "stopped" not in blank


def test_local_client_source_is_opt_in_verified_and_never_overwrites(broker, tmp_path, monkeypatch, capsys):
    b = broker
    item, = start_code(b, idea(1))
    source = "# 验证\n" + noise(8)
    key = factor_id(source)
    submit(b, "r03", item, source)
    b.close_step("code", 1)
    seat, = b.open_step("test", 1)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    with session(b, seat) as token:
        def request(action, data):
            return b.call(token, action, data)
        with local_broker.channel(work, request, token) as endpoint:
            monkeypatch.setenv("QR_BROKER_URL", endpoint)
            monkeypatch.setenv("QR_TOKEN", token)
            assert client.main([key]) == 0
            row = json.loads(capsys.readouterr().out)
            assert row["id"] == key and "source" not in row and "saved" not in row
            assert client.main([key, "--source", "review.py"]) == 0
            assert json.loads(capsys.readouterr().out) == dict(row, saved="review.py")
            assert (work / "review.py").read_bytes() == source.encode()
            (work / "review.py").write_text("keep")
            for name in ("review.py", "../outside.py", "wrong.txt"):
                assert client.main([key, "--source", name]) == 2
            assert (work / "review.py").read_text() == "keep"
            assert not (tmp_path / "outside.py").exists() and not (work / "wrong.txt").exists()
            assert client.main(["missing"]) == 2
            monkeypatch.setattr(client, "post", lambda *args: dict(source="changed"))
            assert client.main([key, "--source", "changed.py"]) == 2
            error = capsys.readouterr()
            assert not error.out and "digest" in error.err and not (work / "changed.py").exists()
