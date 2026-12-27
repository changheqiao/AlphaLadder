"""Rolling Functional seats can resume without redoing work or overrunning later stages."""
from contextlib import contextmanager

import pytest

from orchestrator.adapter import SessionResult
from orchestrator.events import read_events
from orchestrator.org import broker as org, template
from orchestrator.org.rules import Rules
from orchestrator.org.scripted import noise


@contextmanager
def team(tmp_path, engine, *, broker_type=org.OrgBroker, **options):
    rules = Rules(template.load("functional"))
    broker = broker_type(tmp_path / "team", engine, structure="token_team", researchers=rules.workers,
                           visibility="shared_ledger", rules=rules, binding=options.pop("binding", "hard"), **options)
    try:
        broker.open_round(1)
        broker.open_step("idea", 1)
        yield broker
    finally:
        broker.close()


@contextmanager
def session(broker, agent, **budgets):
    token = broker.open_session(agent, "research", None, **budgets)
    try:
        yield token
    finally:
        broker.close_session(token, SessionResult(broker.directory / "transcript"))


def idea(index):
    return {"title": f"idea {index}", "hypothesis": f"hypothesis {index}", "family": "other"}


def mock_scores(broker, monkeypatch):
    """Use the actual broker, job queue and handoffs with cheap scores."""
    monkeypatch.setattr(broker, "_gate", lambda *args: None)
    monkeypatch.setattr(broker, "_similar", lambda *args: {})
    monkeypatch.setattr(broker.compute, "evaluate", lambda sources: {"pnl_bps": 1, "se_bps": 1})


def test_fixed_keeps_round_limit_duplicates_and_budget_message(tmp_path, engine):
    with team(tmp_path, engine) as broker, session(broker, "r01", token_budget=300, agent_budget=600) as token:
        assert "budget_policy" not in broker.seat_brief("r01")
        assert "NOTES.md" in broker.call(token, "budget", {})["note"]
        receipt = broker.call(token, "handover", {"ideas": [idea(0)] * org.IDEAS_PER_ROUND})
        assert set(receipt) == {"accepted", "items"}
        assert not broker.step_work_left("r01")
        with pytest.raises(ValueError, match="ideas a round"):
            broker.call(token, "handover", {"ideas": [idea(1)]})


def test_rolling_resumes_from_own_distinct_ideas_across_sessions_and_rounds(tmp_path, engine):
    with team(tmp_path, engine, budget_policy="rolling") as broker:
        with session(broker, "r01", token_budget=300, agent_budget=900, agent_used_before=200) as token:
            broker.update_tokens(token, {"total_tokens": 500, "charged_tokens": 100})
            budget = broker.call(token, "budget", {})
            assert budget["remaining_tokens"] == 200 and budget["agent_remaining_tokens"] == 600
            assert "across sessions" in budget["note"] and "excludes future rounds" in budget["note"]
            assert broker.step_progress("r01") == 0
            with pytest.raises(ValueError, match="Duplicate idea"):
                broker.call(token, "handover", {"ideas": [idea(1), dict(idea(1), title=" idea 1 ")]})
            assert broker.step_progress("r01") == 0
            broker.call(token, "handover", {"ideas": [idea(1)]})
        with session(broker, "r02") as token:
            assert broker.seat_brief("r02")["ideas_this_round"] == []
            broker.call(token, "handover", {"ideas": [idea(1)]})
        with session(broker, "r01") as token:
            brief = broker.seat_brief("r01")
            assert brief["ideas_this_round"] == [{"id": "i1-r01-1", "title": "idea 1"}]
            with pytest.raises(ValueError, match="Duplicate idea"):
                broker.call(token, "handover", {"ideas": [idea(2), idea(1)]})
            assert broker.step_progress("r01") == 1
            broker.call(token, "handover", {"ideas": [dict(idea(1), note="different implementation")]})
        for stage in broker.rules.stages:
            if stage != "idea":
                broker.open_step(stage, 1)
            broker.close_step(stage, 1)
        broker.finish_round()
        broker.close_gate(1)
        broker.open_round(2)
        broker.open_step("idea", 2)
        with session(broker, "r01") as token:
            assert broker.step_progress("r01") == 0 and broker.seat_brief("r01")["ideas_this_round"] == []
            with pytest.raises(ValueError, match="Duplicate idea"):
                broker.call(token, "handover", {"ideas": [idea(1)]})


def test_rolling_ideas_fill_the_downstream_inboxes_without_overflow(tmp_path, engine):
    with team(tmp_path, engine, budget_policy="rolling") as broker:
        for agent in ("r02", "r01"):
            with session(broker, agent) as token:
                brief = broker.seat_brief(agent)
                batch, limit = brief["ideas_per_handover"], brief["idea_slots_remaining"]
                assert brief["budget_policy"] == "rolling" and limit == org.INBOX_CAP > batch
                with pytest.raises(ValueError, match="per handover"):
                    broker.call(token, "handover", {"ideas": [idea(i) for i in range(batch + 1)]})
                for start in range(0, limit, batch):
                    assert broker.step_work_left(agent)
                    end = min(start + batch, limit)
                    receipt = broker.call(token, "handover", {"ideas": [idea(i) for i in range(start, end)]})
                    assert receipt["idea_slots_remaining"] == limit - end
                assert broker.step_progress(agent) == limit and broker.step_at_capacity(agent)
                assert not broker.step_work_left(agent)
                with pytest.raises(ValueError, match="0 idea slots"):
                    broker.call(token, "handover", {"ideas": [idea(limit)]})
        broker.close_step("idea", 1)
        broker.open_step("code", 1)
        assert [len(broker.seat_brief(seat)["inbox"]) for seat in ("r03", "r04")] == [limit, limit]


@pytest.mark.parametrize("binding", ["hard", "soft"])
def test_factor_slots_include_variants_but_progress_counts_distinct_items(tmp_path, engine, monkeypatch, binding):
    # Make the gate the bottleneck.
    monkeypatch.setattr(org, "GATE_QUEUE_CAP", 2)
    with team(tmp_path, engine, binding=binding, budget_policy="rolling") as broker:
        mock_scores(broker, monkeypatch)
        for agent in ("r01", "r02"):
            with session(broker, agent) as token:
                assert broker.seat_brief(agent)["idea_slots_remaining"] == 2
                broker.call(token, "handover", {"ideas": [idea(1), idea(2)]})
        broker.close_step("idea", 1)
        for agent in broker.open_step("code", 1):
            with session(broker, agent) as token:
                item = broker.seat_brief(agent)["inbox"][0]["item"]
                with pytest.raises(ValueError, match="rationale"):
                    broker.call(token, "submit", {"item": item})
                assert broker.seat_brief(agent)["factor_slots_remaining"] == 2
                for i in range(2):
                    assert broker.step_work_left(agent)
                    payload = {"source": noise(10 * int(agent[1:]) + i), "item": item, "name": "f", "why": "test"}
                    assert broker.call(token, "submit", payload)["factor_slots_remaining"] == 1 - i
                    assert broker.step_progress(agent) == 1
                assert broker.step_at_capacity(agent) and not broker.step_work_left(agent)
                assert broker.seat_brief(agent)["items_taken_this_round"] == [item]
                with pytest.raises(ValueError, match="no factor slots"):
                    broker.call(token, "submit", payload)
        assert broker.submits == 4
        broker.close_step("code", 1)
        for stage in ("test", "validation"):
            for agent in broker.open_step(stage, 1):
                with session(broker, agent) as token:
                    keys = [row["id"] for row in broker.seat_brief(agent)["inbox"]]
                    assert len(keys) == 2 and broker.step_progress(agent) == 0 and not broker.step_at_capacity(agent)
                    for n, key in enumerate(keys, 1):
                        for _ in range(2):
                            if stage == "test":
                                broker.call(token, "handover", {"results": {key: {"result": "pass", "note": "ok"}}})
                            else:
                                broker.call(token, "vote", {"votes": {key: {"vote": "approve", "reason": "ok"}}})
                            assert broker.step_progress(agent) == n
                            assert broker.step_work_left(agent) == (n < len(keys))
            broker.close_step(stage, 1)
        assert not broker.gate.overflow[1]
        assert not any(e["beyond_cap"] for e in read_events(broker.directory / "events.jsonl") if e["type"] == "org_step")


@pytest.mark.parametrize("binding", ["hard", "soft"])
def test_outside_submission_still_follows_binding_and_reserves_queue_space(tmp_path, engine, monkeypatch, binding):
    monkeypatch.setattr(org, "INBOX_CAP", 1)
    with team(tmp_path, engine, binding=binding, budget_policy="rolling") as broker:
        mock_scores(broker, monkeypatch)
        for agent in ("r01", "r02"):
            with session(broker, agent) as token:
                payload = dict(idea(1), source=noise(int(agent[1:])), name="outside", why="test")
                if binding == "hard":
                    with pytest.raises(org.OrgRefusal, match="direct.assignment"):
                        broker.call(token, "submit", payload)
                else:
                    broker.call(token, "submit", payload)
                assert broker.step_progress(agent) == 0
                broker.call(token, "handover", {"ideas": [idea(1)]})
        broker.close_step("idea", 1)
        # Soft submissions occupy the test seats. Neither code seat should start with zero capacity.
        assert broker.open_step("code", 1) == (("r03", "r04") if binding == "hard" else ())
        broker.close_step("code", 1)
        assert broker.open_step("test", 1) == (("r05", "r06") if binding == "soft" else ())
