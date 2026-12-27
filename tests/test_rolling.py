"""Cross-stage allocation and resumption, with no model calls."""
import json

import pytest

from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.events import read_events
from orchestrator.org import checker, prompts, sweep, template
from orchestrator.org.rolling import RollingPool, split
from orchestrator.org.rules import Rules
from orchestrator.org.scheduler import OrgScheduler
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.scheduler import MAX_TOKEN_SESSIONS, Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS, reserve


def test_reserved_slots_and_disjoint_workload_grants():
    rules = Rules(template.load("functional"))
    pool = RollingPool(rules, rules.budgets(12_000_000), 2, reserve(.1))
    assert pool.minimum_cycle == 3_504_000
    assert split(5, {"b": 1, "a": 1}) == {"b": 2, "a": 3}
    need = pool.minimum_cycle + 4 * pool.floor
    assert not pool.grants(need - 1, "test", {"r05": 4, "r06": 1}, 1)
    assert not pool.grants(12_000_000, "test", {}, 1)
    g = pool.grants(need + 100_000, "test", {"r05": 4, "r06": 1}, 1)
    assert g["r05"] > g["r06"] >= pool.floor and sum(g.values()) <= 2 * pool.floor + 100_000
    g = pool.grants(1_000_001, "validation", {"r07": 3}, 0)
    assert g == {"r07": 1_000_001}
    pool.observe("validation", g, {"r07": 30_000}, 0)
    assert pool.pressure["validation"] < 1000
    pool.observe("test", {"r05": 900_000}, {"r05": 780_000}, 1)
    assert pool.pressure["test"] > 1000
    assert pool.extension_stop(pool.minimum_cycle, {}, 0) == "no_new_scored_factor"
    assert pool.extension_stop(pool.minimum_cycle, {"r01": MAX_TOKEN_SESSIONS}, 1) == "session_limit"
    with pytest.raises(ValueError, match="full round"):
        RollingPool(rules, rules.budgets(6_000_000), 2, reserve(.1))


def test_rollout_identity_and_authority():
    team = template.load("functional")
    rules = Rules(team)
    assert sweep.prompt_sha256(rules, "rolling") != sweep.prompt_sha256(rules)
    plans = [sweep.design_constants(team, "hard", *options) for options in
             [(), ("rolling", False), ("rolling", True)]]
    assert len(set(plans)) == 3
    assert "ideas_per_round" not in json.loads(plans[1])["org"]
    lead = prompts.prompt(rules, rules.directors[0], "rolling")
    assert "Leave votes to validation" in lead and "Preserve the novelty check" in lead
    assert "qr-direct" in lead and "result note" in lead and "rolling.last_stage_costs" in lead
    idea = prompts.prompt(rules, "r01", "rolling")
    assert "12 ideas a round" not in idea and "every seat's budget is fixed" not in idea
    assert "qr-wait" in idea and "agent_remaining_tokens" in idea
    assert "12 ideas a round" in prompts.prompt(rules, "r01")
    with pytest.raises(ValueError, match="ordered worker stages"):
        other = Rules(template.load("pods"))
        RollingPool(other, other.budgets(12_000_000), 2, reserve(.1))
    with pytest.raises(ValueError, match="budget-policy"):
        OrgScheduler(Trial(structure="token_team", n=8), None, FakeAdapter(), "unused",
                     template=team, binding="hard", token_budget=1_500_000, roll_until_spent=True)


def run_team(engine, path, adapter, extend):
    config = Trial(structure="token_team", n=8, rounds=2, seed=PROTOCOL_SEEDS[0])
    scheduler = OrgScheduler(config, engine, FakeAdapter(), path, jobs=2, token_budget=1_500_000, cached_weight=.1,
                             template=template.load("functional"), binding="hard", budget_policy="rolling",
                             roll_until_spent=extend)
    scheduler.adapter = adapter
    result = scheduler.run()
    assert not checker.check(path)["problems"]
    return result, list(read_events(path / "events.jsonl"))


def test_resumes_early_returns_then_lends_and_extends(engine, tmp_path):
    path = tmp_path / "rolling"
    seats = ScriptedOrg(early=True, ideas=1)
    result, events = run_team(engine, path, seats, True)
    first = seats.records["r01", "research", 1, 1]
    second = seats.records["r01", "research", 1, 2]
    assert second["org"]["ideas_this_round"][0]["title"] and second["org"]["idea_slots_remaining"] == 39
    assert first["meter"]["agent_remaining_tokens"] - second["meter"]["agent_remaining_tokens"] == 300_000
    assert seats.records["r05", "research", 1, 1]["evaluate"]["status"] == "done"
    assert ("r05", "research", 1, 2) not in seats.records
    lead = seats.records["lead1", "direct", 2, 1]["brief"]
    assert lead["rolling"]["last_stage_costs"]["code"]["charged"] == 440_000
    assert lead["rolling"]["remaining_before_phase"] < 12_000_000
    assert any(e["type"] == "rolling_extend" and e["round"] == 3 for e in events)
    balance = 12_000_000
    outstanding = None
    for e in events:
        if e["type"] == "rolling_grant":
            assert outstanding is None and e["remaining"] == balance
            outstanding = e["grants"]
            assert sum(outstanding.values()) <= balance
        elif e["type"] == "rolling_settle":
            assert outstanding == {a: e["returned"][a] + c for a, c in e["charged"].items()}
            balance -= sum(e["charged"].values())
            assert e["remaining"] == balance
            outstanding = None
    close = next(e for e in events if e["type"] == "rolling_close")
    assert close["reason"] == "insufficient_for_full_round" and close["rounds"] == 3
    assert close["remaining"] == balance == 12_000_000 - result["charged_tokens"] and outstanding is None
    assert sum(result["agents"]["r01"]["round_charged_tokens"]) > 1_440_000
    assert all(a["unspent_charged_tokens"] == 0 for a in result["agents"].values())
    notes = {}
    report = sweep.behavior_result(path, notes)
    assert report["behavior_status"] == "event_only" and not notes
    assert report["behavior_poll_requests"] is None
    assert json.loads((path / "behavior/summary.json").read_text())["team_pool_remaining"] == balance


class EmptyScripted(ScriptedOrg):
    def run(self, session, request):
        if session.phase == "research":
            session.report_tokens({"total_tokens": 1})
            request("budget", {})
            return SessionResult(session.transcript, 0, {"total_tokens": 5000, "charged_tokens": 5000}, "ok", True)
        return super().run(session, request)


def test_counting_queries_cannot_keep_a_seat_alive(engine, tmp_path):
    path = tmp_path / "stall"
    with pytest.raises(ValueError, match="did not contribute a valid factor"):
        run_team(engine, path, EmptyScripted(early=True), True)
    events = list(read_events(path / "events.jsonl"))
    agents = json.loads((path / "agent_ledger.json").read_text())
    stops = [e for e in events if e["type"] == "rolling_stop"]
    assert len(stops) == 4 and all(e["reason"] == "no_progress" and e["stalled"] == 2 for e in stops)
    assert agents["r01"]["tokens"]["sessions"] == 4
    assert agents["r03"]["status"] == "idle"
    assert next(e for e in events if e["type"] == "rolling_close")["reason"] == "no_new_scored_factor"
    assert sweep.behavior_result(path, {})["behavior_status"] == "incomplete"
    assert "no_progress" in (path / "behavior/allocations.csv").read_text()


def test_behavior_failure_does_not_lose_completed_trial(monkeypatch, tmp_path):
    from analysis import functional_behavior

    def failing(*args):
        raise OSError("simulated")

    monkeypatch.setattr(functional_behavior, "write_behavior", failing)
    notes = {}
    assert sweep.behavior_result(tmp_path, notes) == {"behavior_status": "incomplete"}
    assert "OSError" in notes[tmp_path.name][0]
