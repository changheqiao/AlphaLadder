"""The director must decide for this round and have enough headroom to do so."""

import json

import pytest

from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.codex_app import TokenMeter
from orchestrator.events import read_events
from orchestrator.org import sweep, template
from orchestrator.org.rules import Rules
from orchestrator.org.rolling import RollingPool
from orchestrator.org.scheduler import OrgScheduler
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.scheduler import Trial
from orchestrator.token_sweep import reserve


def test_manager_headroom_replays_both_real_interruptions():
    rules = Rules(template.load("functional"))
    pool = RollingPool(rules, rules.budgets(12_000_000), 2, reserve(0.1))
    for balance, future, used, peak in [(8_940_177, 0, 108_385, 60_526), (3_646_231, 0, 100_575, 66_452)]:
        cap, target = pool.director_grants(balance, future)
        assert cap["lead1"] - target["lead1"] == 158_000
        assert sum(cap.values()) + len(rules.workers) * pool.floor <= balance
        assert target["lead1"] >= 158_000
        for hard, stopped in [(240_000, True), (cap["lead1"], False)]:
            meter = TokenMeter(hard, 0.1, 150_000)
            meter.update(dict(input_tokens=used), peak)
            assert meter.should_interrupt is stopped
    cap, target = pool.director_grants(12_000_000, 1)
    assert (cap["lead1"], target["lead1"]) == (398_000, 240_000)
    cap, target = pool.director_grants(pool.minimum_cycle * 2, 1)
    assert cap["lead1"] == 240_000 and target["lead1"] == 82_000
    with pytest.raises(ValueError):
        pool.director_grants(pool.minimum_cycle - 1, 0)


class RecoveryScripted(ScriptedOrg):
    def __init__(self, mode):
        super().__init__(ideas=1, early=True)
        self.mode = mode
        self.budgets = []

    def _manager(self, session, tool):
        n = session.brief["for_round"]
        if n == 1:
            return super()._manager(session, tool)
        phase = session.brief
        record = {"brief": phase}
        if "continuation" not in phase:
            if self.mode == "partial":
                record["partial"] = tool(
                    "direct", self._write(session, "partial.json", {"seats": {"r01": "new lane"}})
                )
        elif self.mode != "silent":
            record["recovered"] = tool(
                "direct",
                self._write(session, "renew.json", {"renew": True, "reason": "retain useful assignments"}),
            )
        return record

    def run(self, session, request):
        result = super().run(session, request)
        if session.phase == "direct" and session.brief["for_round"] == 2:
            self.budgets.append((session.token_budget, session.soft_budget, session.brief["token_budget"]))
            if not session.brief.get("continuation"):
                return SessionResult(
                    result.transcript,
                    0,
                    {"total_tokens": 160_000, "charged_tokens": 160_000},
                    "token_budget",
                    True,
                )
        return result


@pytest.mark.parametrize(
    ("mode", "decision", "covered"), [("silent", "fallback", 0), ("partial", "issued", 8), ("renew", "renewed", 8)]
)
def test_previous_direction_cannot_skip_recovery(engine, tmp_path, mode, decision, covered):
    path = tmp_path / mode
    scheduler = OrgScheduler(
        Trial(structure="token_team", n=8, rounds=2),
        engine,
        FakeAdapter(),
        path,
        jobs=2,
        template=template.load("functional"),
        binding="hard",
        budget_policy="rolling",
        token_budget=1_500_000,
        cached_weight=0.1,
    )
    seats = RecoveryScripted(mode)
    scheduler.adapter = seats
    scheduler.run()
    ev = list(read_events(path / "events.jsonl"))
    [second] = [e for e in ev if e["type"] == "org_phase" and e["round"] == 2]
    assert second["decision"] == decision and second["covered"] == covered and second["expected"] == 8
    assert second["output"] is (mode != "silent")
    assert second["sessions"] == 2 and seats.budgets == [(398000, 160000, 240000), (238000, 80000, 80000)]
    retry = seats.records["lead1", "direct", 2, 2]["brief"]
    assert retry["complete_assignment_now"] and "ledger" not in retry and "library" not in retry
    assert len(retry["delivery"]["pending_seats"]) == (7 if mode == "partial" else 8)
    assert all(
        seats.records[a, "research", 2, 1]["org"]["directive"]["round"] == (1 if mode == "silent" else 2)
        for a in scheduler.researchers
    )
    if mode == "partial":
        assert seats.records["r01", "research", 2, 1]["org"]["directive"]["text"] == "new lane"
    metrics = sweep.behavior_result(path, {})
    assert metrics["behavior_direct_" + decision] == (2 if decision == "issued" else 1)
    assert metrics["behavior_direct_phases"] == 2
    assert json.loads((path / "behavior/summary.json").read_text())["behavior_status"] == "event_only"


def test_renewal_requires_prior_directives_and_a_reason(engine, tmp_path):
    scheduler = OrgScheduler(
        Trial(structure="token_team", n=8, rounds=2),
        engine,
        FakeAdapter(),
        tmp_path / "x",
        template=template.load("functional"),
        binding="hard",
        budget_policy="rolling",
        token_budget=1_500_000,
        cached_weight=0.1,
    )
    broker = scheduler._make_broker()
    try:
        token = broker.open_session("lead1", "direct", None)
        with pytest.raises(ValueError, match="standing"):
            broker.call(token, "direct", dict(renew=True, reason="no prior"))
        reply = broker.call(token, "direct", {"seats": {"r01": "only one"}})
        assert reply["decision"] == "partial" and reply["covered"] == 1 and not reply["can_renew"]
        broker.call(token, "direct", {"all": "initial"})
        broker.close_session(token, SessionResult(tmp_path / "x"))
        broker.open_round(1)
        for stage in scheduler.rules.stages:
            broker.open_step(stage, 1)
            broker.close_step(stage, 1)
        broker.finish_round()
        broker.close_gate(1)
        token = broker.open_session("lead1", "direct", None)
        with pytest.raises(ValueError, match="Explain"):
            broker.call(token, "direct", {"renew": True})
        assert broker.directives.delivery("lead1", 2, scheduler.researchers)["decision"] == "fallback"
    finally:
        broker.close()
