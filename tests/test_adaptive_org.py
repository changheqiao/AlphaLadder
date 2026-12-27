"""Shared round scheduling, exercised locally with scripted seats and the real broker."""
import pytest

from analysis import functional_behavior
from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.org import checker, template
from orchestrator.org.scheduler import OrgScheduler
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.scheduler import Trial
from tests.test_org import SEED, events, worker


def run_adaptive(engine, path, name, seats, *, binding="hard", rounds=2, budget=1_500_000):
    team = template.load(name)
    scheduler = OrgScheduler(
        Trial(structure="token_team", n=team.workers, rounds=rounds, seed=SEED),
        engine, FakeAdapter(), path, jobs=2, token_budget=budget, cached_weight=.1,
        template=team, binding=binding, budget_policy="adaptive",
    )
    scheduler.adapter = seats
    result = scheduler.run()
    check = checker.check(path)
    assert not check["problems"]
    summary = {}
    tables = functional_behavior.report(path, summary)
    assert summary["behavior_status"] == "event_only"
    assert summary["budget_policy"] == "adaptive" and summary["rounds_played"] == rounds
    assert summary["totals"]["charged_tokens"] == result["charged_tokens"]
    assert summary["unspent"] >= 0 and result["charged_tokens"] + summary["unspent"] == scheduler.team_tokens
    assert all(row["unspent"] >= 0 for row in tables["seats"])
    assert sum(row["final_budget"] for row in tables["seats"]) == scheduler.team_tokens
    assert sum(row["unspent"] for row in tables["seats"]) == summary["unspent"]
    for release in events(path, "adaptive_release"):
        assert sum(release["returned"].values()) == sum(release["credits"].values())
    grants = events(path, "adaptive_grant")
    assert len(grants) == rounds
    for grant, settled in zip(grants, events(path, "adaptive_settle"), strict=True):
        assert grant["round"] == settled["round"]
        for agent, hard in grant["hard"].items():
            assert grant["balances"][agent] - hard >= (rounds - grant["round"]) * 408_000
            assert hard == settled["charged"][agent] + settled["returned"][agent]
    return result, check


class MatrixScripted(ScriptedOrg):
    @staticmethod
    def default_votes(seat, queue):
        return {key: {"vote": "approve", "reason": "Scripted approval"} for key in queue}

    def _manager(self, session, tool):
        record = super()._manager(session, tool)
        record["limits"] = session.soft_budget, session.token_budget
        record["meter"] = tool("budget")
        return record


def test_matrix_preserves_all_four_phases_per_function_lead(engine, tmp_path):
    seats = MatrixScripted()
    path = tmp_path / "matrix"
    run_adaptive(engine, path, "matrix", seats)
    phases = events(path, "org_phase")
    assert len(phases) == 12
    for agent in ("function_lead1", "function_lead2"):
        work = [e for e in phases if e["agent"] == agent]
        assert [(e["round"], e["phase"]) for e in work] == [
            (1, "direct"), (1, "gate"), (2, "direct"), (2, "gate")]
        for e in work:
            assert e["output"] and e["sessions"] == 1 and e["target"] == 60_000
            session = seats.records[agent, e["phase"], e["round"], 1]
            assert session["limits"] == (60_000, 218_000)
            assert session["meter"]["agent_token_budget"] == 60_000


def test_lab_advice_ends_the_phase_without_binding_workers(engine, tmp_path):
    seats = ScriptedOrg()
    path = tmp_path / "lab"
    run_adaptive(engine, path, "lab", seats)
    assert [(e["round"], e["sessions"], e["output"]) for e in events(path, "org_phase")] == [
        (1, 1, True), (2, 1, True)]
    for number in (1, 2):
        for agent in (f"r{i:02}" for i in range(1, 9)):
            org = worker(seats, agent, number)["org"]
            assert "directive" not in org
            assert org["advice"] == [{"round": number, "from": "pi", "text": f"advice to {agent} for round {number}"}]


class DrawScripted(ScriptedOrg):
    """Probe only the CIO's cuts, leaving information boundaries unchallenged."""

    def run(self, session, request):
        result = super().run(session, request)
        if session.phase == "research" and session.round == 1 and session.agent in ("r01", "r02"):
            # Carry the last 200k (too little for another session) so the seats have
            # 300k of their own surplus over the final round's protected minimum.
            used = session.soft_budget - 200_000
            return SessionResult(session.transcript, 0, {"total_tokens": used, "charged_tokens": used}, "ok", True)
        return result

    def _worker(self, session, tool):
        record = super()._worker(session, tool)
        if session.agent in ("r01", "r02") and session.round == 2 and self.counts[session.agent, "research", 2] == 1:
            record["before"] = tool("budget")["agent_token_budget"]
            record["draw"] = self._try(tool, "budget", "--draw")
            record["after"] = tool("budget")["agent_token_budget"]
        return record


@pytest.mark.parametrize("binding,rounds", [("hard", 3), ("soft", 3), ("soft", 2)])
def test_pods_draw_uses_only_the_cut_seats_own_future_budget(engine, tmp_path, binding, rounds):
    path = tmp_path / "pods"
    moves = {"pod1": -600_000, "pod2": 600_000}
    seats = DrawScripted(moves=moves)
    result, check = run_adaptive(engine, path, "pods", seats, binding=binding, rounds=rounds, budget=2_500_000)
    moves_log = events(path, "allocation")
    assert len(moves_log) == rounds - 1
    assert all(e["moves"] == moves and e["moved"] < e["max_move"] for e in moves_log)
    by_round = {e["round"]: e for e in events(path, "org_round_budgets")}
    assert not any(by_round[rounds]["draw_room"].values()) and not by_round[rounds]["drawn"]
    allowed = rounds == 3 and binding == "soft"
    assert check["by_rule"].get("allocate.round", 0) == (2 if rounds == 3 else 0)
    for agent in ("r01", "r02"):
        second = by_round[2]
        assert second["moves"][agent] == -300_000
        record = worker(seats, agent, 2)
        assert record["before"] == second["allocation"][agent]
        draw = record["draw"]
        if allowed:
            assert draw["result"]["granted_tokens"] == second["drawn"][agent] == 300_000
        else:
            assert ("nothing to draw on" if rounds == 2 else "allocate.round") in draw["refused"]
            assert agent not in second["drawn"]
        assert ((agent, "research", 2, 2) in seats.records) == allowed
        charged = result["agents"][agent]["round_charged_tokens"][1]
        assert charged == record["after"] == record["before"] + second["drawn"].get(agent, 0)


class BudgetOnlyScripted(ScriptedOrg):
    def run(self, session, request):
        if session.agent == "r01" and session.round == 1 and session.phase == "research":
            session.report_tokens({"total_tokens": 1})
            request("budget", {})
            return SessionResult(session.transcript, 0, {"total_tokens": 5000, "charged_tokens": 5000}, "ok", True)
        return super().run(session, request)


def test_budget_queries_alone_stop_after_two_sessions_and_next_round_can_work(engine, tmp_path):
    result, _ = run_adaptive(engine, tmp_path / "stall", "lab", BudgetOnlyScripted())
    first, second = result["agents"]["r01"]["round_charged_tokens"]
    assert first == 10_000 and second >= 250_000
    [stop] = [e for e in events(tmp_path / "stall", "adaptive_stop") if e["agent"] == "r01" and e["round"] == 1]
    assert stop["reason"] == "no_progress" and stop["stalled"] == 2
