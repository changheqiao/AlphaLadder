"""Multi-round token teams (L0, isolated): equal round budgets that carry forward, a soft session
target, own work kept across rounds, and briefs that do not depend on team size or scheduling."""
import json

import pytest

from baselines.factors import TEN_FACTORS
from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.codex_app import TokenMeter
from orchestrator.events import read_events
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS

SEED = PROTOCOL_SEEDS[0]
NAMES = sorted(TEN_FACTORS)


class Rounds(FakeAdapter):
    """Paid fake: each session submits one baseline factor (a different one per round), nominates
    everything it has, and spends `spend(session)` charged tokens."""
    paid = True

    def __init__(self, spend=None):
        super().__init__(self._script)
        self.spend = spend or (lambda session: session.soft_budget or session.token_budget)
        self.briefs, self.seen = [], []

    def _script(self, session, tool):
        session.report_tokens({"total_tokens": 1})   # a first metered response lets the next agent start
        self.briefs.append((session.agent, dict(session.brief)))
        mine = [item["id"] for item in (session.brief.get("continuation") or {}).get("my_factors", [])]
        self.seen.append((session.agent, session.brief.get("round", {}).get("number", 1), mine))
        number = session.brief.get("round", {}).get("number", 1)
        index = int(session.agent[1:]) * 3 + number
        name = NAMES[index % len(NAMES)]
        path = session.workdir / f"{name}.py"
        path.write_text(TEN_FACTORS[name])
        key = tool("submit", str(path), "--name", name, "--why", "Fixture.", "--wait")["factor_id"]
        tool("select", *dict.fromkeys([*mine, key]))

    def run(self, session, request):
        super().run(session, request)
        used = self.spend(session)
        status = "token_budget" if used >= (session.soft_budget or session.token_budget) else "ok"
        return SessionResult(session.transcript, 0.0, {"total_tokens": used, "charged_tokens": used}, status, True)


def run_team(engine, tmp_path, *, n=1, rounds=4, budget=1_000_000, jobs=None, adapter=None, name="t"):
    scheduler = Scheduler(Trial(structure="token_team", n=n, rounds=rounds, seed=SEED), engine, FakeAdapter(),
                          tmp_path / name, jobs=jobs or n, token_budget=budget)
    scheduler.adapter = adapter or Rounds()
    return scheduler, scheduler.run()


def test_soft_target_stops_a_session_without_the_reserve():
    meter = TokenMeter(1_000_000, soft=250_000)
    meter.update({"input_tokens": 200_000, "output_tokens": 0}, 150_000)
    assert not meter.should_interrupt          # 200k + reserve is below the 1M limit, and below 250k
    meter.update({"input_tokens": 251_000, "output_tokens": 0}, 150_000)
    assert meter.should_interrupt and not meter.exceeded


def test_each_round_gets_an_equal_share_and_the_total_is_spent(engine, tmp_path):
    scheduler, result = run_team(engine, tmp_path)
    entry = result["agents"]["r01"]
    assert entry["round_charged_tokens"] == [250_000] * 4 and entry["tokens"]["charged_tokens"] == 1_000_000
    assert entry["status"] == "token_budget"


def test_unspent_round_budget_carries_forward(engine, tmp_path):
    # Round 1: the agent's only session ends on its own after 100k; 150k of the round is left,
    # below the continuation minimum, so the round ends for it and the rest carries forward.
    calls = {"n": 0}

    def spend(session):
        calls["n"] += 1
        return 100_000 if calls["n"] == 1 else session.soft_budget

    scheduler, result = run_team(engine, tmp_path, adapter=Rounds(spend))
    charged = result["agents"]["r01"]["round_charged_tokens"]
    assert charged == [100_000, 300_000, 300_000, 300_000]
    targets = [event["targets"]["r01"] for event in read_events(scheduler.directory / "events.jsonl")
               if event["type"] == "round_budgets"]
    assert targets == [250_000, 300_000, 300_000, 300_000]


def test_own_factors_from_earlier_rounds_stay_usable(engine, tmp_path):
    adapter = Rounds()
    scheduler, result = run_team(engine, tmp_path, adapter=adapter)
    by_round = {number: mine for agent, number, mine in adapter.seen}
    assert by_round[1] == [] and len(by_round[2]) == 1 and len(by_round[4]) == 3
    nominations = [event for event in read_events(scheduler.directory / "events.jsonl") if event["type"] == "nominate"]
    assert len(nominations[-1]["factor_ids"]) == 4            # the last nomination spans all four rounds
    assert len(result["final_set"]) >= 1


def test_briefs_have_the_same_keys_for_every_team_size_and_scheduling(engine, tmp_path):
    keys = {}
    for n, jobs in ((1, 1), (2, 1), (2, 2), (4, 2)):
        adapter = Rounds()
        run_team(engine, tmp_path, n=n, jobs=jobs, adapter=adapter, name=f"n{n}j{jobs}", budget=2_000_000)
        keys[(n, jobs)] = {frozenset(brief) for _, brief in adapter.briefs}
        first = [brief for agent, brief in adapter.briefs if agent == "r01" and brief["round"]["number"] == 1][0]
        assert first["round"] == {"number": 1, "of": 4, "token_budget": 500_000}
    assert len({frozenset().union(*value) for value in keys.values()}) == 1


def test_one_round_is_the_v3_behaviour(engine, tmp_path):
    adapter = Rounds()
    scheduler, result = run_team(engine, tmp_path, rounds=1, adapter=adapter)
    assert all("round" not in brief for _, brief in adapter.briefs)
    assert result["agents"]["r01"]["round_charged_tokens"] == [1_000_000]


def test_a_timeout_after_real_work_is_a_valid_round_end(engine, tmp_path):
    class TimesOut(Rounds):
        def run(self, session, request):
            result = super().run(session, request)
            # Every session hits the wall clock after its tool work, with a little of the round left.
            return SessionResult(result.transcript, 0.0, result.tokens, "timeout", True)

    scheduler, result = run_team(engine, tmp_path, adapter=TimesOut())
    assert result["agents"]["r01"]["status"] == "timeout_with_work"
    assert len(result["agents"]["r01"]["round_charged_tokens"]) == 4


def test_continuation_brief_lists_a_capped_number_of_own_factors(engine, tmp_path):
    from orchestrator.broker import MY_FACTORS_CAP, Broker
    broker = Broker(tmp_path / "b", engine, structure="token_team", researchers=("r01",))
    try:
        for i in range(MY_FACTORS_CAP + 15):
            key = f"f{i:03d}"
            broker.library[key] = {"id": key, "name": key, "why": "w", "round": 1, "pnl_bps": i, "se_bps": 1, "ic": 0,
                                   "submissions": [{"agent": "r01", "id": key, "name": key, "why": "w", "round": 1}]}
        mine = broker.own_submissions("r01")
        assert len(mine) == MY_FACTORS_CAP and mine[0]["pnl_bps"] == MY_FACTORS_CAP + 14   # the best first
    finally:
        broker.close()


def test_workdirs_under_slash_tmp_are_refused(engine, tmp_path, monkeypatch):
    import tempfile
    from orchestrator.adapter import DispatchError
    monkeypatch.setattr(tempfile, "tempdir", "/private/tmp")
    scheduler = Scheduler(Trial(structure="token_team", n=1, rounds=1, seed=SEED), engine, FakeAdapter(),
                          tmp_path / "t", token_budget=1_000)
    with pytest.raises(DispatchError, match="TMPDIR"):
        scheduler._workdir("r01")
