"""Run the real scheduler and the local tool channel on generated data only."""
from concurrent.futures import Future
import json

import pytest

from analysis import functional_behavior
from lab_v2 import host
from lab_v2.host.audit import report
from lab_v2.host.broker import LabBroker
from lab_v2.host.team import window_target
from orchestrator import trajectory
from orchestrator.adapter import FakeAdapter
from orchestrator.events import read_events
from orchestrator.org import checker, scheduler, sweep, template
from orchestrator.scheduler import Trial


def make(engine, path):
    with_template = template.load("lab")
    config = Trial(structure="token_team", n=8, rounds=2, seed=1605851573)
    return host.LabScheduler(config, engine, FakeAdapter(), path, jobs=3, token_budget=1_500_000,
                             cached_weight=.1, template=with_template, binding="hard", budget_policy="adaptive")


def test_installation_scoped_and_fingerprinted():
    original = sweep.run, scheduler.OrgBroker, trajectory.CODE_DIRS, sweep.prompt_sha256
    with host.installed():
        assert sweep.OrgScheduler is host.LabScheduler
        assert scheduler.OrgBroker is host.LabBroker
        assert trajectory.CODE_DIRS[-1] == "lab_v2"
        assert "lab_v2/host" in sweep.HIDDEN_IN_CHECKOUT
        assert sweep.prompt_sha256 is not original[-1]
    assert original == (sweep.run, scheduler.OrgBroker, trajectory.CODE_DIRS, sweep.prompt_sha256)


@pytest.mark.parametrize("speaker", [True, False])
@pytest.mark.parametrize("balance", [624000, 720000, 1300000])
def test_response_reserves_inside_worker_balance(balance, speaker):
    reserve, minimum = 158000, 50000
    target = balance - reserve
    work = window_target(balance, target, reserve, minimum, True)
    speech = minimum + reserve if speaker else 0
    for first_cost in (100, work, work + reserve):
        paid = first_cost + speech
        second = window_target(balance - paid, target - paid, reserve, minimum, False)
        assert second >= minimum and second + reserve + paid <= balance
    with pytest.raises(ValueError):
        window_target(623999, 465999, reserve, minimum, True)


def test_two_rounds_with_real_seminar_and_accounting(engine, tmp_path):
    trial = tmp_path / "trial"
    with host.installed():
        team = make(engine, trial)
        team.adapter = host.LabScripted(subprocess_tools=True)
        result = team.run()
    assert not checker.check(trial)["problems"]
    meetings = report(trial, tmp_path / "review")
    assert meetings["simulated"] and meetings["verified"]
    assert meetings["assessments"] == meetings["reports"] == 32
    assert meetings["seminars"] == 2 and meetings["deliveries"] == 16
    assert meetings["charged_tokens"] == result["charged_tokens"]
    summary = {}
    tables = functional_behavior.report(trial, summary)
    assert len(tables["sessions"]) == 40
    assert summary["totals"]["charged_tokens"] == result["charged_tokens"] <= 12_000_000
    assert summary["unspent"] + result["charged_tokens"] == 12_000_000
    ledger = json.loads((trial / "agent_ledger.json").read_text())
    for row in ledger.values():
        assert len(row["round_charged_tokens"]) == 2
        assert sum(row["round_charged_tokens"]) == row["tokens"]["charged_tokens"]
    events = list(read_events(trial / "events.jsonl"))
    assert len([e for e in events if e["type"] == "lab_message"]) == 38
    for number in (1, 2):
        for agent in team.researchers:
            def view(i):
                return json.loads((trial / "sessions" / f"{number:02}-{agent}-research-{i}" / "brief.json").read_text())
            first = view(1)["meeting"]
            second = view(2)["meeting"]
            assert first["stage"] == "first" and second["stage"] == "second"
            assert first["feedback"] is None if number == 1 else first["feedback_stage"] == "closing"
            assert bool(first["reference"]["folds"]) == (number == 2)
            assert second["feedback_stage"] == "midpoint" and second["talk"]["ref"]
            assert "reports" not in second and len(second["directions"]) == 8


def test_reports_only_accept_a_completed_job_of_this_researcher_in_this_window():
    broker = object.__new__(LabBroker)
    broker.round = 2
    job = "job-000001"
    future = Future()
    broker.jobs = {job: ("private", future)}
    broker.refs = {(2, "first", "r01", job): (job, "quick")}
    with pytest.raises(ValueError, match="completed score"):
        broker.proof("r01", "first", job)
    future.set_result({"pnl_bps": 1.5, "daily": ["never shared"]})
    assert broker.proof("r01", "first", job)["metrics"] == {"pnl_bps": 1.5}
    for stage, agent in (("first", "r02"), ("second", "r01")):
        with pytest.raises(ValueError, match="own completed"):
            broker.proof(agent, stage, job)
    broker.round = 3
    with pytest.raises(ValueError, match="own completed"):
        broker.proof("r01", "first", job)
