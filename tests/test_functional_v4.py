"""Local development fixtures for private paths and the inter-stage decision trail."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from functional_v4 import host
from functional_v4.host.audit import report
from functional_v4.host.continuity import Continuity
from functional_v4.host.team import EvidenceScheduler, ScriptedEvidence
from orchestrator.adapter import FakeAdapter
from orchestrator.events import read_events
from orchestrator.org import prompts, sweep
from orchestrator.org.rules import Rules
from orchestrator.scheduler import Trial
from tests.test_functional_support import enabled


def test_bound_role_instructions_are_v4_and_restore():
    old = prompts.prompt
    with host.installed():
        assert prompts.prompt is host.prompt
        rules = Rules(enabled())
        assert "qr-path finish" in prompts.prompt(rules, "r01")
        assert "integrity" in prompts.prompt(rules, "r05")
        assert "contested=true" in prompts.prompt(rules, "r08")
        assert "v4_review" in prompts.prompt(rules, "lead1")
    assert prompts.prompt is old


@pytest.mark.parametrize("field,value", [("decision", "rerun"), ("avoid", "  "), ("next", "x" * 281),
                                         ("finding", 42), ("agent", "r02")])
def test_no_invalid_or_cross_seat_path(field, value):
    request = dict(decision="finish", avoid="repeat", finding="case", next="consequence")
    request[field] = value
    fake = SimpleNamespace(round=1, round_open=True, pipeline=SimpleNamespace(open="idea"),
                           _role=lambda agent: "idea")
    session = SimpleNamespace(phase="research", agent="r01", round=1)
    with pytest.raises(ValueError):
        Continuity._call(fake, "token", session, "proposal_path", request)


def test_early_exit_needs_fresh_opt_in_and_obeys_limits(monkeypatch):
    from functional_v3.host.team import FocusScheduler
    monkeypatch.setattr(FocusScheduler, "_progress_counter", lambda *_: lambda result, left, *args: left >= 250000)
    team = object.__new__(EvidenceScheduler)
    team.rules = Rules(enabled())
    broker = SimpleNamespace(paths={}, round=2, log=lambda *a, **kw: None, step_progress=lambda _: 0)
    check = team._progress_counter(broker, "r01")
    result = SimpleNamespace(status="ok", transcript=Path("second/transcript.jsonl"))
    assert not check(result, 350000, 0, 1)
    broker.paths["r01"] = dict(session="first", decision="resume")
    assert not check(result, 350000, 0, 1)
    broker.paths["r01"]["session"] = "second"
    assert not check(result, 249999, 0, 1)
    assert check(result, 350000, 0, 1)
    broker.paths["r01"]["decision"] = "finish"
    assert not check(result, 350000, 0, 1)


def test_continuation_and_vote_replay_use_delivered_prompts(tmp_path, engine):
    root = tmp_path / "fixture"
    with host.installed():
        team = sweep.OrgScheduler(Trial(structure="token_team", n=8, rounds=2, seed=1605851573),
                                  engine, FakeAdapter(), root, template=enabled(), binding="hard",
                                  jobs=3, budget_policy="rolling", shared_runtime=True,
                                  token_budget=1_500_000, cached_weight=.1)
        team.adapter = ScriptedEvidence(subprocess_tools=True, early=True, ideas=1)
        result = team.run()
        assert result["charged_tokens"] <= 12_000_000
        review = report(root, tmp_path / "review")
        assert review["verified"] and review["approved_after_fail"] > 0
        assert review["proposers"]["cards_delivered"] > 0
        assert review["proposers"]["resumed_same_round"] > 0
        label = next(x["session"] for x in read_events(root / "events.jsonl")
                     if x["type"] == "session_started" and x["phase"] == "support")
        prompt = root / "sessions" / label / "prompt.txt"
        prompt.write_text("stale binding\n" + prompt.read_text())
        with pytest.raises(ValueError, match="role prompt"):
            report(root, tmp_path / "tamper")
