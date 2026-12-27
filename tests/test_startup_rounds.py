"""Startup at the existing fleet budget. Synthetic data and scripted seats only."""
import pytest

from orchestrator.adapter import FakeAdapter
from orchestrator.org import checker, sweep, template
from orchestrator.org.scripted import ScriptedOrg
from research_runtime import host
from tests.test_org import QuietSecondRound, events, worker


def startup(rounds):
    return sweep.check_arm(
        template.load("startup"), "hard", token_budget=1_500_000, rounds=rounds,
        cached_weight=0.1, session_tokens=None, division="random_direction",
        seed=1605851573, budget_policy="adaptive", shared_runtime=True,
    )


def test_startup_rounds_with_original_budget_protection():
    with host.installed():
        arm = startup(3)
        assert arm.team_tokens == sum(arm.adaptive.limits.values()) == 12_000_000
        assert arm.adaptive.targets == {"founder": 120_000}
        assert arm.adaptive.floor == 408_000
        with pytest.raises(ValueError, match="cannot protect"):
            startup(4)


@pytest.mark.parametrize("script", [ScriptedOrg, QuietSecondRound])
def test_startup_round_three_uses_existing_pivot_rule(engine, tmp_path, script):
    path = tmp_path / "startup"
    seats = script()
    with host.installed():
        arm = startup(3)
        scheduler = sweep.OrgScheduler(
            arm.config, engine, FakeAdapter(), path, template=arm.template, binding=arm.binding,
            jobs=1, token_budget=1_500_000, cached_weight=0.1, budget_policy="adaptive", shared_runtime=True,
        )
        scheduler.adapter = seats
        result = scheduler.run()
    assert result["charged_tokens"] <= arm.team_tokens
    assert not checker.check(path)["problems"]
    assert [e["round"] for e in events(path, "adaptive_settle")] == [1, 2, 3]
    phases = events(path, "org_phase")
    assert [e["round"] for e in phases] == [1, 2, 3]
    assert phases[1]["skipped"] == "the direction stands"
    if script is QuietSecondRound:
        assert seats.records["founder", "direct", 3, 1]["brief"]["may_change_direction"]
        assert [e["round"] for e in events(path, "directions")] == [1, 3]
        final = "d3-founder"
    else:
        assert phases[2]["skipped"] == "the direction stands"
        assert [e["round"] for e in events(path, "directions")] == [1]
        final = "d1-founder"
    assert len(arm.rules.workers) == 8
    for agent in arm.rules.workers:
        assert worker(seats, agent, 3)["org"]["directive"]["id"] == final
