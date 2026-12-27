"""Whole-team context and budget checks with synthetic data only."""
from dataclasses import replace
import json

import pytest

from functional_v3 import host
from functional_v3.host.team import FocusPool
from orchestrator import trajectory
from orchestrator.adapter import FakeAdapter
from orchestrator.events import read_events
from orchestrator.org import checker, foreground_launch, prompts, rolling, scheduler, sweep
from orchestrator.org.codex import OfflineCodex
from orchestrator.org.rules import Rules
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.scheduler import Trial
from orchestrator.token_sweep import DEFAULT_RATES, reserve
from tests.test_functional_support import enabled


def test_installed_is_scoped_to_one_process():
    original = (sweep.run, sweep.OrgScheduler, scheduler.OrgBroker, sweep.INFRASTRUCTURE_RERUNS,
                prompts.prompt, foreground_launch.launcher, trajectory.CODE_DIRS)
    expected = host.source_sha()
    with pytest.raises(RuntimeError, match="fresh process"), host.installed():
        assert expected == host.source_sha() == trajectory.code_identity()["source_sha256"]
        assert "functional_v3/host" in sweep.HIDDEN_IN_CHECKOUT
        assert prompts.prompt is host.focused.prompt and prompts.prompt.__module__ == "functional_v3.host.prompts"
        assert scheduler.prompts.support_prompt is host.focused.support_prompt
        assert sweep.INFRASTRUCTURE_RERUNS == 0
        assert foreground_launch.launcher("codex", [])[-2].endswith("functional_v3/seat.py")
        with host.installed():
            pytest.fail("Nested installation allowed")
    assert original == (sweep.run, sweep.OrgScheduler, scheduler.OrgBroker, sweep.INFRASTRUCTURE_RERUNS,
                        prompts.prompt, foreground_launch.launcher, trajectory.CODE_DIRS)


def test_weights_change_only_discretionary_grants():
    rules = Rules(enabled())
    parameters = rules, rules.budgets(12_000_000), 2, reserve(.1)
    old, new = rolling.RollingPool(*parameters), FocusPool(*parameters)
    inbox = {"r01": 1, "r02": 2}
    future = 1
    free = 10_000_000
    call = free, "idea", inbox, future
    baseline = old.grants(*call)
    for factor in range(1, 5):
        new.weights = dict.fromkeys(rules.stages, factor)
        assert new.grants(*call) == baseline
    new.weights["idea"] = 1
    assert sum(new.grants(*call).values()) < sum(baseline.values())
    new.weights = dict.fromkeys(rules.stages, 1) | {"idea": 4}
    x = new.grants(*call)
    assert sum(baseline.values()) < sum(x.values()) <= free - future * old.minimum_cycle - 6 * old.floor
    assert x["r02"] > x["r01"] >= old.floor
    assert old.pressure == new.pressure
    tight = future * old.minimum_cycle + 8 * old.floor
    assert new.grants(tight, *call[1:]) == dict.fromkeys(inbox, old.floor)
    assert not new.grants(tight - 1, *call[1:])


class FocusScripted(ScriptedOrg):
    def _manager(self, session, tool):
        b = session.brief
        data = dict(all="Study the assigned mechanism.", tool_budget=min(150_000, b["toolbox"]["maximum"]))
        if b["for_round"] == 1:
            data["stage_weights"] = dict(idea=2, code=1, test=1, validation=1)
        return tool("direct", self._write(session, "direct.json", data))

    def run(self, session, request):
        d = session.workdir
        # Mirror OfflineCodex's private channel to inspect the actual permission map.
        spec = replace(session, endpoint="fifo:///unused", tools_dir=d.parent / "tools")
        roots, _ = OfflineCodex(rates=DEFAULT_RATES)._permissions(spec, d.parent / "config")
        if session.phase != "research":
            assert session.brief["baseline"] is None
            assert not (d / "TASK.md").exists() and not (d / "baseline_factors").exists()
            assert roots[session.development_store.resolve()] == "deny"
            if session.phase == "support":
                assert not list(d.iterdir())
                (d / "synthetic.private").write_text("synthetic")
            else:
                assert "TASK.md" not in session.prompt
                assert not set(session.brief).intersection(("library", "ledger", "board"))
            assert "inbox" not in session.brief["org"]
        else:
            assert roots[session.development_store.resolve()] == "read"
            assert not (d / "synthetic.private").exists()
            assert (d / "TASK.md").is_file()
            assert "my_factors" not in session.brief.get("continuation", {})
            assert all("source" not in item for item in session.brief["org"]["inbox"])
        return super().run(session, request)


def test_end_to_end_feedback_and_role_isolation(tmp_path, engine):
    path = tmp_path / "functional"
    with host.installed():
        team = sweep.OrgScheduler(
            Trial(structure="token_team", n=8, rounds=2, seed=1605851573), engine, FakeAdapter(), path,
            template=enabled(), binding="hard", jobs=3, budget_policy="rolling", shared_runtime=True,
            token_budget=1_500_000, cached_weight=.1)
        team.adapter = FocusScripted(early=True, ideas=4)
        result = team.run()
        assert not checker.check(path)["problems"]
        assert result["charged_tokens"] <= 12_000_000
        notes = {}
        sweep.behavior_result(path, notes, shared_runtime=True)
        assert not notes
    ev = list(read_events(path / "events.jsonl"))
    allocations = [e["weights"] for e in ev if e["type"] == "context_allocation"]
    assert [a["idea"] for a in allocations] == [2, 1]
    assert sum(e["type"] == "context_dispatch" for e in ev) == sum(e["type"] == "session_ended" for e in ev)
    assert any(e["type"] == "context_dispatch" and e["role"] == "support" for e in ev)
    log = json.loads((path / "behavior/context/summary.json").read_text())
    assert log["simulated"] and log["feedback_status"] == {"verified": 2, "final_round": 2}
    assert all(r["sessions"] == r["verified_prompts"] for r in log["roles"])
    feedback = log["feedback_verified"]
    for group, evidence in (("items", "shown"), ("test_fail", "with_note"), ("validation", "with_reason"),
                            ("reject", "with_reason")):
        assert feedback[group + "_eligible"] == feedback[f"{group}_{evidence}"] > 0
    manager = json.loads((path / "sessions/01-lead1-direct-1/brief.json").read_text())
    assert manager["research_summary"]["other"]["test_failed"] > 0
    assert len(list((path / "feedback").glob("*/*.json"))) == 4
