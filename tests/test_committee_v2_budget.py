"""Exercise Committee V2 with scripted seats and a fixture, without a model."""
from dataclasses import replace
import json

import pytest

from committee_v2 import host
from committee_v2.host.team import ScriptedCommittee
from orchestrator import trajectory
from orchestrator.adapter import DispatchError, FakeAdapter
from orchestrator.events import read_events
from orchestrator.org import adaptive, checker, prompts, sweep, template
from orchestrator.scheduler import Trial
from review_teams.host import audit


def test_committee_v2_plan_and_isolation():
    original = sweep.templates, audit.template, prompts.prompt, trajectory.CODE_DIRS, adaptive.RUNTIME
    with host.installed():
        team = sweep.templates.load("committee")
        assert team.sha256 != template.load("committee").sha256
        assert audit.template.load("committee") == team
        with pytest.raises(ValueError, match="Committee only"):
            sweep.templates.load("pods")
        arm = sweep.check_arm(team, "hard", token_budget=1_500_000, rounds=2, cached_weight=.1,
                              session_tokens=None, division="random_direction", seed=1605851573,
                              budget_policy="adaptive", shared_runtime=True)
        assert arm.team_tokens == sum(arm.adaptive.limits.values()) == 12_000_000
        assert {arm.adaptive.limits[a] for a in arm.rules.gate_seats} == {932_000}
        assert arm.adaptive.reserve == 158_000
        assert arm.rules.template.knob["votes_needed"] == 2
        assert {arm.seat_budgets[a] for a in arm.rules.workers} == {1_387_500}
        assert {arm.adaptive.limits[a] for a in arm.rules.workers} == {1_150_500}
        assert "committee_stage" in arm._prompt_text("committee1")
        assert "committee_stage" not in arm._prompt_text("r01")
    assert original == (sweep.templates, audit.template, prompts.prompt, trajectory.CODE_DIRS, adaptive.RUNTIME)


def trial(engine, path, seats):
    scheduler = sweep.OrgScheduler(
        Trial(structure="token_team", n=8, rounds=2, seed=1605851573), engine, FakeAdapter(), path,
        template=sweep.templates.load("committee"), binding="hard", jobs=3, budget_policy="adaptive",
        shared_runtime=True, token_budget=1_500_000, cached_weight=.1)
    scheduler.adapter = seats
    scheduler.run()


def test_committee_v2_two_rounds(engine, tmp_path):
    path = tmp_path / "committee"
    with host.installed():
        seats = ScriptedCommittee()
        trial(engine, path, seats)
        result = audit.report(path, tmp_path / "audit")
        assert result["verified"] and result["simulated"]
        assert result["management_charged_tokens"] == 900_000
        assert result["charged_tokens"] <= 12_000_000
        assert not checker.check(path)["problems"]
        events = list(read_events(path / "events.jsonl"))
        phases = [e for e in events if e["type"] == "org_phase"]
        assert len(phases) == 6
        assert all(e["target"] == e["charged"] == 150_000 and e["hard_limit"] == 466_000 for e in phases)
        for e in phases:
            prep, vote = (seats.records[e["agent"], "gate", e["round"], i] for i in (1, 2))
            assert prep["budget"]["agent_token_budget"] == 120_000
            assert vote["budget"]["agent_token_budget"] == 30_000
            assert vote["memo"] == [r["id"] for r in prep["brief"]["queue"]]
            assert not vote["vote"]["left_in_queue"] and "library" not in vote["brief"]
        grants = [e for e in events if e["type"] == "adaptive_grant"]
        assert [set(e["targets"].values()) for e in grants] == [{575_250}, {535_750}]
    # Archived V1 must still reject a V2 receipt.
    with pytest.raises(ValueError, match="Configuration or ledger mismatch"):
        audit.report(path, tmp_path / "wrong-version")


class Overshoot(ScriptedCommittee):
    def _manager(self, session, tool):
        stage = session.brief["committee_stage"]
        key = session.brief["queue"][0]["id"]
        if stage == "prepare":
            assert session.token_budget == 278_000
            file = self._write(session, "early.json", {"votes": self.votes(session.agent, [key])})
            assert "Only the vote session" in self._try(tool, "vote", file)["refused"]
        else:
            assert session.token_budget == 188_000 and session.soft_budget == 30_000
            assert session.development_store in session.protected_paths
            assert session.brief["baseline"] is None
            assert "only qr-vote" in self._try(tool, "evaluate", key)["refused"]
        return super()._manager(session, tool)

    def run(self, session, request):
        result = super().run(session, request)
        if session.brief.get("committee_stage") == "prepare":
            # An overshooting response can consume the entire preparation buffer.
            return replace(result, tokens=dict(total_tokens=278_000, charged_tokens=278_000))
        return result


def test_prepare_overshoot_protects_vote_and_tools_are_stage_bound(engine, tmp_path):
    path = tmp_path / "overshoot"
    with host.installed():
        trial(engine, path, Overshoot())
        report = audit.report(path, tmp_path / "audit")
    assert report["prepare_charged_tokens"] == 6 * 278_000
    assert report["vote_charged_tokens"] == 6 * 30_000
    assert report["charged_tokens"] <= 12_000_000
    assert all(row["full_votes"] == row["queued"] > 0 for row in report["rounds"])


@pytest.mark.parametrize("abstain", [True, False], ids=["no-ballot", "one-missing"])
def test_no_gate_closure_or_next_round_with_missing_votes(engine, tmp_path, abstain):
    def ballot(agent, ids):
        return {} if abstain else ScriptedCommittee.default_votes(agent, ids[:-1])

    path = tmp_path / "missing"
    with host.installed(), pytest.raises(DispatchError, match="incomplete_ballot"):
        trial(engine, path, ScriptedCommittee(votes=ballot))
    events = list(read_events(path / "events.jsonl"))
    incident, = [e for e in events if e["type"] == "committee_incomplete"]
    keys = next(e["factor_ids"] for e in events if e["type"] == "gate_queue")
    assert incident["missing"] == (keys if abstain else keys[-1:])
    assert not any(e["type"] in {"gate_result", "final_set"} or e.get("round") == 2 for e in events)
    ledger = json.loads((path / "agent_ledger.json").read_text())
    assert ledger[incident["agent"]]["tokens"]["charged_tokens"] == 150_000
