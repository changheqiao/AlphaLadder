"""Adversarial receipt checks on one scripted development fixture. No model calls."""
import json
import shutil

import pytest

from committee_v2 import host
from committee_v2.host import audit
from committee_v2.host.team import ScriptedCommittee
from orchestrator.adapter import FakeAdapter
from orchestrator.events import read_events
from orchestrator.org import sweep
from orchestrator.scheduler import Trial


@pytest.fixture(scope="module")
def trial(engine, tmp_path_factory):
    root = tmp_path_factory.mktemp("committee-v2-audit") / "committee"
    with host.installed():
        scheduler = sweep.OrgScheduler(
            Trial(structure="token_team", n=8, rounds=2, seed=1605851573), engine, FakeAdapter(), root,
            template=host.design(), binding="hard", jobs=3, budget_policy="adaptive",
            shared_runtime=True, token_budget=1_500_000, cached_weight=.1)
        scheduler.adapter = ScriptedCommittee()
        scheduler.run()
    return root


def test_stage_usage_and_delivery(trial, tmp_path):
    with host.installed():
        summary = audit.report(trial, tmp_path / "audit")
    assert summary == json.loads((tmp_path / "audit/summary.json").read_text())
    assert summary["verified"] and summary["simulated"]
    assert summary["prepare_charged_tokens"] == 6 * 120_000
    assert summary["vote_charged_tokens"] == 6 * 30_000
    assert len(summary["committee_stages"]) == 6
    for row in summary["committee_stages"]:
        assert row["prepare"]["session"] != row["vote"]["session"]
        assert row["votes"] == summary["rounds"][row["round"] - 1]["queued"] > 0


def drop_one_vote(events):
    # Remove an opinion without changing the majority, eligibility, or costs. V1 permits this.
    decisions = next(e["results"] for e in events if e["type"] == "gate_result")
    for ballot in (e for e in events if e["type"] == "gate_vote" and e["round"] == 1):
        for key, opinion in ballot["votes"].items():
            tally = decisions[key]
            if opinion == "approve" and tally["approvals"] == 2:
                continue
            tally["approvals" if opinion == "approve" else "rejections"] -= 1
            del ballot["votes"][key], ballot["reasons"][key]
            if not ballot["votes"]:
                events.remove(ballot)
            phase = next(e for e in events if e["type"] == "org_phase" and e["agent"] == ballot["agent"])
            phase["output"] = False
            return
    pytest.fail("The scripted ballots must include at least one non-pivotal opinion")


@pytest.mark.parametrize(("change", "message"), [
    ("partial", "Missing mandatory committee votes"),
    ("early", "outside the voting session"),
    ("blank", "give a reason"),
    ("incomplete", "reported missing votes"),
    ("vote_brief", "stage or work budget"),
    ("label", "session label"),
    ("evaluation", "Research activity"),
    ("work_target", "stage or work budget"),
    ("cushion", "stage limits"),
    ("release", "reserve release"),
    ("worker_draw", "protected Committee budget"),
])
def test_invalid_two_stage_receipts_never_verified(trial, tmp_path, change, message):
    root = shutil.copytree(trial, tmp_path / "trial")
    path = root / "events.jsonl"
    events = list(read_events(path))
    vote = next(e for e in events if e["type"] == "gate_vote")
    if change == "partial":
        drop_one_vote(events)
    elif change == "blank":
        vote["reasons"][next(iter(vote["votes"]))] = "   "
    elif change == "incomplete":
        events.insert(events.index(vote), dict(type="committee_incomplete", agent=vote["agent"], round=1))
    elif change == "vote_brief":
        folder = root / "sessions/01-committee1-gate-2"
        brief = json.loads((folder / "brief.json").read_text())
        brief["round"]["token_budget"] = 120_000
        (folder / "brief.json").write_text(json.dumps(brief))
        prompt = folder / "prompt.txt"
        prompt.write_text(prompt.read_text().rsplit("\n\n", 1)[0] + "\n\n" + json.dumps(brief))
    elif change == "label":
        old = root / "sessions/01-committee1-gate-2"
        new = old.with_name("01-committee1-gate-3")
        old.rename(new)
        for event in events:
            if event.get("session") == old.name:
                event["session"] = new.name
    elif change == "early":
        events.remove(vote)
        events.insert(next(i for i, e in enumerate(events)
                           if e["type"] == "session_ended" and e["agent"] == vote["agent"]), vote)
    elif change == "evaluation":
        events.insert(events.index(vote), dict(type="evaluate", agent=vote["agent"], phase="gate",
                                               round=1, factor_ids=[next(iter(vote["votes"]))], folds=None))
    elif change == "work_target":
        next(e for e in events if e["type"] == "session_started" and e["phase"] == "gate")["token_budget"] += 1
    elif change == "cushion":
        hard = next(e["stage_hard"] for e in events if e["type"] == "org_phase")
        hard["prepare"] += 1
        hard["vote"] -= 1
    elif change == "release":
        next(e for e in events if e["type"] == "adaptive_release" and not e["before_work"])["credits"]["r01"] += 1
    elif change == "worker_draw":
        next(e for e in events if e["type"] == "adaptive_grant")["hard"]["r02"] += 1
    path.write_text("".join(json.dumps(dict(e, seq=i)) + "\n" for i, e in enumerate(events, 1)))
    with host.installed():
        if change == "partial":
            assert audit.base_report(root, tmp_path / "v1-policy")["verified"]
        with pytest.raises(ValueError, match=message):
            audit.report(root, tmp_path / "audit")
    assert not (tmp_path / "audit/summary.json").exists()
