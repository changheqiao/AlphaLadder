"""Exercise the native two-round scheduler with synthetic seats, no model."""
import json

import pytest

from orchestrator.adapter import FakeAdapter
from orchestrator.org import broker, sweep, template
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.scheduler import Trial
from qrbase.artifacts import file_hash
from review_teams import host
from review_teams.host.audit import report


def run(engine, tmp_path, name, **kwargs):
    path = tmp_path / name
    with host.installed():
        scheduler = sweep.OrgScheduler(
            Trial(structure="token_team", n=8, rounds=2, seed=1605851573), engine, FakeAdapter(), path,
            template=template.load(name), binding="hard", jobs=2, budget_policy="adaptive",
            shared_runtime=True, token_budget=1_500_000, cached_weight=.1)
        scheduler.adapter = ScriptedOrg(**kwargs)
        scheduler.run()
    return path


def alter(root, kind, mutate):
    path = root / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutate(next(r for r in rows if r["type"] == kind))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def private_records(session, info):
    path = session / "work" / info["file"]
    assert path.resolve().is_relative_to((session / "work").resolve())
    assert file_hash(path) == info["sha256"]
    return json.loads(path.read_text())


def test_committee_replays_actual_ballots_and_coverage(engine, tmp_path, monkeypatch):
    monkeypatch.setattr(broker, "GATE_QUEUE_CAP", 5)

    def ballot(agent, queue):
        votes = ScriptedOrg.default_votes(agent, queue)
        if agent == "committee3":
            votes.pop(queue[2])
        return votes

    root = run(engine, tmp_path, "committee", votes=ballot)
    result = report(root, tmp_path / "out")
    assert result == json.loads((tmp_path / "out/summary.json").read_text())
    assert result["verified"] and result["simulated"] and result["template"] == "committee"
    assert result["management_charged_tokens"] == result["management_raw_tokens"] == 720_000
    assert result["eligible"] == 6
    for folder in (root / "sessions").glob("*-gate-*"):
        brief = json.loads((folder / "brief.json").read_text())
        full = private_records(folder, brief["review_file"])
        assert brief["over_capacity"] == 3 and brief["remaining_ranks"] == [1, 2, 3, 4, 5]
        assert [r["id"] for r in full] == [r["id"] for r in brief["queue"]]
        assert all(r["source"] and r["hypothesis"] for r in full)
        assert all("source" not in r for r in brief["queue"])
    statuses = []
    for folder in (root / "sessions").glob("02-*-research-1"):
        brief = json.loads((folder / "brief.json").read_text())
        assert bool(brief["team"]["best_set"]["factor_ids"]) == bool(brief["reference_folds"])
        row, = private_records(folder, brief["prior_decisions"])
        assert row["id"] in {r["id"] for r in brief["continuation"]["my_factors"]}
        assert bool(row["votes"]) == (row["status"] not in ("overflow", "no_votes"))
        statuses.append(row["status"])
    assert sorted(statuses) == ["approved"] * 3 + ["no_votes"] + ["overflow"] * 3 + ["rejected"]
    for r in result["rounds"]:
        assert (r["queued"], r["overflow"], r["zero_votes"]) == (5, 3, 1)
        assert (r["partial_votes"], r["full_votes"], r["approved_with_two"]) == (1, 3, 2)
        assert r["approved"] == 3 and r["rejected_with_votes"] == 1
        assert (r["evaluation_requests"], r["distinct_evaluation_requests"]) == (3, 1)
    alter(root, "gate_result", lambda e: e["approved"].pop())
    with pytest.raises(ValueError, match="gate results"):
        report(root, tmp_path / "broken")
    assert not (tmp_path / "broken/summary.json").exists()


@pytest.mark.parametrize("amount", [0, 200_000])
def test_cio_charged_to_target_round_even_when_keeping_budgets(engine, tmp_path, amount):
    root = run(engine, tmp_path, "pods", moves={"pod1": -amount, "pod2": amount})
    result = report(root, tmp_path / "out")
    assert result["verified"] and result["simulated"] and result["template"] == "pods"
    first, second = result["rounds"]
    assert first["management_charged_tokens"] == 0
    assert second["management_charged_tokens"] == result["management_charged_tokens"] == 360_000
    assert second["moved"] == amount and second["max_move"] > 0
    session = root / "sessions/01-cio-allocate-1"
    view = json.loads((session / "brief.json").read_text())
    assert view["baseline"] is None and not (session / "work/baseline_factors").exists()
    assert not set(view).intersection({"queue", "library", "ledger", "board", "reference_folds"})
    assert all("max_cut_preserving_sessions" in row for row in view["pods"].values())
    assert all("members" not in row for row in view["pods"].values())
    for folder in (root / "sessions").glob("02-*-research-1"):
        brief = json.loads((folder / "brief.json").read_text())
        assert bool(brief["team"]["best_set"]["factor_ids"]) == bool(brief["reference_folds"])
        assert "prior_decisions" not in brief and brief["baseline"]
    for name, pod in second["pods"].items():
        assert pod["after"] == pod["charged_tokens"] == pod["before"] + pod["moved"]
        assert pod["moved"] == {"pod1": -amount, "pod2": amount}.get(name, 0)
        assert pod["scored"] == pod["distinct"] == 2
    alter(root, "allocation", lambda e: e.update(moved=1))
    with pytest.raises(ValueError, match="CIO allocation"):
        report(root, tmp_path / "broken")


def test_missing_management_brief_and_ledger_mismatch_fail_closed(engine, tmp_path):
    root = run(engine, tmp_path, "committee")
    brief = next((root / "sessions").glob("*-gate-*/brief.json"))
    brief.rename(brief.with_suffix(".hidden"))
    with pytest.raises(ValueError, match="brief.json"):
        report(root, tmp_path / "out")
    brief.with_suffix(".hidden").rename(brief)
    alter(root, "session_ended", lambda e: e["tokens"].update(total_tokens=0))
    with pytest.raises(ValueError, match="seat totals"):
        report(root, tmp_path / "out")
