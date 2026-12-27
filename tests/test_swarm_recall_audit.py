"""Free paired Swarm traces with a productive invitation followed by idle recalls."""
import json
from shutil import copytree

import pytest

from orchestrator.adapter import FakeAdapter
from orchestrator.events import read_events
from orchestrator.scheduler import Trial
from qrbase.artifacts import write_json
from swarm.host import design
from swarm.host.audit import read, report as original_report
from swarm.host.team import ScriptedSwarm
from swarm_recall.host import installed
from swarm_recall.host.audit import report
from swarm_recall.host.team import RecallScheduler


class ScriptedReorganization(ScriptedSwarm):
    def _worker(self, session, tool):
        view = session.brief["swarm"]
        turn = self.counts[session.agent, session.phase, session.round]
        if session.round == 1 and session.agent == "r01" and turn == 1:
            for i in range(2, 9):
                tool("swarm", "spawn", f"Explore independently, r{i:02}.")
            self._submit(session, tool, "first", 1011)
        if view.get("recall", {}).get("cycle") == 1:
            tool("swarm", "send", "all", "Review the evidence.")
            tool("swarm", "send", "r02", "Try a new factor.")
        if session.round == 1 and session.agent == "r02" and turn == 2:
            self._submit(session, tool, "second", 2012)
        tool("swarm", "rest")
        return {}


@pytest.fixture(scope="module")
def scripted(engine, tmp_path_factory):
    trial = tmp_path_factory.mktemp("recall") / "trial"
    with installed():
        scheduler = RecallScheduler(
            Trial(structure="token_team", n=8, rounds=2, division="open", seed=1605851573),
            engine, FakeAdapter(), trial, template=design(), binding="hard", jobs=3,
            budget_policy="adaptive", shared_runtime=True, token_budget=1_500_000, cached_weight=.1)
        scheduler.adapter = ScriptedReorganization(early=True)
        scheduler.run()
    return trial


def test_replay_only_counts_activity_until_next_recall_or_window(scripted, tmp_path):
    original = original_report(scripted, tmp_path / "original")
    result = report(scripted, tmp_path / "audit")
    assert result["verified"] and result["simulated"]
    assert all(result[k] == v for k, v in original.items())
    assert result == read(tmp_path / "audit/summary.json")
    records = read(tmp_path / "audit/recalls.json")
    assert result["recall_count"] == len(records) == 5
    assert [(r["round"], r["cycle"], r["idle_cycles"]) for r in records] == [
        (1, 1, 0), (1, 2, 0), (1, 3, 1), (2, 1, 0), (2, 2, 1)]
    first = records[0]
    assert first["team_remaining"] == 11_600_000 and first["window_remaining"] == 5_600_000
    assert first["settled"] == 400_000 and first["target"] == 750_000
    assert first["submit"] == 1 and records[1]["submit"] == 2
    work = first["activity"]
    assert work["submit"] == 1 and work["agents"] == ["r01", "r02"]
    assert work["root_broadcasts"] == [1] and work["root_direct"] == [2]
    assert work["peer_wakes"] == [dict(sender="r01", recipient="r02", message_id=2)]
    assert records[1]["activity"]["agents"] == ["r01"]
    assert result["post_recall_charged_tokens"] == 7 * 50_000
    assert records[3]["team_remaining"] == records[3]["window_remaining"]


@pytest.mark.parametrize(("kind", "field", "value"), [
    ("swarm_recall", "agent", "r02"),
    ("swarm_recall", "cycle", 2),
    ("swarm_recall", "team_remaining", 12_000_000),
    ("swarm_recall", "window_remaining", 11_600_000),
    ("swarm_recall", "resting", ["r01"]),
    ("swarm_recall", "target", 249_999),
    ("swarm_recall", "submit", 0),
    ("swarm_recall", "idle_cycles", 1),
    ("swarm_rest", "type", "other"),
    ("swarm_wake", "agent", "r03"),
    ("swarm_grant", "reserve", 0),
])
def test_tampering_does_not_publish_a_passing_summary(scripted, tmp_path, kind, field, value):
    trial = copytree(scripted, tmp_path / "trial")
    log = trial / "events.jsonl"
    events = list(read_events(log))
    next(e for e in events if e["type"] == kind)[field] = value
    log.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError):
        report(trial, tmp_path / "out")
    assert not (tmp_path / "out/summary.json").exists()


def test_tampering_with_both_brief_and_prompt_still_fails(scripted, tmp_path):
    trial = copytree(scripted, tmp_path / "trial")
    log = list(read_events(trial / "events.jsonl"))
    recall = next(e for e in log if e["type"] == "swarm_recall")
    label = next(e["session"] for e in log if e["type"] == "session_started" and e["seq"] > recall["seq"])
    folder = trial / "sessions" / label
    brief = read(folder / "brief.json")
    brief["swarm"]["recall"]["instruction"] = "Rest again."
    write_json(folder / "brief.json", brief)
    prompt = folder / "prompt.txt"
    prompt.write_text(prompt.read_text().rsplit("\n\n", 1)[0] + "\n\n" + json.dumps(brief))
    with pytest.raises(ValueError, match="delivered brief"):
        report(trial, tmp_path / "out")
    assert not (tmp_path / "out/summary.json").exists()
