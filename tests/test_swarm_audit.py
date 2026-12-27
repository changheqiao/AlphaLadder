"""Free fixtures for the membership, delivery and shared-budget replay."""
from collections import Counter
import json
import math

import pytest

from orchestrator.adapter import FakeAdapter
from orchestrator.events import Events, read_events
from orchestrator.org.rules import Rules
from orchestrator.scheduler import Trial
from orchestrator.token_sweep import reserve
from qrbase.artifacts import write_json
from swarm.host import design, installed
from swarm.host.audit import report
from swarm.host.team import ScriptedSwarm, SwarmScheduler


def test_scripted_swarm_replays_against_native_receipts(engine, tmp_path):
    root = tmp_path / "swarm"
    profile = design()
    with installed():
        scheduler = SwarmScheduler(
            Trial(structure="token_team", n=profile.workers, rounds=2, division="open", seed=1605851573),
            engine, FakeAdapter(), root, template=profile, binding="hard", jobs=3, budget_policy="adaptive",
            shared_runtime=True, token_budget=1_500_000, cached_weight=.1)
        scheduler.adapter = ScriptedSwarm()
        scheduler.run()
    result = report(root, tmp_path / "out")
    assert result["verified"] and result["simulated"]
    assert result["spawned"] == result["max_depth"] == profile.workers - 1
    assert 0 < result["peak_active"] <= 3
    assert result["returned"] <= result["addressed"]
    assert result["charged_tokens"] + result["remaining"] == result["team_token_budget"]
    assert [r["factor_id"] for r in result["selected"]] == json.loads((root / "summary.json").read_text())["final_set"]


def receipts(tmp_path, *, missing=None, messages=True, zero=False):
    """A chain of invitations, two overlapping sessions and one late reply."""
    root = tmp_path / "trial"
    root.mkdir()
    log = Events(root).log
    rules = Rules(design())
    members = list(rules.workers)
    cap = 12_000_000
    meta = dict(adapter="ScriptedSwarm", n=len(members), division="open", rounds=2, cached_input_weight=.1,
                org=dict(template=rules.template.as_dict(), binding="hard", team_token_budget=cap,
                         seats={a: {"role": "researcher"} for a in members}))
    write_json(root / "trial.json", meta)
    log("trial_started", **meta)
    serial = spent = held = 0
    quantum, cushion = cap // (2 * len(members)), math.ceil(reserve(.1))
    costs = {a: [0, 0] for a in members}
    counts = Counter()
    cost = 0 if zero else 80_000
    active = {}

    def start(i):
        nonlocal held, serial
        serial += 1
        a, label = members[i], f"s{serial}"
        held += quantum + cushion
        log("swarm_grant", round=n, agent=a, grant_id=serial, hard=quantum + cushion, target=quantum,
            reserve=cushion, unreserved=cap - spent - held)
        active[a] = dict(round=n, agent=a, session=label, phase="research"), serial
        log("session_started", **active[a][0], token_budget=quantum)
        brief = dict(session_token_budget=quantum, direction=None,
                     swarm=dict(agent=a, parent=members[i - 1] if i else None,
                                invitation=f"Invite {a}" if i else None, messages=[]))
        folder = root / "sessions" / label
        write_json(folder / "brief.json", brief)
        (folder / "prompt.txt").write_text("Research\n\n" + json.dumps(brief))

    def end(i):
        nonlocal spent, held
        a = members[i]
        actor, key = active.pop(a)
        log("session_ended", **actor, status="ok", tokens=dict(total_tokens=3 * cost, charged_tokens=cost))
        spent += cost
        held -= quantum + cushion
        counts[a] += 1
        costs[a][n - 1] += cost
        log("swarm_settle", round=n, agent=a, grant_id=key, charged=cost, returned=quantum + cushion - cost,
            unreserved=cap - spent - held)

    for n in (1, 2):
        log("round_opened", round=n)
        if n == 1:
            log("swarm_start", round=n, agent="r01", capacity=len(members), team_cap=cap)
        log("swarm_window", round=n, opening=spent, limit=cap // 2 if n == 1 else cap, quantum=quantum)
        if n == 1:
            start(0)
            log("submit", agent="r01", round=n, job="j1", factor_id="f")
            for i, a in enumerate(members[1:], 1):
                if a != members[-1] or missing != "spawn":
                    log("swarm_spawn", agent=members[i - 1], round=n, child=a, invitation=f"Invite {a}")
                if a == members[-1] and missing:
                    break
                start(i)
                if messages and i == 2:
                    log("swarm_message", agent=a, round=n, recipients=["r01"], message_id=1,
                        broadcast=False, text="Question")
                end(i - 1)
            end(len(members) - (2 if missing else 1))
            log("submission_scored", agent="r01", round=n, job="j1", status="scored", factor_id="f")
        else:
            start(0)
            if messages:
                log("swarm_read", agent="r01", round=n, message_ids=[1])
                log("swarm_message", agent="r01", round=n,
                    recipients=members[1:-1] if missing == "spawn" else members[1:],
                    message_id=2, broadcast=True, text="Reply")
            end(0)
        log("round_closed", round=n)
    log("swarm_close", round=2, charged=spent, remaining=cap - spent)
    ledger = {}
    for agent in members:
        allowance = cap - spent if agent == "r01" else 0
        used = sum(costs[agent])
        tokens = dict(sessions=counts[agent], total_tokens=used * 3, charged_tokens=used)
        status = "ok" if counts[agent] else "idle"
        ledger[agent] = dict(tokens=tokens, status=status, round_charged_tokens=costs[agent],
                             unspent_charged_tokens=allowance)
        log("agent_done", **tokens, agent=agent, status=status, round_charged_tokens=costs[agent],
            token_budget=allowance + used)
    log("trial_finished")
    write_json(root / "agent_ledger.json", ledger)
    write_json(root / "summary.json", dict(**meta, total_tokens=3 * spent, charged_tokens=spent, agents=ledger,
                                          final_set=["f"], selection=dict(rule="team_union",
                                          team_pool=dict(accepted=1, factor_ids=["f"]))))
    return root


def test_recursive_spawn_and_cross_branch_communication(tmp_path):
    root = receipts(tmp_path)
    out = tmp_path / "out"
    result = report(root, out)
    n = result["capacity"]
    assert result == json.loads((out / "summary.json").read_text())
    assert result["simulated"] and result["verified"]
    assert result["peak_active"] == 2
    assert result["spawned"] == result["max_depth"] == result["spawners"] == n - 1
    assert result["charged_tokens"] == (n + 1) * 80_000
    assert result["by_agent"]["r01"]["selected"] == 1
    assert result["by_round"]["2"]["charged_tokens"] == 80_000
    assert result["non_parent_direct_edges"] == result["direct_edges"] == result["returned"] == 1
    assert result["messages"] == 2 and result["addressed"] == n and result["broadcasts"] == 1
    graph = json.loads((out / "network.json").read_text())
    assert graph["messages"][0]["returned_at"].keys() == {"r01"}
    assert "text" not in graph["messages"][0] and "invitation" not in graph["spawns"][0]


def test_optional_communication_and_free_scripted_sessions(tmp_path):
    root = receipts(tmp_path, messages=False, zero=True)
    result = report(root, tmp_path / "out")
    assert result["verified"] and result["charged_tokens"] == result["messages"] == 0
    assert result["remaining"] == 12_000_000


@pytest.mark.parametrize("missing", ["spawn", "session"])
def test_incomplete_team_preserved_not_passed(tmp_path, missing):
    root = receipts(tmp_path, missing=missing)
    result = report(root, tmp_path / "out")
    last = Rules(design()).workers[-1]
    assert not result["verified"] and result["status"] == "incomplete"
    assert result["missing_sessions"] == [last]
    assert result["missing_spawn"] == ([last] if missing == "spawn" else [])


@pytest.mark.parametrize(("kind", "field", "value"), [
    ("swarm_start", "agent", "r02"),
    ("swarm_spawn", "child", "r01"),
    ("swarm_spawn", "agent", "r08"),
    ("swarm_spawn", "invitation", "substituted"),
    ("swarm_grant", "reserve", 0),
    ("swarm_grant", "agent", "r07"),
    ("swarm_window", "limit", 12_000_000),
    ("session_started", "token_budget", 100),
    ("session_ended", "tokens", dict(total_tokens=5, charged_tokens=6)),
    ("swarm_settle", "unreserved", 12_000_000),
    ("swarm_settle", "returned", 1),
    ("swarm_settle", "grant_id", 2),
    ("swarm_message", "recipients", ["r07"]),
    ("swarm_message", "broadcast", True),
    ("swarm_read", "message_ids", [1, 1]),
    ("swarm_read", "message_ids", [2]),
    ("swarm_close", "remaining", 0),
    ("agent_done", "charged_tokens", 0),
    ("submission_scored", "status", "refused"),
    ("trial_finished", "type", "trial_failed"),
])
def test_tampered_receipts_fail_before_publication(tmp_path, kind, field, value):
    root = receipts(tmp_path)
    path = root / "events.jsonl"
    events = list(read_events(path))
    next(e for e in events if e["type"] == kind)[field] = value
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError):
        report(root, tmp_path / "out")
    assert not (tmp_path / "out/summary.json").exists()
