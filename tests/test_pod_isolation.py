"""Synthetic pod views and CIO hints against the native broker's decisions."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from orchestrator.adapter import SessionResult
from orchestrator.org import template
from orchestrator.org.broker import OrgRefusal
from orchestrator.org.rules import Rules
from orchestrator.scheduler import CONTINUE_MIN_TOKENS
from review_teams.host import pods
from tests.test_rolling_broker import session


@pytest.fixture
def broker(tmp_path, engine):
    rules = Rules(template.load("pods"))
    b = pods.PodBroker(tmp_path / "pods", engine, structure="token_team", researchers=rules.workers,
                       visibility="shared_ledger", rules=rules, binding="hard", budget_policy="adaptive",
                       workers=1)
    try:
        yield b
    finally:
        b.close()


def populate(b):
    def add(key, score, *authors):
        rows = [dict(agent=agent, id=key, name=f"name-{agent}", why=f"reason-{agent}",
                     round=1, builds_on=[parent] if parent else []) for agent, parent in authors]
        b.library[key] = dict(rows[0], submissions=rows, max_abs_corr=.9, pnl_bps=score, se_bps=.1, ic=.01)
        b.sources[key] = f"source-{key}"

    add("private1", 3, ("r02", None))
    add("private2", 4, ("r04", None))
    add("same", 1, ("r01", "private1"), ("r03", "private2"), ("r04", None))
    b.round = 1


def test_same_id_preserves_only_the_local_hypothesis_and_refs(broker):
    b = broker
    populate(b)
    original = deepcopy(b.library)
    b.open_round(2)
    for agent, visible, foreign, author in (("r02", "private1", "private2", "r01"),
                                            ("r03", "private2", "private1", "r03")):
        with session(b, agent) as token:
            items = b.call(token, "library", {})["factors"]
            pushed = b.team_view(agent)["factors"]
            assert items == pushed
            assert {e["id"] for e in items} == {visible, "same"}
            assert foreign not in json.dumps(items)
            shared = next(e for e in items if e["id"] == "same")
            assert shared["builds_on"] == [visible]
            assert shared["name"] == f"name-{author}" and shared["why"] == f"reason-{author}"
            assert shared["by"] == ("you" if author == agent else "teammate")
            assert shared["max_abs_corr"] is None
            assert {row["agent"] for row in b.scope_library(agent)["same"]["submissions"]} <= (
                b.rules.authors(agent, "library"))
            with pytest.raises(OrgRefusal, match="read.library"):
                b.call(token, "library", {"scope": "team"})
    assert b.team_view("r07")["factors"] == []
    assert b.own_submissions("r04")[-1]["name"] == "name-r04"
    assert b._prior("r03")[-1][1] == "name-r03"
    assert b.eligible() == original


def test_duplicate_source_nominations_only_affect_their_own_pod(broker, monkeypatch):
    b = broker
    populate(b)
    b.nominations["r02"] = ["same"]
    # A one-slot pool distinguishes the priority of a nomination from single-factor rank.
    engine = SimpleNamespace(values=lambda code: np.array([[1, 0, 2]]),
                             evaluate=lambda sources: {"pnl_bps": 1, "se_bps": .1})
    monkeypatch.setattr(b.compute, "evaluate_many", lambda sets: [engine.evaluate(s) for s in sets])
    team = SimpleNamespace(rules=b.rules, evaluator=engine, pool_cap=1)
    pods.open_round(team, b, 2)
    assert b.bases["pod1"]["factor_ids"] == ["same"]
    assert b.bases["pod2"]["factor_ids"] == ["private2"]
    assert not b.bases["pod3"]["factor_ids"] and not b.bases["pod4"]["factor_ids"]
    assert b.nominations == {"r02": ["same"]} and set(b.eligible()) == {"same", "private1", "private2"}


@pytest.mark.parametrize("first,second", [
    (250_000, 800_000), (800_000, 250_000), (513_425, 433_117), (411_113, 599_998), (504_200, 504_200)])
def test_advisory_limit_matches_native_rounding_exactly(broker, first, second):
    b = broker
    base = {"r01": first, "r02": second}
    b.plan_allocation(2, {"pod1": dict(round_budget=sum(base.values()), members=list(base))}, sum(base.values()))
    brief = b.manager_brief("cio", "allocate")
    pods.add_limits(brief, b.rules, base)
    limit = brief["pods"]["pod1"]["max_cut_preserving_sessions"]
    for cut in (limit, limit + 1):
        b.moves[2] = {"pod1": -cut}
        moves = b.seat_moves(2, base)
        assert sum(moves.values()) == -cut
        assert (min(base[a] + moves[a] for a in base) >= CONTINUE_MIN_TOKENS) == (cut == limit)


def test_guidance_is_advisory_and_a_no_change_decision_counts(broker):
    b = broker
    groups = {pod: dict(members=b.rules.members(pod), round_budget=1_500_000) for pod in b.rules.groups("pod")}
    b.plan_allocation(2, groups, 315_000)
    brief = b.manager_brief("cio", "allocate")
    pods.add_limits(brief, b.rules, dict.fromkeys(b.rules.workers, 750_000))
    assert all(row["max_cut_preserving_sessions"] == 315_000 for row in brief["pods"].values())
    assert not any(a in json.dumps(brief) for a in b.rules.workers)
    assert all("max_cut_preserving_sessions" not in group for group in groups.values())
    assert pods._cut_limit(240_000, 800_000, 100_000) is None
    text = pods.guidance(b.rules, "cio")
    assert "qr-allocate" in text and '{"moves": {}}' in text
    assert pods.guidance(b.rules, "r01") == pods.guidance(Rules(template.load("committee")), "committee1") == ""
    token = b.open_session("cio", "allocate", None)
    try:
        with pytest.raises(ValueError, match="at most"):
            b.call(token, "allocate", {"moves": {"pod1": -315_001, "pod2": 315_001}})
        assert b.call(token, "allocate", {"moves": {}})["accepted"]
        assert b.moves == {2: {}}
    finally:
        b.close_session(token, SessionResult(b.directory / "transcript"))
