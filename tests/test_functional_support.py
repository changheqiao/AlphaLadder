from dataclasses import replace
import json

import pytest

from analysis.org_tool_behavior import report
from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.events import read_events
from orchestrator.org import checker, prompts, sweep, template
from orchestrator.org.broker import OrgBroker
from orchestrator.org.rules import Rules
from orchestrator.org.scheduler import OrgScheduler
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.scheduler import Trial


def enabled():
    t = template.load("functional")
    return replace(t, knob={**t.knob, "developer_tools": True})


def test_direct_development_path_still_protects_sibling_packs(tmp_path):
    store = tmp_path / "dev"
    store.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(store)
    for name in ["qr-reading", "qr-reading-v2"]:
        (tmp_path / name).mkdir()
    assert sweep.reading_paths("fixture") == ()
    for path in (tmp_path, store, alias):
        assert set(sweep.reading_paths(path)) == {tmp_path/"qr-reading", tmp_path/"qr-reading-v2"}


def test_opt_in():
    on = enabled()
    off = template.load("functional")
    assert "qr-toolbox" not in prompts.prompt(Rules(off), "r01", "rolling")
    assert sweep.prompt_sha256(Rules(on), "rolling") != sweep.prompt_sha256(Rules(off), "rolling")
    assert "tool_budget" in prompts.prompt(Rules(on), "lead1", "rolling")
    assert "qr-toolbox request" in prompts.prompt(Rules(on), "r05", "rolling")
    assert "qr-toolbox claim" in prompts.support_prompt()
    for mode, binding in [("fixed", "hard"), ("rolling","soft")]:
        with pytest.raises(ValueError, match="rolling Functional hard"):
            OrgScheduler(Trial(structure="token_team", n=8, rounds=2), None, FakeAdapter(), "unused",
                         template=on, binding=binding, budget_policy=mode, token_budget=1_500_000)


def test_restricted_developer_channel(engine, tmp_path):
    rules = Rules(enabled())
    broker = OrgBroker(tmp_path / "org", engine, structure="token_team", researchers=rules.workers,
                       visibility="shared_ledger", rules=rules, budget_policy="rolling", binding="hard")
    try:
        token = broker.open_session("lead1", "direct", None)
        broker.tool_maximum = 100_000
        for bad in (True, -1, 100_001, 25.5):
            with pytest.raises(ValueError):
                broker.call(token,"direct",dict(all="direction",tool_budget=bad))
        broker.call(token,"direct",dict(all="direction",tool_budget=100_000))
        assert broker.tool_budget == 100_000
        broker.close_session(token, SessionResult(tmp_path / "t"))
        broker.open_round(1)
        token = broker.open_session("r01","research",None)
        broker.call(token,"toolbox",dict(op="request",name="size",text="Check text length"))
        with pytest.raises(ValueError,match="assigned developer"):
            broker.call(token,"toolbox",dict(op="claim",name="size"))
        broker.close_session(token, SessionResult(tmp_path / "t"))
        broker.support_agent = "r03"
        with pytest.raises(RuntimeError):
            broker.open_session("r04","support",None)
        token = broker.open_session("r03","support",None)
        for action in ("submit","quick","evaluate","handover","direct","library","board","vote"):
            with pytest.raises(ValueError, match="only permits"):
                broker.call(token,action,{})
        broker.call(token,"toolbox",dict(op="claim",name="size"))
        broker.close_session(token,SessionResult(tmp_path / "t"))
        assert broker.toolbox.brief("r01")["pending"][0]["claimed_by"] is None
    finally:
        broker.close()


def test_two_requests_one_support_then_research(engine, tmp_path):
    path = tmp_path/"team"
    s = OrgScheduler(Trial(structure="token_team", n=8, rounds=2),engine,FakeAdapter(),path,
                     template=enabled(), binding="hard", budget_policy="rolling",jobs=2,
                     token_budget=1_500_000, cached_weight=0.1)
    s.adapter = ScriptedOrg(early=True, ideas=1)
    s.run()
    ev = list(read_events(path/"events.jsonl"))
    assert not checker.check(path)["problems"]
    tools = report(path,path/"behavior/tools")
    assert tools["status"]=="verified" and tools["requests"]==2 and tools["published_tools"]==1
    assert tools["support_sessions"]==1 and tools["support_charged_tokens"]==50_000
    assert tools["cross_seat_pairs"] >= 2
    assert len([e for e in ev if e["type"]=="rolling_grant" and e.get("resumed")]) == 1
    assert sum(sum(e["charged"].values()) for e in ev if e["type"]=="rolling_settle")==sum(
        e["tokens"]["charged_tokens"] for e in ev if e["type"]=="session_ended")
    notes={}
    assert sweep.behavior_result(path,notes)["behavior_status"]!="incomplete",notes
    assert json.loads((path/"behavior/tools/summary.json").read_text())["published_tools"] == 1
