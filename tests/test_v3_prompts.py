"""Check role boundaries and parse V3's file examples with the real client and stage books."""
from dataclasses import replace
from importlib.resources import files
import json
import re

import pytest

from functional_v3.host.prompts import prompt, support_prompt
from orchestrator import tools
from orchestrator.ledger import FAMILIES
from orchestrator.org import template
from orchestrator.org.broker import DirectiveBook, GateBook, Pipeline
from orchestrator.org.rules import Rules


@pytest.fixture
def rules():
    spec = template.load("functional")
    return Rules(replace(spec, knob={**spec.knob, "developer_tools": True}))


@pytest.mark.parametrize("agent,commands", [
    ("lead1", {"direct"}),
    ("r01", {"context", "handover", "python", "research"}),
    ("r03", {"context", "handover", "python", "research", "quick", "submit", "wait"}),
    ("r05", {"context", "handover", "python", "research", "evaluate", "wait"}),
    ("r07", {"context", "vote", "python", "research", "evaluate", "wait"}),
    ("support", set()),
])
def test_role_gets_only_its_workflow(rules, agent, commands):
    text = support_prompt() if agent == "support" else prompt(rules, agent)
    assert set(re.findall(r"\bqr-([a-z]+)", text)) == commands | {"toolbox", "budget"}
    rule = (files("orchestrator") / "prompts" / "org_data_rule.md").read_text().strip()
    assert text.count(rule) == 1
    assert len(text) < 4800
    assert "qr_foreground.run" in text
    assert ("--source" in text) == (agent in {"r05", "r07"})
    if agent in rules.workers:
        assert all(key in text for key in ("org.directive", "research_tools.suggested", "agent_remaining_tokens",
                                          "research_checkpoint", "org.toolbox.can_pause", "NOTES.md", "TASK.md"))
        assert ("--wait-for 600" in text and "--timeout 600" in text) == ("wait" in commands)
    if agent == "support":
        assert "synthetic inputs only" in text
        assert "qr-toolbox publish" in text
        assert not any(word in text for word in ("org.inbox", "TASK.md", "org.directive", "NOTES.md"))
    else:
        assert "qr-toolbox publish" not in text


def test_feedback_reaches_the_correct_roles(rules):
    for seat in rules.stage_seats("idea"):
        text = prompt(rules, seat)
        assert all(field in text for field in (*FAMILIES, "idea_slots_remaining", "feedback_refs",
                                               "org.my_ideas", "qr-context ITEM_ID"))
        assert "Do not build tools" in text
    for seat in rules.stage_seats("validation"):
        text = prompt(rules, seat)
        assert "reason goes back to the proposer" in text
        assert "decisive measured evidence" in text and "next-round" in text


def test_json_examples_match_real_cli_and_stage_schemas(rules, tmp_path):
    def example(agent):
        text = prompt(rules, agent)
        command = re.search(r"qr-(direct|handover|vote) FILE", text).group(1)
        path = tmp_path / f"{agent}.json"
        path.write_text(next(line for line in text.splitlines() if line.startswith('{"')))
        data = tools.run_tool([command, str(path)], lambda action, body: body)
        assert data == json.loads(path.read_text())
        return data

    direct = example("lead1")
    weights = direct.pop("stage_weights")
    assert weights == dict.fromkeys(rules.stages, 1)
    assert direct.pop("tool_budget") == 0
    book = DirectiveBook(rules.workers)
    book.issue("lead1", "lead", 1, direct, True)
    assert "r01" not in book.delivery("lead1", 1, rules.workers)["pending_seats"]

    pipe = Pipeline(rules, rolling=True)
    for seat, key in (("r01", "ideas"), ("r03", "stopped"), ("r05", "results")):
        pipe.open_step(rules.stage(seat), lambda _: 0)
        if key == "stopped":
            pipe.items["ITEM_ID"] = {"round": 1}
            pipe.inbox[seat] = [{"kind": "idea", "id": "ITEM_ID"}]
        if key == "results":
            pipe.inbox[seat] = [{"kind": "factor", "id": "FACTOR_ID"}]
        assert pipe.check(seat, key, example(seat)[key], 1)

    gate = GateBook(["r07"], "votes", 1)
    gate.queue(1, [{"status": "accepted", "id": "FACTOR_ID"}])
    assert gate.vote("r07", 1, example("r07"))["FACTOR_ID"]["vote"] == "approve"


def test_v3_requires_rolling_developer_tools(rules):
    with pytest.raises(ValueError):
        prompt(Rules(template.load("functional")), "r01")
    with pytest.raises(ValueError):
        prompt(rules, "r01", budget_policy="fixed")
    with pytest.raises(ValueError):
        prompt(rules, "r01", shared_runtime=False)
