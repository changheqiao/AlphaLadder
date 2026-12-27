"""The Claude Swarm with the budget stated as there to be used: five prompt lines, nothing else."""
import pytest

from orchestrator import claude_exec, trajectory
from orchestrator.org import adaptive, prompts, sweep
from orchestrator.org.rules import Rules
from swarm_claude import host as claude_swarm
from swarm_use import host


def bound():
    return (sweep.run, sweep.OrgScheduler, sweep.ScriptedOrg, sweep.HIDDEN_IN_CHECKOUT, prompts.prompt,
            trajectory.CODE_DIRS, adaptive.RUNTIME, claude_exec.environment, claude_exec.SESSION_ENV)


def test_only_the_budget_paragraph_differs_and_all_is_restored():
    before, plain = bound(), trajectory.code_identity()["source_sha256"]
    with claude_swarm.installed():
        theirs, parts = adaptive.RUNTIME, bound()
        rules = Rules(sweep.templates.load("swarm"))
        original = prompts.prompt(rules, "r03", "adaptive", True)
    with host.installed():
        assert adaptive.RUNTIME == "swarm-use-" + trajectory.code_identity()["source_sha256"][:16] != theirs
        assert trajectory.CODE_DIRS[-3:] == ("swarm", "swarm_claude", "swarm_use")
        assert {"swarm/host", "swarm_claude/host", "swarm_use/host"} <= set(sweep.HIDDEN_IN_CHECKOUT)
        text = prompts.prompt(rules, "r03", "adaptive", True)
        start = original.index(host.ANCHOR) + len(host.ANCHOR)
        assert text == original[:start] + host.ADDED + original[start:]
        assert original[start] == "\n" and host.ADDED.endswith("budget.\n")      # the same paragraph, then a blank line
        assert max(map(len, host.ADDED.splitlines())) <= max(map(len, original.splitlines()))
        # The run, the scheduler, the scripted seat and the session environment are the Claude Swarm's.
        assert (sweep.run, sweep.OrgScheduler, sweep.ScriptedOrg) == parts[:3] and bound()[7:] == parts[7:]
    assert bound() == before and plain == trajectory.code_identity()["source_sha256"]
    with claude_swarm.installed():
        assert adaptive.RUNTIME == theirs       # the Claude Swarm's identity does not see this package


def test_prompt_change_is_refused_when_the_swarm_wording_moves(monkeypatch):
    monkeypatch.setattr(claude_swarm, "prompt", lambda *_: "Research reminders are binding.\n")
    with pytest.raises(ValueError, match="Swarm prompt changed"):
        host.prompt(None, "r01")
