"""The Claude Swarm with the team budget stated as there to be used. One paragraph of the seat
prompt is five lines longer; everything else is the Claude Swarm's (`swarm_claude`).

Why. In the Opus 5.5 Swarm cell of 2026-12-23 (swarm-opus55-20261223) the starter wrote into
every invitation "Budget is shared: aim ~70k tokens per member this round, then save NOTES.md
and qr-swarm rest", with a team cap of 12M and a session grant of 750k in its own brief. The
members ended their first sessions at 110k to 320k charged and reported what they had used
beyond that figure as an overrun; the cell ended with 4.33M of 12M charged. GPT-6.2-sol's Swarm
ended with 1.47M of 12M. The Swarm's prompt says that funds are shared and carry forward and
that future funding depends on the balance. It does not say that budget left at the end is
worth nothing, or that an invited member is funded by a grant of its own.

The added lines state those two facts and one rule for resting. They are the treatment of this
cell: its spending and its score are to be read against the Claude Swarm's, not as a property
of the Swarm design alone.
"""
from contextlib import contextmanager

from orchestrator import trajectory
from orchestrator.org import adaptive, prompts, sweep
from swarm_claude import host as claude_swarm

ANCHOR = "current and read it on resumption. Research reminders are advisory.\n"
ADDED = """The team budget is for this task alone. What is left when the last round ends is lost, and
saving it earns nothing: the team is judged only by the score of its final set. The token_budget
in your brief is your own grant for this session. Members you invite receive grants of their
own from the team budget, not a share of yours. Rest when you have no test left that could
improve the final set, not to save budget.
"""


def prompt(rules, agent, budget_policy="fixed", shared_runtime=False):
    text = claude_swarm.prompt(rules, agent, budget_policy, shared_runtime)
    if text.count(ANCHOR) != 1:
        raise ValueError("The Swarm prompt changed; review where the budget statement goes")
    return text.replace(ANCHOR, ANCHOR + ADDED)


@contextmanager
def installed():
    """One sweep owns this interpreter. Every binding is restored on exit."""
    with claude_swarm.installed():
        bindings = (
            (prompts, "prompt", prompt),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "swarm_use/host")),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "swarm_use")),
            (adaptive, "RUNTIME", None),
        )
        saved = [(obj, name, getattr(obj, name)) for obj, name, _ in bindings]
        try:
            for obj, name, value in bindings:
                setattr(obj, name, value)
            adaptive.RUNTIME = "swarm-use-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            for obj, name, value in reversed(saved):
                setattr(obj, name, value)
