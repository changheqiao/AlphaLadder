"""The soft and the verified level: the charter on the Swarm program, with Claude seats.

`charter.host.installed(level)` binds the organization: the nine seats, the charter in place of
one paragraph of the prompt, its record after the cell and, at the verified level, the check in
the broker. This module puts the Claude Swarm's seat under it and changes nothing of the charter.
The prompt is the Claude Swarm's with the charter in place of the same paragraph; the time
limits close the first paragraph of "Research and funds", outside the charter.
"""
from contextlib import contextmanager
from functools import partial

from charter import host as charter
from charter import rules
from charter.host.team import rehearsal_class
from orchestrator.org import prompts, sweep
from swarm_claude import client, host as claude
from . import bound, clocked, limits, timed

ANCHOR = "current and read it on resumption. Research reminders are advisory.\n"
PROBE = ("qr-swarm peers", "/swarm_peers")      # a seat command of this cell and the broker action it reaches
tools = client.install


def run(args):
    limits(args)
    return claude.run(args)


@contextmanager
def installed(level, token_budget=rules.SEAT):
    """One sweep owns this interpreter. Every binding is restored on exit."""
    with charter.installed(level, token_budget):
        with bound(f"pods-{level}-claude",
                   (sweep, "run", partial(charter.run, run, token_budget)),
                   (sweep, "OrgScheduler", timed(claude.ClaudeSwarmScheduler)),
                   (sweep, "ScriptedOrg", rehearsal_class(claude.ScriptedClaudeSwarm)),
                   (prompts, "prompt", partial(charter.prompt, clocked(claude.prompt, ANCHOR), level))):
            yield
