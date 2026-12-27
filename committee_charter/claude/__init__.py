"""Claude seats for the committee charter, at the soft and the verified level.

`committee_charter.host.installed(level)` binds the organization: the eleven seats, the charter
in place of one paragraph of the prompt, its record after the cell and, at the verified level,
the check in the broker. This module puts the Claude Swarm's seat under it, as `pods_claude` does
for the pods charter, and changes nothing of the charter: the HTTP clients for qr-swarm and
qr-research, the sentence on the foreground shell, the shell limit and the temp root
(`swarm_claude`), the sentence on the run's two time limits, and the settling of a session
that runs out of time before a scoring call (`pods_claude.host`). The last matters more here
than in the pods cells: a committee member makes no scoring call at all.
"""
from contextlib import contextmanager
from functools import partial

from committee_charter import host as charter
from committee_charter import rules
from committee_charter.host.team import rehearsal_class
from orchestrator.org import prompts, sweep
from pods_claude.host import bound, clocked, limits, timed
from swarm_claude import client, host as claude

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
        with bound(f"committee-{level}-claude",
                   (sweep, "run", partial(charter.run, run, token_budget)),
                   (sweep, "OrgScheduler", timed(claude.ClaudeSwarmScheduler)),
                   (sweep, "ScriptedOrg", rehearsal_class(claude.ScriptedClaudeSwarm)),
                   (prompts, "prompt", partial(charter.prompt, clocked(claude.prompt, ANCHOR), level))):
            yield
