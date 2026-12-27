"""The hard level: the pods template under hard binding, with Claude seats.

`review_teams.host.installed()` binds the organization as Codex's cell of 2026-12-21 had it
(pods-retry-sol-20261221). What differs here, besides the two things in the package's
docstring: the launcher admits `--provider claude`, and qr-research reaches the broker over
loopback HTTP, as in the Claude Swarm. The prompt needs no change of wording for a Claude seat:
its one mention of Codex already says "Elsewhere use the foreground shell".
"""
from contextlib import contextmanager
from pathlib import Path
import shlex
import sys

from orchestrator.org import prompts, sweep
from research_runtime import host as support
from review_teams import host as review_teams
from review_teams.host.team import TeamScheduler
from . import bound, clocked, limits, timed

ANCHOR = "task end the worker's round. Only try useful checks. Repeated calls do not restore the allowance.\n"
PROBE = ("qr-research checkpoint inconclusive continue", "/research_checkpoint")
NEEDS = "--templates pods --bindings hard --provider claude --budget-policy adaptive --order as_listed --rounds 2"


def tools(directory):
    """qr-research for a Claude seat, in place of the pipe-only launcher."""
    project = shlex.quote(str(Path(__file__).resolve().parents[2]))
    launcher = Path(directory) / "qr-research"
    launcher.write_text(f'#!/bin/sh\nPYTHONPATH={project} exec {shlex.quote(sys.executable)} -B -P '
                        f'-m swarm_claude.client research "$@"\n')
    launcher.chmod(0o700)


def run(args):
    if (args.templates != ["pods"] or args.bindings != ["hard"] or args.provider != "claude"
            or args.budget_policy != "adaptive" or args.order != "as_listed" or args.rounds != 2):
        raise ValueError(f"Use {NEEDS}")
    limits(args)
    args.shared_runtime = True
    return support.BASE_RUN(args)


class ClaudeTeamScheduler(TeamScheduler):
    def _make_broker(self):
        broker = super()._make_broker()
        if self.tools_dir:
            tools(self.tools_dir)
        return broker


@contextmanager
def installed():
    """One sweep owns this interpreter. Every binding is restored on exit."""
    with review_teams.installed():
        with bound("pods-hard-claude",
                   (sweep, "run", run),
                   (sweep, "OrgScheduler", timed(ClaudeTeamScheduler)),
                   (prompts, "prompt", clocked(prompts.prompt, ANCHOR))):
            yield
