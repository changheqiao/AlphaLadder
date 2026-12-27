"""Claude seats for the pods team at its three levels, each bound for one sweep process.

    soft, verified   the charter on the Swarm program (`charter`), with the Claude Swarm's seat
                     (`swarm_claude`): its HTTP clients for qr-swarm and qr-research, its sentence
                     on the foreground shell, its shell limit and its temp root.
    hard             the pods template under hard binding on the research runtime
                     (`review_teams`), the cell Codex ran on 2026-12-21, with the same seat.

Two things these cells have that the cells with Codex seats do not. Both are the same at all
three levels, so the levels differ among themselves only as they do with Codex seats.

- One sentence of the prompt states the run's two time limits (`CLOCK`). A Codex session ends
  when its tokens are used. A Claude session uses fewer tokens a minute and reaches the session
  clock first, and its CLI stops a background shell command after a quarter of an hour unless
  the call names a longer limit. No seat had been told either. In the second Opus Swarm cell
  (swarm-opus55-use-20261223) members waited 82% to 88% of their hour on their own data
  scripts, and one script was stopped at fifteen minutes and started again.
- A research session that runs out of time before its first scoring call is settled as a
  session cut short (`timed`), and the events say so (`timeout_without_scoring`). Both programs
  otherwise take it for a failed session, and one failed session ends the cell: that Swarm cell
  ended so, with 5.6M of 12M unspent. The programs still count it as a session without new
  scoring work, and two of those in a row end the member's round.

Not carried over from Codex's seat, as in `swarm_claude`: the research_checkpoint reminder in a
command's result, the report of helper names at interpreter exit, and Codex's seat guard. The
sweep's review between cells is Codex's too; the launcher's checks stand in for it.
"""
from contextlib import contextmanager
from dataclasses import replace

from orchestrator import claude_exec, trajectory
from orchestrator.org import adaptive, sweep
from orchestrator.scheduler import TIMEOUT_WITH_WORK, charged_tokens
from swarm_claude import host as claude

SESSION_MINUTES = 60        # the sweep's --session-timeout, which the launcher leaves at its default
CLOCK = f"""A session ends after {SESSION_MINUTES} minutes whether or not its tokens are used up; tokens it did not
use are not lost. A shell command started in the background is stopped after {claude.SHELL_SECONDS // 60} minutes
unless it is given a longer time limit.
"""
HIDDEN = ("swarm_claude/host", "pods_claude", "charter")


def clocked(base, anchor):
    """The prompt `base` gives, with CLOCK closing the paragraph that ends in `anchor`."""
    def prompt(rules, agent, budget_policy="fixed", shared_runtime=False):
        text = base(rules, agent, budget_policy, shared_runtime)
        if text.count(anchor) != 1:
            raise ValueError("The prompt changed; review where the time limits go")
        return text.replace(anchor, anchor + CLOCK)
    return prompt


def limits(args):
    """The limits CLOCK states are the run's."""
    if args.session_timeout != SESSION_MINUTES * 60:
        raise ValueError(f"The prompt states a session of {SESSION_MINUTES} minutes: leave --session-timeout "
                         f"at {SESSION_MINUTES * 60}")


def timed(base):
    class Timed(base):
        """A research session that ran out of time is a session cut short, whether or not it
        had reached a scoring call. The scheduler underneath does that only for one that had."""

        def _session(self, broker, endpoint, phase, agent, *args, **kwargs):
            result = super()._session(broker, endpoint, phase, agent, *args, **kwargs)
            if (phase == "research" and result.status == "timeout" and result.tokens
                    and not broker.activity_in_last_session(agent)):
                broker.log("timeout_without_scoring", agent=agent, round=broker.round,
                           charged=charged_tokens(result.tokens))
                result = replace(result, status=TIMEOUT_WITH_WORK)
            return result

    Timed.__name__ = Timed.__qualname__ = f"Timed{base.__name__}"
    return Timed


@contextmanager
def bound(name, *bindings):
    """Inside the profile underneath: these bindings and the Claude seat's, the runtime named
    after the code that is then in force, and all of it restored on exit."""
    bindings = (*bindings,
                (claude_exec, "environment", claude.environment),
                (claude_exec, "SESSION_ENV", {**claude_exec.SESSION_ENV, **claude.SHELL}),
                (sweep, "HIDDEN_IN_CHECKOUT", tuple(dict.fromkeys((*sweep.HIDDEN_IN_CHECKOUT, *HIDDEN)))),
                (trajectory, "CODE_DIRS", tuple(dict.fromkeys((*trajectory.CODE_DIRS, "swarm_claude", "pods_claude")))),
                (adaptive, "RUNTIME", None))
    saved = [(obj, key, getattr(obj, key)) for obj, key, _ in bindings]
    try:
        for obj, key, value in bindings:
            setattr(obj, key, value)
        adaptive.RUNTIME = f"{name}-" + trajectory.code_identity()["source_sha256"][:16]
        yield
    finally:
        for obj, key, value in reversed(saved):
            setattr(obj, key, value)
