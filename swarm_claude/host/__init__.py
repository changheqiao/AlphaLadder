"""Claude seats in the Swarm, bound for one sweep process on top of the Swarm's own profile.

What differs from the Codex Swarm, and nothing else:
- the launcher admits `--provider claude` (the research profile underneath admits Codex only,
  because its seat-side support is Codex's foreground wrapper);
- `qr-swarm` and `qr-research` reach the same broker over loopback HTTP (`swarm_claude.client`);
- one sentence of the seat prompt names the foreground shell in place of Codex's qr_foreground.run;
- a Claude session's shell allows 900 seconds a command, the deadline of Codex's foreground
  commands, so that a `--wait-for 600` call is not cut at the CLI's default of 120 seconds;
- the CLI's own temp root is placed in the seat's workdir (the fix of 92d0bfd, which this branch
  does not carry: without it the session sandbox refuses every shell call);
- scripted rehearsal seats use the HTTP broker.

Not carried over, because both live in Codex's command wrapper: the advisory research_checkpoint
reminder in a command's result, and the report of helper names at interpreter exit. Codex's seat
guard is not used either; a Claude session runs under `qrbase.sandbox.session_profile`.
"""
from contextlib import contextmanager

from orchestrator import claude_exec, trajectory
from orchestrator.org import adaptive, prompts, sweep
from orchestrator.org.scripted import ScriptedOrg
from research_runtime import host as support
from swarm import host as swarm
from swarm.host.api import prompt as swarm_prompt
from swarm.host.team import ScriptedSwarm, SwarmScheduler
from swarm_claude import client

CODEX_LINE = "Coordinate through the following tools inside qr_foreground.run."
CLAUDE_LINE = "Coordinate through the following tools in your foreground shell."
SHELL_SECONDS = 900
SHELL = {"BASH_DEFAULT_TIMEOUT_MS": str(SHELL_SECONDS * 1000), "BASH_MAX_TIMEOUT_MS": str(SHELL_SECONDS * 1000)}
BASE_ENVIRONMENT = claude_exec.environment


def run(args):
    if args.provider != "claude" or args.budget_policy != "adaptive":
        raise ValueError("The Claude Swarm requires --provider claude and --budget-policy adaptive")
    args.shared_runtime = True
    return support.BASE_RUN(args)


def prompt(rules, agent, budget_policy="fixed", shared_runtime=False):
    text = swarm_prompt(rules, agent, budget_policy, shared_runtime)
    if text.count(CODEX_LINE) != 1:
        raise ValueError("The Swarm prompt changed; review the wording for Claude seats")
    return text.replace(CODEX_LINE, CLAUDE_LINE)


def environment(session):
    env = BASE_ENVIRONMENT(session)
    return {**env, "CLAUDE_CODE_TMPDIR": env["TMPDIR"]}


class ClaudeSwarmScheduler(SwarmScheduler):
    def _make_broker(self):
        broker = super()._make_broker()
        if self.tools_dir:
            client.install(self.tools_dir)
        return broker


class ScriptedClaudeSwarm(ScriptedSwarm):
    """Only for fixtures. The Swarm's scripted seat, on the HTTP endpoint a Claude seat is given."""
    def run(self, session, request):
        return ScriptedOrg.run(self, session, request)


@contextmanager
def installed():
    """One sweep owns this interpreter. Every binding is restored on exit."""
    with swarm.installed():
        bindings = (
            (sweep, "run", run),
            (sweep, "OrgScheduler", ClaudeSwarmScheduler),
            (sweep, "ScriptedOrg", ScriptedClaudeSwarm),
            (prompts, "prompt", prompt),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "swarm_claude/host")),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "swarm_claude")),
            (claude_exec, "environment", environment),
            (claude_exec, "SESSION_ENV", {**claude_exec.SESSION_ENV, **SHELL}),
            (adaptive, "RUNTIME", None),
        )
        saved = [(obj, name, getattr(obj, name)) for obj, name, _ in bindings]
        try:
            for obj, name, value in bindings:
                setattr(obj, name, value)
            adaptive.RUNTIME = "swarm-claude-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            for obj, name, value in reversed(saved):
                setattr(obj, name, value)
