"""Install the recall variant in one sweep, leaving the first Swarm replayable."""
from contextlib import contextmanager

from orchestrator import trajectory
from orchestrator.org import adaptive, scheduler, sweep
from research_runtime import host as support
from swarm import host as swarm

from .team import RecallBroker, RecallScheduler, ScriptedRecall


def report(directory, notes, **kwargs):
    from .audit import report as verify
    base = support.report(directory, notes, **kwargs)
    if (directory / "summary.json").exists():
        try:
            result = verify(directory, directory / "behavior/swarm")
            if not result["verified"]:
                notes.setdefault(directory.name, []).append("Swarm recall evidence incomplete")
        except Exception as exc:
            notes.setdefault(directory.name, []).append(f"Swarm recall audit: {type(exc).__name__}: {exc}"[:300])
    return base


@contextmanager
def installed():
    with swarm.installed():
        bindings = (
            (sweep, "OrgScheduler", RecallScheduler),
            (scheduler, "OrgBroker", RecallBroker),
            (sweep, "PipedScriptedOrg", ScriptedRecall),
            (sweep, "behavior_result", report),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "swarm_recall/host")),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "swarm_recall")),
            (adaptive, "RUNTIME", None),
        )
        saved = [(obj, name, getattr(obj, name)) for obj, name, _ in bindings]
        try:
            for obj, name, value in bindings:
                setattr(obj, name, value)
            adaptive.RUNTIME = "swarm-recall-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            for obj, name, value in reversed(saved):
                setattr(obj, name, value)
