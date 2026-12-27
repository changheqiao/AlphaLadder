"""Process-local self-organizing team, retaining public tools and receipt checks."""
from contextlib import contextmanager
from types import SimpleNamespace

from orchestrator import trajectory
from orchestrator.org import adaptive, prompts, scheduler, sweep, template
from research_runtime import host as support

from .api import SwarmBroker, prompt
from .team import ScriptedSwarm, SwarmScheduler


def design(name="swarm"):
    if name != "swarm":
        raise ValueError("Expected swarm")
    text = template.load("flat").text.replace('name = "flat"', 'name = "swarm"')
    return template.parse(text + '\n[knob]\nself_organized = true\ninitial_seats = 1\nshared_pool = true\n')


def report(directory, notes, **kwargs):
    from .audit import report as verify
    base = support.report(directory, notes, **kwargs)
    if (directory / "summary.json").exists():
        try:
            result = verify(directory, directory / "behavior/swarm")
            if not result["verified"]:
                notes.setdefault(directory.name, []).append("Swarm evidence incomplete")
        except Exception as exc:
            notes.setdefault(directory.name, []).append(f"Swarm audit: {type(exc).__name__}: {exc}"[:300])
    return base


@contextmanager
def installed():
    """Install only in an isolated sweep. No change to any frozen team's bindings."""
    with support.installed():
        bindings = (
            (sweep, "templates", SimpleNamespace(NAMES=("swarm",), load=design)),
            (sweep, "OrgScheduler", SwarmScheduler),
            (scheduler, "OrgBroker", SwarmBroker),
            (sweep, "PipedScriptedOrg", ScriptedSwarm),
            (sweep, "behavior_result", report),
            (prompts, "prompt", prompt),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "swarm/host", "functional_v3",
                                           "lab_v2", "lab_delivery", "lab_autonomy", "matrix_v2",
                                           "review_teams", "committee_v2")),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "swarm")),
            (adaptive, "RUNTIME", None),
            (adaptive, "VERSION", "swarm-shared-v1"),
        )
        saved = [(obj, name, getattr(obj, name)) for obj, name, _ in bindings]
        try:
            for obj, name, value in bindings:
                setattr(obj, name, value)
            adaptive.RUNTIME = "swarm-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            for obj, name, value in reversed(saved):
                setattr(obj, name, value)
