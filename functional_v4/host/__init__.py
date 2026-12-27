"""One process, one version. Keep all historical source trees and review decisions intact."""
from contextlib import contextmanager

from functional_v3 import host as v3
from orchestrator import trajectory
from orchestrator.org import adaptive, prompts as shared_prompts, scheduler, sweep
from research_runtime import host as base
from .prompts import prompt


def report(directory, notes, **kwargs):
    result = v3.report(directory, notes, **kwargs)
    if (directory / "summary.json").exists():
        try:
            from .audit import report as audit
            audit(directory, directory / "behavior/functional_v4")
        except Exception as exc:
            notes.setdefault(directory.name, []).append(f"Functional V4 replay: {type(exc).__name__}: {exc}"[:320])
    return result


def run(args):
    if (args.templates != ["functional"] or args.bindings != ["hard"] or args.budget_policy != "rolling"
            or not args.developer_tools or not args.roll_until_spent or args.provider != "codex"):
        raise ValueError("Functional V4 requires hard rolling Functional with developer tools")
    return base.run(args)


@contextmanager
def installed():
    from .team import EvidenceBroker, EvidenceScheduler, ScriptedEvidence
    with v3.installed():
        bindings = (
            (sweep, "run", run),
            (sweep, "OrgScheduler", EvidenceScheduler),
            (sweep, "PipedScriptedOrg", ScriptedEvidence),
            (scheduler, "OrgBroker", EvidenceBroker),
            (sweep, "behavior_result", report),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "functional_v4/host",
                                           "lab_v2", "lab_delivery", "lab_autonomy", "committee_v2",
                                           "matrix_v2", "review_teams", "swarm", "swarm_recall",
                                           "swarm_claude", "swarm_use")),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "functional_v4")),
            (adaptive, "RUNTIME", None),
            (shared_prompts, "prompt", prompt),
        )
        saved = [(obj, name, getattr(obj, name)) for obj, name, _ in bindings]
        try:
            for obj, name, value in bindings:
                setattr(obj, name, value)
            adaptive.RUNTIME = "functional-context-v4-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            for obj, name, value in reversed(saved):
                setattr(obj, name, value)
