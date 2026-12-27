"""Dedicated process for Lab V2. Native data, isolation, metering and gate checks stay in force."""
from contextlib import contextmanager
import hashlib
import sys

from orchestrator import trajectory
from orchestrator.org import adaptive, scheduler, sweep
from orchestrator.org import prompts as shared_prompts
from research_runtime import host as base
from . import prompts
from .broker import LabBroker
from .rehearsal import LabScripted
from .team import LabScheduler


def run(args):
    if (args.templates != ["lab"] or args.bindings != ["hard"] or args.budget_policy != "adaptive"
            or args.provider != "codex" or not args.review_between_cells or args.rehearse == "early"
            or args.rounds != 2):
        raise ValueError("Use two rounds of adaptive Lab hard with Codex and --review-between-cells")
    return base.run(args)


def report(directory, notes, **kwargs):
    result = base.report(directory, notes, **kwargs)
    if (directory / "summary.json").exists():
        try:
            from .audit import report as meeting_report
            meeting_report(directory, directory / "behavior/meetings")
        except Exception as exc:
            notes.setdefault(directory.name, []).append(f"Meeting audit: {type(exc).__name__}: {exc}"[:300])
    return result


def versioned_hash(*args, **kwargs):
    original = native_hash(*args, **kwargs)
    text = "\0".join(prompts.phase_prompt(phase) for phase in ("midpoint", "seminar", "closing"))
    return hashlib.sha256((original + "\0" + text).encode()).hexdigest()


native_hash = sweep.prompt_sha256


@contextmanager
def installed():
    with base.installed():
        bindings = [
            (sweep, "run", run),
            (sweep, "OrgScheduler", LabScheduler),
            (sweep, "PipedScriptedOrg", LabScripted),
            (sweep, "prompt_sha256", versioned_hash),
            (sweep, "behavior_result", report),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "lab_v2/host", "build")),
            (scheduler, "OrgBroker", LabBroker),
            (shared_prompts, "prompt", prompts.prompt),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "lab_v2")),
            (adaptive, "RUNTIME", None),
        ]
        saved = [(owner, key, getattr(owner, key)) for owner, key, _ in bindings]
        try:
            for owner, key, value in bindings:
                setattr(owner, key, value)
            adaptive.RUNTIME = "lab-v2-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            for owner, key, value in reversed(saved):
                setattr(owner, key, value)


def main(argv=None):
    with installed():
        return sweep.main(sys.argv[1:] if argv is None else argv)
