"""Process-local additions to the research runtime. Keep live sweep identities unchanged."""
from contextlib import contextmanager
import sys

from orchestrator import trajectory
from orchestrator.org import adaptive, prompts, scheduler, sweep
from research_runtime import host as base
from .team import TeamBroker, TeamScheduler, prompt


def run(args):
    if (args.templates not in (["committee"], ["pods"], ["committee", "pods"])
            or args.bindings != ["hard"] or args.provider != "codex" or args.budget_policy != "adaptive"
            or not args.review_between_cells or args.order != "as_listed" or args.rounds != 2):
        raise ValueError("Use Committee and/or Pods in order with Codex, hard, two adaptive rounds, "
                         "--review-between-cells and --order as_listed")
    return base.run(args)


def report(directory, notes, **kwargs):
    result = base.report(directory, notes, **kwargs)
    if (directory / "summary.json").is_file():
        try:
            from .audit import report as decision_report
            outcome = decision_report(directory, directory / "behavior/decisions")
            if outcome["verified"] is not True:
                raise ValueError("Decision verification incomplete")
        except Exception as exc:
            notes.setdefault(directory.name, []).append(f"Decision audit: {type(exc).__name__}: {exc}"[:300])
    return result


@contextmanager
def installed():
    with base.installed():
        bindings = [
            (sweep, "run", run),
            (sweep, "behavior_result", report),
            (sweep, "OrgScheduler", TeamScheduler),
            (scheduler, "OrgBroker", TeamBroker),
            (prompts, "prompt", prompt),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "build", "review_teams/host",
                                          "lab_v2/host", "functional_v3/host")),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "review_teams")),
            (adaptive, "RUNTIME", None),
        ]
        old = [(obj, attr, getattr(obj, attr)) for obj, attr, _ in bindings]
        try:
            for obj, attr, value in bindings:
                setattr(obj, attr, value)
            adaptive.RUNTIME = "review-teams-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            for obj, attr, original in reversed(old):
                setattr(obj, attr, original)


def main(argv=None):
    with installed():
        return sweep.main(sys.argv[1:] if argv is None else argv)
