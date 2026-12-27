"""Matrix V2 bindings are confined to one dedicated sweep process."""
from contextlib import contextmanager
import sys
from types import SimpleNamespace

from orchestrator import trajectory
from orchestrator.org import adaptive, prompts, scheduler, sweep, template
from research_runtime import host as base
from .broker import MatrixBroker
from .budget import ManagerPool
from .rehearsal import MatrixScripted
from .team import MatrixScheduler, prompt


def design(name="matrix"):
    if name != "matrix":
        raise ValueError("Matrix V2 requires the matrix template")
    original = template.load(name)
    # Keep the roster, crossed groups, weights and hard dual directives.
    # Reparse to bind the amended rights to the recorded template digest.
    text = original.text
    for before, after in (
        ("its function lead decides what joins the library.", "the program decides what joins the library."),
        ('accept = "function_lead"', 'accept = "program"'),
        ('"function.board", "submissions"', '"function.board"'),
    ):
        if text.count(before) != 1:
            raise ValueError("The Matrix template changed. Review the V2 rights.")
        text = text.replace(before, after)
    return template.parse(text)


def run(args):
    if (args.templates != ["matrix"] or args.provider != "codex" or args.bindings != ["hard"]
            or args.budget_policy != "adaptive" or not args.review_between_cells or args.rounds != 2):
        raise ValueError("Use --templates matrix --bindings hard --provider codex "
                         "--budget-policy adaptive --rounds 2 --review-between-cells")
    return base.run(args)


def report(directory, notes, **kwargs):
    result = base.report(directory, notes, **kwargs)
    if (directory / "summary.json").is_file():
        try:
            from .audit import report as replay
            checked = replay(directory, directory / "behavior/reports")
            if checked["verified"] is not True:
                raise ValueError("Incomplete Matrix report audit")
        except Exception as exc:
            notes.setdefault(directory.name, []).append(f"Report audit: {type(exc).__name__}: {exc}"[:300])
    return result


@contextmanager
def installed():
    with base.installed():
        bindings = [
            (sweep, "run", run),
            (sweep, "templates", SimpleNamespace(NAMES=("matrix",), load=design)),
            (sweep, "OrgScheduler", MatrixScheduler),
            (sweep, "behavior_result", report),
            (sweep, "PipedScriptedOrg", MatrixScripted),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "build", "matrix_v2/host",
                                          "functional_v3/host", "lab_v2/host", "review_teams/host")),
            (scheduler, "OrgBroker", MatrixBroker),
            (prompts, "prompt", prompt),
            (adaptive, "AdaptivePool", ManagerPool),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "matrix_v2")),
            (adaptive, "RUNTIME", None),
        ]
        old = [(owner, attr, getattr(owner, attr)) for owner, attr, _ in bindings]
        try:
            for owner, attr, value in bindings:
                setattr(owner, attr, value)
            adaptive.RUNTIME = "matrix-v2-" + trajectory.code_identity()["source_sha256"][:16]
            yield
        finally:
            for owner, attr, value in reversed(old):
                setattr(owner, attr, value)


def main(argv=None):
    with installed():
        return sweep.main(sys.argv[1:] if argv is None else argv)
