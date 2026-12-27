"""Process-local Functional V3 launcher over the public research runtime."""
from contextlib import contextmanager
from pathlib import Path
import sys

from orchestrator import trajectory
from orchestrator.org import adaptive, foreground_launch, scheduler, sweep
from orchestrator.org import prompts as shared_prompts
from research_runtime import host as base
from . import prompts as focused
from .broker import FocusBroker
from .team import FocusScheduler, ScriptedRehearsal

PACKAGE = Path(__file__).resolve().parents[1]


def launcher(executable, options):
    argv = base.launcher(executable, options)
    argv[-2] = str(PACKAGE / "seat.py")
    return argv


def report(directory, notes, **kwargs):
    result = base.report(directory, notes, **kwargs)
    if (directory / "summary.json").exists():
        try:
            from analysis.functional_context import report as context_report
            context_report(directory, directory / "behavior/context")
        except Exception as exc:
            notes.setdefault(directory.name, []).append(f"Context audit: {type(exc).__name__}: {exc}"[:300])
    return result


def run(args):
    if (args.templates != ["functional"] or args.bindings != ["hard"] or args.budget_policy != "rolling"
            or not args.developer_tools or args.provider != "codex"):
        raise ValueError("Use --provider codex --templates functional --bindings hard "
                         "--budget-policy rolling --developer-tools")
    result = base.run(args)
    if result == 0 and not args.rehearse and not args.check_only:
        from .review import review
        attention = review(args.output.resolve() / "token-experiments" / args.name)
        if attention:
            print("Functional V3 review required:", ", ".join(attention), file=sys.stderr)
            return 2
    return result


@contextmanager
def installed():
    """Install only for a fresh, dedicated sweep process. Restore even on preflight failure."""
    with base.installed():
        bindings = [
            (sweep, "run", run),
            (sweep, "OrgScheduler", FocusScheduler),
            (sweep, "PipedScriptedOrg", ScriptedRehearsal),
            (sweep, "INFRASTRUCTURE_RERUNS", 0),
            (scheduler, "OrgBroker", FocusBroker),
            (sweep, "behavior_result", report),
            (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "functional_v3/host", "build")),
            (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "functional_v3")),
            (foreground_launch, "launcher", launcher),
            (shared_prompts, "prompt", focused.prompt),
            (shared_prompts, "support_prompt", focused.support_prompt),
            (adaptive, "RUNTIME", None),
        ]
        saved = [(obj, name, getattr(obj, name)) for obj, name, _ in bindings]
        try:
            for obj, name, value in bindings:
                setattr(obj, name, value)
            adaptive.RUNTIME = "functional-context-v3-" + source_sha()[:16]
            yield
        finally:
            for obj, name, value in reversed(saved):
                setattr(obj, name, value)


def source_sha():
    if sweep.run is run:
        return trajectory.code_identity()["source_sha256"]
    with installed():
        return trajectory.code_identity()["source_sha256"]


def main(argv=None):
    with installed():
        return sweep.main(sys.argv[1:] if argv is None else argv)
