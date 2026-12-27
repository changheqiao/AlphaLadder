"""Bind the v2 components only in the new sweep process, never in a running v1 job."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys

from orchestrator import trajectory
from orchestrator.org import adaptive, foreground_launch, prompts, scheduler, sweep
from research_runtime.host import team
from research_runtime.host.progress import ResearchBroker

ROOT = Path(__file__).resolve().parents[1]
BASE_LAUNCHER = foreground_launch.launcher
BASE_RUN = sweep.run
BASE_REPORT = sweep.behavior_result


def version():
    digest = hashlib.sha256()
    for path in sorted(ROOT.rglob("*.py")):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes() + b"\0")
    return "shared-v2-" + digest.hexdigest()[:16]


def launcher(executable, options):
    argv = BASE_LAUNCHER(executable, options)
    if argv[-2:] != [str(ROOT.parent / "orchestrator/foreground.py"), "--sandboxed-qr-trial"]:
        raise ValueError("Unexpected foreground launcher")
    argv[-2] = str(ROOT / "seat.py")
    return argv


def report(directory, notes, **kwargs):
    base = BASE_REPORT(directory, notes, **kwargs)
    if (directory / "summary.json").exists():
        try:
            from analysis.research_support import report as research_report
            result = research_report(directory, directory / "behavior/research")
            if result["adoption"]["status"] == "incomplete" or result["missing_windows"]:
                notes.setdefault(directory.name, []).append("Incomplete research support audit")
        except Exception as exc:
            notes.setdefault(directory.name, []).append(f"Research support audit: {type(exc).__name__}: {exc}"[:300])
    return base


def run(args):
    if args.provider != "codex" or args.budget_policy not in {"adaptive", "rolling"}:
        raise ValueError("Research support requires --provider codex and --budget-policy adaptive or rolling")
    args.shared_runtime = True
    return BASE_RUN(args)


@contextmanager
def installed():
    """A single sweep owns this interpreter. Share all validation, billing and dispatch code.

    The legacy launcher has no extension registry. Bind only its component references
    before parsing the plan and restore them on any exit. No source rewrite or reload.
    """
    if sweep.run != BASE_RUN:
        raise RuntimeError("Launch a research sweep in a fresh process")
    bindings = [
        (sweep, "run", run),
        (sweep, "OrgScheduler", team.ResearchScheduler),
        (scheduler, "OrgBroker", ResearchBroker),
        (sweep, "behavior_result", report),
        (sweep, "HIDDEN_IN_CHECKOUT", (*sweep.HIDDEN_IN_CHECKOUT, "research_runtime/host")),
        (trajectory, "CODE_DIRS", (*trajectory.CODE_DIRS, "research_runtime")),
        (adaptive, "RUNTIME", version()),
        (foreground_launch, "launcher", launcher),
        (prompts, "prompt", team.prompt),
        (prompts, "support_prompt", team.support_prompt),
    ]
    originals = [(obj, attr, getattr(obj, attr)) for obj, attr, _ in bindings]
    try:
        for obj, attr, component in bindings:
            setattr(obj, attr, component)
        yield
    finally:
        for obj, attr, previous in reversed(originals):
            setattr(obj, attr, previous)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "-h" in argv or "--help" in argv:
        print("python -m research_runtime uses the following sweep options with --provider codex "
              "and --budget-policy adaptive or rolling. Shared runtime v2 is included.")
    with installed():
        return sweep.main(argv)
