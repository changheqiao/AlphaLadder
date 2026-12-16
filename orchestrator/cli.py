"""Program entry points for trials, data checks and baseline development runs."""
import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from baselines.run import development_baselines
from orchestrator.adapter import ClaudeAdapter, CodexAdapter, DispatchError, FakeAdapter
from orchestrator.budget import BudgetBook
from orchestrator.scheduler import Scheduler, Trial
from qrbase.artifacts import write_json
from qrbase import pipeline
from qrbase.data import DEV_FIRST, DEV_LAST, Store
from qrbase.cv import Evaluator
from qrbase.fixture import create_fixture
from qrbase.model import FixedModel
from qrbase.runner import FactorError, Runner
from qrbase.sandbox import worker_command
from orchestrator.read_guard import sample_targets


def load_engine(data, output, model=None, verify=False, sandbox=False, protect=()):
    store_path = data
    if data == "fixture":
        fixture = output / "fixture"
        if not fixture.exists():
            with TemporaryDirectory(dir=output) as scratch:
                created = create_fixture(Path(scratch) / "fixture")
                try:
                    created.rename(fixture)
                except OSError:
                    if not (fixture / "store.json").is_file():
                        raise
        store_path = fixture
    data = pipeline.load_data("dev", root=store_path, verify=verify)
    command = None
    if sandbox:
        store = data.market.stores[0]
        protect = [Path(path).expanduser().absolute() for path in protect]
        command = worker_command([store.root, output, *protect])
        if command is None:
            raise ValueError("No factor sandbox on this host; paid trials need sandbox-exec (macOS)")
        # Prove the isolation before any agent code runs: the worker must not open the store.
        with TemporaryDirectory(prefix="sandbox-probe-", dir=output) as scratch:
            probe = Path(scratch) / "run-output"
            probe.touch()
            try:
                Runner(data.market, output / "cache" / "factors", worker_command=command).verify_isolation(
                    [store.root / name for name in store.checksums] + [probe]
                    + [Path(path) for path, kind in sample_targets(protect).items() if kind == "file"]
                )
            except FactorError as exc:
                raise DispatchError(f"Factor sandbox probe failed: {exc}") from exc
    return Evaluator(data, FixedModel(model), output / "cache", worker_command=command)


def adapter_for(args):
    if args.adapter == "fake":
        return FakeAdapter()
    if not math.isfinite(args.session_timeout) or args.session_timeout <= 0:
        raise ValueError("Session timeout must be positive and finite")
    if args.adapter == "claude":
        return ClaudeAdapter(timeout=args.session_timeout)
    return CodexAdapter(rates=json.loads(args.codex_rates), timeout=args.session_timeout)


def check_development(evaluator):
    store = evaluator.market.stores[0]
    if store.split != "development" or (store.dates[0], store.dates[-1]) != (DEV_FIRST, DEV_LAST):
        raise DispatchError("Paid trials require the full development store")
    clock = store.check_clock()
    if not clock["compared"] or clock["mismatches"]:
        raise DispatchError("Development store price_1500 does not match the 14:59 cutoff")
    return clock


def preflight(scheduler, output, *, runtime, clock, book, blockers):
    """Rehearse the selected trial through real CLI subprocesses and loopback HTTP."""
    config = scheduler.config
    available = book.available_usd() if book else None
    if available is not None and config.spend_limit > available:
        blockers.append("Trial would exceed the remaining project budget")
    rehearsal = Scheduler(
        config, scheduler.evaluator, FakeAdapter(subprocess_tools=True),
        output / "preflights" / scheduler.directory.name, jobs=scheduler.jobs, http=True,
    )
    result = rehearsal.run()
    if not result["final_set"] or result["select_failure"]:
        blockers.append("The CLI rehearsal did not complete a valid final selection")
    report = {
        "ready": not blockers, "blockers": blockers, "runtime": runtime,
        "development_days": len(scheduler.evaluator.data.days), "clock_check": clock,
        "factor_sandbox": scheduler.evaluator.worker_command is not None,
        "planned_trial_usd": config.spend_limit, "available_project_usd": available,
        "rehearsal": str(rehearsal.directory), "rehearsal_spent_usd": result["spent_usd"],
        "evaluate_calls": result["evaluate_calls"], "selected_factors": len(result["final_set"]),
    }
    write_json(rehearsal.directory / "readiness.json", report)
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-harness")
    commands = parser.add_subparsers(dest="command", required=True)
    trial = commands.add_parser("trial")
    baselines = commands.add_parser("baselines")
    for command in (trial, baselines):
        command.add_argument("--data", default="fixture")
        command.add_argument("--output", type=Path, default=Path("runs"))
        command.add_argument("--model", type=Path)
        command.add_argument("--verify", action="store_true")
    trial.add_argument("--structure", choices=["lead", "independent", "shared", "solo"], default="lead")
    trial.add_argument("--n", type=int, default=1)
    trial.add_argument("--seed", type=int, default=0)
    trial.add_argument("--rounds", type=int)
    trial.add_argument("--workers", type=int, default=2)
    trial.add_argument("--concurrency", type=int)
    trial.add_argument("--matched-n", type=int)
    trial.add_argument("--fix", action="store_true")
    trial.add_argument("--adapter", choices=["fake", "claude", "codex"], default="fake")
    trial.add_argument("--http", action="store_true")
    trial.add_argument("--researcher-budget", type=float, default=0.6)
    trial.add_argument("--lead-manage-budget", type=float, default=0.5)
    trial.add_argument("--lead-select-budget", type=float, default=0.25)
    trial.add_argument("--researcher-model", default="claude-sonnet-5-5")
    trial.add_argument("--lead-model", default="claude-opus-5-5")
    trial.add_argument("--session-timeout", type=float, default=1800)
    trial.add_argument("--codex-rates", default="{}")
    trial.add_argument("--name")
    trial.add_argument("--sandbox", action="store_true", help="Sandbox factor workers in fake trials too")
    trial.add_argument("--preflight", action="store_true", help="Check launch readiness with a zero-spend rehearsal")
    validate = commands.add_parser("validate-data")
    validate.add_argument("data")
    validate.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-data":
            store = Store(args.data, verify=args.verify)
            clock = store.check_clock()
            print(json.dumps({
                "clock_check": clock,
                "root": str(store.root), "split": store.split, "id": store.id,
                "days": len(store.dates), "scoring_days": int((~store.early_close).sum()),
                "securities": len(store.sids), "start": store.dates[0], "end": store.dates[-1],
            }, indent=2))
            if clock["mismatches"]:
                raise ValueError("price_1500 differs from the 14:59 bar close; the cutoff is misaligned")
            return 0
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        if args.command == "baselines":
            evaluator = load_engine(args.data, output, args.model, args.verify)
            result = development_baselines(evaluator)
            path = output / "baselines_dev.json"
            write_json(path, result)
            print(path)
            return 0
        if args.rounds is None:
            args.rounds = 1 if args.structure == "solo" else 2
        # Fields the trial command has no flag for (division, used by token-budgeted sweeps) keep their defaults.
        config = Trial(**{key: getattr(args, key) for key in Trial.__dataclass_fields__ if hasattr(args, key)})
        adapter = adapter_for(args)
        name = args.name or f"{config.structure}-n{config.n}-s{config.seed}-{uuid4().hex[:8]}"
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Trial name must be a single directory name")
        if args.concurrency is not None and args.concurrency < 1:
            raise ValueError("Concurrency must be positive")
        runtime, blockers = None, []
        if adapter.paid:
            try:
                models = (config.researcher_model,) if config.structure == "solo" else (
                    config.researcher_model, config.lead_model,
                )
                runtime = adapter.check_ready(models)
            except DispatchError as exc:
                if not args.preflight:
                    raise
                blockers.append(str(exc))
        evaluator = load_engine(args.data, output, args.model, args.verify, sandbox=adapter.paid or args.sandbox)
        clock = check_development(evaluator) if adapter.paid else None
        book = BudgetBook(output / "budget.sqlite3") if adapter.paid and config.structure != "solo" else None
        scheduler = Scheduler(config, evaluator, adapter, output / "trials" / name,
                              jobs=args.concurrency, http=args.http)
        if args.preflight:
            return preflight(scheduler, output, runtime=runtime, clock=clock, book=book, blockers=blockers)
        result = scheduler.run(budget_book=book)
        print(json.dumps({
            "trial": str(scheduler.directory), "pnl_bps": result["cv"]["pnl_bps"],
            "spent_usd": result["spent_usd"], "evaluate_calls": result["evaluate_calls"],
            "distinct_factors": result["distinct_factors"],
            **({"token_usage": result["token_usage"], "baseline": result["baseline"]}
               if config.structure == "solo" else {}),
        }, indent=2))
        return 0
    except (DispatchError, KeyError, ValueError, OSError) as exc:
        print(f"qr harness: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
