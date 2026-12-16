"""Expand the frozen sweep config into explicit repeatable trials."""
import argparse
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import sys
import tomllib

from orchestrator.adapter import DispatchError
from orchestrator.budget import BudgetBook
from orchestrator.cli import adapter_for, check_development, load_engine
from orchestrator.scheduler import Scheduler, Trial
from qrbase.artifacts import write_json


def plan(settings):
    main = settings["main"]
    r_main, r_ctrl = main["replicates"], main["control_replicates"]
    matched = main.get("matched", [2, 4, 8])
    if type(r_main) is not int or type(r_ctrl) is not int or min(r_main, r_ctrl) < 1:
        raise ValueError("Replicate counts must be positive integers")
    if matched not in ([2, 4, 8], [2, 4]):
        raise ValueError("Compute-matched arms are 2/4/8, with 8 optional after the pilot")
    ns = [1, 2, 4, 8] + ([16] if main.get("include_n16", False) else [])
    result = {}

    def add(label, count, **trial_options):
        for seed in range(count):
            result[f"{label}-s{seed}"] = Trial(**settings["trial"], seed=seed, **trial_options)

    for n in ns:
        add(f"lead-n{n}", r_main, n=n)
    for n in matched:
        add(f"matched-n{n}", r_main, matched_n=n)
    for structure in ("shared", "independent"):
        add(f"{structure}-n4", r_ctrl, structure=structure, n=4)
    for n in (4, 8):
        # Panel D pairs the fix with the main curve, not the separate control arms.
        add(f"fix-n{n}", r_main, n=n, fix=True)
    projected = sum(trial.spend_limit for trial in result.values()) + main.get("pilot_usd", 0)
    if projected > 100 + 1e-9:
        raise ValueError(f"Sweep and pilot project to {projected:.2f} USD, above the planned 100 USD")
    return result, round(projected, 6)


def execute(args, trials, projected):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "sweep.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        adapter = adapter_for(args)
        if adapter.paid:
            models = {model for config in trials.values() for model in (config.researcher_model, config.lead_model)}
            adapter.check_ready(models)
        engine = load_engine(args.data, root, args.model, args.verify, sandbox=adapter.paid)
        if adapter.paid:
            check_development(engine)
        book = BudgetBook(root / "budget.sqlite3") if adapter.paid else None
        slate = {
            "data_id": engine.market.id, "model_id": engine.model.id, "adapter": args.adapter,
            "trials": {name: asdict(config) for name, config in trials.items()}, "projected_usd": projected,
        }
        frozen = root / "sweep.json"
        if frozen.exists():
            if json.loads(frozen.read_text()) != slate:
                raise ValueError("The current options differ from the frozen sweep in this output")
        else:
            write_json(frozen, slate)
        for name, config in trials.items():
            directory = root / "trials" / name
            previous = None
            attempts = 1
            while directory.exists() and not (directory / "summary.json").is_file():
                if not args.retry_failed:
                    raise ValueError(f"{directory} is incomplete; use --retry-failed to record a new attempt")
                previous = directory
                attempts += 1
                directory = root / "trials" / f"{name}-attempt-{attempts}"
            if (directory / "summary.json").is_file():
                continue
            if previous:
                with (root / "sweep_retries.jsonl").open("a") as stream:
                    print(json.dumps({"previous": previous.name, "attempt": directory.name}), file=stream)
            Scheduler(config, engine, adapter, directory).run(budget_book=book)
            print(directory, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-sweep")
    parser.add_argument("config", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--data", default="fixture")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--adapter", choices=["fake", "claude", "codex"], default="fake")
    parser.add_argument("--session-timeout", type=float, default=1800)
    parser.add_argument("--codex-rates", default="{}")
    args = parser.parse_args(argv)
    try:
        trials, projected = plan(tomllib.loads(args.config.read_text()))
        if args.run:
            execute(args, trials, projected)
        else:
            print(json.dumps({"projected_usd": projected, "trials": {
                name: asdict(config) for name, config in trials.items()
            }}, indent=2))
        return 0
    except (DispatchError, KeyError, TypeError, ValueError, OSError) as exc:
        print(f"qr sweep: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
