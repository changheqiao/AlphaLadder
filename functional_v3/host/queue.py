"""One-shot Functional V3 successor to the reviewed Lab / Matrix sweep.

Wait for the wrapper PID, then check its durable receipts. A held or interrupted
launch requires inspection. There is no automatic retry of a paid invocation.
"""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time

import psutil

from qrbase.artifacts import file_hash, write_json


CELLS = ["lab-hard-s1605851573", "matrix-hard-s1605851573"]
BUDGET = 12_000_000
ZERO = dict(charged_tokens=0, raw_tokens=0, sessions=0)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def request(argv, output, plan):
    """Allow only one new, independently capped paid cell on the same data."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    fixed = {"templates": "functional", "bindings": "hard", "seeds": "1605851573",
             "provider": "codex", "model": "gpt-6.2-sol", "effort": "high",
             "budget-policy": "rolling", "rounds": "2", "token-budget": "1500000",
             "spend-cap": str(BUDGET), "cached-weight": "0.1", "outstanding": "2"}
    for key, value in fixed.items():
        parser.add_argument("--" + key, choices=[value], required=True)
    for key in ("roll-until-spent", "developer-tools", "shared-runtime", "resource-trace"):
        parser.add_argument("--" + key, action="store_true", required=True)
    for key in ("data", "output", "name", "max-agents", "workers", "queue-cap"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--order", choices=["as_listed", "randomized"])
    parser.add_argument("--protect", nargs="+", required=True)
    parser.add_argument("--allow-readable-protect", action="store_true")
    flags = [arg.split("=", 1)[0] for arg in argv if arg.startswith("--")]
    require(len(flags) == len(set(flags)), "duplicate sweep argument")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        raise ValueError("invalid Functional V3 sweep arguments") from exc
    require((args.max_agents, args.workers, args.queue_cap) in {("2", "2", "4"), ("3", "3", "6")},
            "unexpected concurrency")
    require(Path(args.output).resolve() == output, "output root changed")
    guard = plan["runtime"]["read_guard"]
    require(Path(args.data).resolve() / "dev/bars.npy" == Path(guard["control_read"]), "data root changed")
    protected = {Path(p).resolve() for p in args.protect}
    require(guard["account_layer"] and all(Path(p).resolve() in protected for p in guard["account_layer"]),
            "missing protected path")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name), "invalid --name")
    target = output / "token-experiments" / args.name
    require(not os.path.lexists(target), f"experiment already exists: {target}")
    return target


def verify(previous, plan):
    """Confirm both independent reviews and reconcile the final billing ledger."""
    progress = read(previous / "progress.json")
    if progress.get("stopped"):
        raise ValueError(f'predecessor stopped: {progress["stopped"]}')
    attempts = {cell: [dict(trial=cell, status="ok")] for cell in CELLS}
    require(progress["complete"] is True and progress["active"] is None and progress["stopped"] is None
            and progress["completed"] == CELLS and progress["attempts"] == attempts
            and progress["failed"] == {} and progress["notes"] == {}, "predecessor incomplete or unclean")
    with (previous / "registry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require([row["trial"] for row in rows] == CELLS, "unexpected registry trials")
    totals = ZERO.copy()
    for row, manifest in zip(rows, ("oos-manifest.partial.json", "oos-manifest.json"), strict=True):
        cell = row["trial"]
        directory = previous / "trials" / cell
        review = read(directory / "review.json")
        require(review["trial"] == cell and review["checks_passed"] is True and review["simulated"] is False
                and review["attention"] == [], f'{cell} review failed: {review.get("attention")}')
        require(row["experiment"] == previous.name and row["status"] == "ok"
                and row["behavior_status"] == "verified" and row["model"] == plan["model"]
                and row["manifest_sha256"] == file_hash(previous / manifest), f"{cell} registry or manifest mismatch")
        runtime = read(directory / "behavior/runtime/summary.json")
        charged, raw = review["charged_tokens"], review["raw_tokens"]
        require(0 < charged <= BUDGET == charged + review["unused_tokens"]
                and charged == int(row["charged_tokens"]) == runtime["charged_tokens"]
                and raw == int(row["total_tokens"]) >= charged and runtime["closed_sessions"] > 0,
                f"{cell} token reconciliation failed")
        totals["charged_tokens"] += charged
        totals["raw_tokens"] += raw
        totals["sessions"] += runtime["closed_sessions"]
    require(progress["manifest_sha256"] == rows[-1]["manifest_sha256"], "final manifest mismatch")
    from orchestrator.token_sweep import session_spend
    ledger = read(previous / "ledger.json")
    require(ledger["spend_cap"] == 2 * BUDGET and ledger["prior_experiments"] == ZERO
            and ledger["charged_tokens_total"] == totals["charged_tokens"]
            and ledger["this_experiment"] == totals == session_spend(previous), "predecessor billing mismatch")
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--baseline", type=Path, help="Closed Functional trial for the post-run comparison")
    parser.add_argument("sweep", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    previous = args.previous.resolve()
    state = args.state.absolute()
    output = previous.parent.parent
    if previous.parent.name != "token-experiments" or state.resolve().is_relative_to(previous):
        parser.error("expected an experiment directory and an independent queue state path")
    try:
        os.close(os.open(state, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        print(f"Refusing to overwrite queue state {state}", file=sys.stderr)
        return 2
    record = dict(previous=str(previous), predecessor_pid=args.pid, queue_pid=os.getpid(),
                  expected_sha=args.expected_sha, sweep=args.sweep[1:])

    def save(status, **fields):
        record.update(fields, status=status, updated_utc=datetime.now(timezone.utc).isoformat())
        write_json(state, record)
        print(f"Functional V3 {status}: {fields.get('reason', state)}", flush=True)

    try:
        require(args.pid > 0 and args.sweep[:1] == ["--"], "expected a wrapper PID and -- before sweep arguments")
        pid_file = output / "logs" / f"{previous.name}.pid"
        if pid_file.exists():
            require(int(pid_file.read_text().strip()) == args.pid, "predecessor wrapper PID mismatch")
        plan_path = previous / "plan.json"
        record["previous_plan_sha256"] = file_hash(plan_path)
        plan = read(plan_path)
        require(plan["order"] == CELLS and plan["review_between_cells"] is True
                and plan["rehearsal"] is None and plan["evaluation"] == "development CV"
                and plan["provider"] == "codex" and plan["model"] == "gpt-6.2-sol"
                and plan["reasoning_effort"] == "high" and plan["budget_policy"] == "adaptive"
                and plan["prior_spend"] == ZERO and plan["spend_cap_charged_tokens"] == 2 * BUDGET
                and all(plan["templates"][name]["team_token_budget"] == BUDGET for name in ("lab", "matrix")),
                "unexpected predecessor plan")
        target = request(record["sweep"], output, plan)
        record["target"] = str(target)
        if args.baseline:
            baseline = args.baseline.resolve(strict=True)
            require(baseline.parent.name == "trials" and baseline.parents[2] == previous.parent
                    and baseline.name == "functional-hard-s1605851573"
                    and (baseline / "summary.json").is_file(), "expected a completed Functional baseline")
            record["baseline"] = str(baseline)
        from functional_v3 import host
        require(re.fullmatch("[0-9a-f]{64}", args.expected_sha) and host.source_sha() == args.expected_sha,
                "initial V3 source hash mismatch")
        # A live lock serializes watchers even if they use different state files.
        # A nonempty claim survives crashes, including before sweep creates its directory.
        claim_path = output / f".{previous.name}.functional-v3.claim"
        with claim_path.open("a+") as claim:
            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Another watcher may have written between open() and flock().
            require(os.fstat(claim.fileno()).st_size == 0, "Functional V3 launch already claimed")
            save("waiting", created_utc=datetime.now(timezone.utc).isoformat())
            while psutil.pid_exists(args.pid):
                time.sleep(30)
            require(file_hash(plan_path) == record["previous_plan_sha256"], "predecessor plan changed")
            record["predecessor_spend"] = verify(previous, plan)
            require(request(record["sweep"], output, plan) == target, "launch target changed")
            record["launch_sha"] = host.source_sha()
            require(record["launch_sha"] == args.expected_sha, "V3 source hash changed while queued")
            claim.write(str(state) + "\n")
            claim.flush()
            os.fsync(claim.fileno())
            save("launching")
            result = host.main(record["sweep"])
            if result == 0 and args.baseline:
                # Diagnostics only. Never reopen a finished cell on comparison failure.
                trial = target / "trials" / baseline.name
                out = trial / "behavior/context-vs-v2"
                try:
                    from analysis.functional_context import report
                    report(trial, out, baseline=baseline)
                    record["comparison"] = str(out / "summary.json")
                except Exception as exc:
                    record["comparison_error"] = f"{type(exc).__name__}: {exc}"[:300]
            save("finished" if result == 0 else "failed", exit_code=result)
            return result
    except Exception as exc:
        status = "failed" if record.get("status") == "launching" else "held"
        save(status, reason=f"{type(exc).__name__}: {exc}"[:600])
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
