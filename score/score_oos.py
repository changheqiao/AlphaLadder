"""Single publication of the frozen slate. Factor code runs in a separate worker."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys

from qrbase import pipeline
from qrbase.artifacts import json_bytes, write_json
from qrbase.data import DEV_FIRST, DEV_LAST
from qrbase.model import FixedModel
from qrbase.portfolio import summarize
from qrbase.runner import Runner
from qrbase.stats import mean_ci
from score.manifest import BASELINES, load_manifest


@contextmanager
def release(path, sha256, receipt=None):
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = receipt.with_suffix(".lock") if receipt else path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            raise ValueError("A sealed score has already been published at that output")
        if receipt and receipt.exists():
            prior = json.loads(receipt.read_text())
            if prior["published"] or Path(prior["output"]).exists():
                raise ValueError("This manifest has already published its sealed scores")
        if receipt:
            write_json(receipt, {"sha256": sha256, "output": str(path), "published": False})
        audit = path.with_suffix(path.suffix + ".audit.jsonl")

        def log(status, **details):
            with audit.open("ab") as stream:
                stream.write(json_bytes({"time": datetime.now(timezone.utc).isoformat(),
                                         "sha256": sha256, "status": status, **details}) + b"\n")

        log("started")
        try:
            yield
        except BaseException as exc:
            log("failed", error=f"{type(exc).__name__}: {exc}"[:500])
            raise
        else:
            if receipt:
                write_json(receipt, {"sha256": sha256, "output": str(path), "published": True})
            log("published")


def packed(report):
    """One set's scores as published: every session, the summary, the day-bootstrap interval and the months."""
    daily = report.daily
    months = sorted({row["date"][:7] for row in daily})
    return {
        **report.as_dict(), "ci": mean_ci([row["pnl_bps"] for row in daily]),
        "monthly": {month: summarize([row for row in daily if row["date"].startswith(month)])
                    for month in months},
    }


def score_sets(manifest, data, model, partition, cache, *, worker_command=None):
    baselines = {name: pipeline.factors(baseline=name) for name in BASELINES}
    sources = {key: pipeline.Factor(key, source) for key, source in manifest["factors"].items()}
    pool = pipeline.factors(extra=[
        *sources.values(), *(spec for baseline in baselines.values() for spec in baseline.specs),
    ])
    X = pipeline.compute(
        pool, data, cache=cache, worker_command=worker_command, recheck_from=data.days[partition.test[0]],
    )

    target = data.target

    def evaluate(selection):
        features = X.select(selection)
        fitted = pipeline.train(features, target, partition, fixed_model=model)
        report = pipeline.evaluate(fitted, features, data, partition.test)
        return {**packed(report), "model_gain": fitted.importance()}

    def select(ids):
        return pipeline.factors(extra=[sources[key] for key in ids])

    return {
        "baselines": {name: evaluate(selection) for name, selection in baselines.items()},
        "runs": {name: {**run, "score": evaluate(select(run["final_set"])),
                        "pool_score": evaluate(select(run["pool"]))}
                 for name, run in manifest["runs"].items()},
        "factors": {key: evaluate(pipeline.FactorSet((factor,), "direct"))
                    for key, factor in sources.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-score")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--development", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--oos", type=Path)
    source.add_argument("--rehearse-from", help="First validation session inside the development store")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--worker-command", type=json.loads, help="Sandboxed factor-worker argv as a JSON array")
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest, args.sha256)
        development = pipeline.load_data("dev", root=args.development, verify=True)
        model = FixedModel(args.model)
        if (development.market.id, model.id) != (manifest["data_id"], manifest["model_id"]):
            raise ValueError("Scoring inputs differ from the trial inputs")
        command = args.worker_command
        if command is not None and (not isinstance(command, list) or not command or
                                    not all(isinstance(arg, str) and arg for arg in command)):
            raise ValueError("Worker command must be a nonempty argv list")
        if args.oos:
            if development.market.stores[0].split != "development" or (
                development.days[0], development.days[-1]
            ) != (DEV_FIRST, DEV_LAST) or not command:
                raise ValueError("Real OOS requires the full development store and an isolated worker command")
            oos = pipeline.load_data("oos", root=args.oos, development=development, verify=True)
            data, start = pipeline.from_market(oos.market), oos.days[0]
        else:
            data, start = development, args.rehearse_from
            if start not in data.days:
                raise ValueError("Rehearsal start must be a full session in the development store")
        first_test = data.days.index(start)
        if first_test == 0:
            raise ValueError("Scoring split requires at least one earlier training session")
        partition = pipeline.split(data.days, train_end=data.days[first_test - 1], test_start=start)
        receipt = args.manifest.resolve().parent / f".sealed-{args.sha256}.json" if args.oos else None
        with release(args.output, args.sha256, receipt):
            if args.oos:
                protected = [store.root / name for store in data.market.stores for name in store.checksums]
                Runner(data.market, args.output.parent / "score-cache",
                       worker_command=command).verify_isolation(protected)
            result = score_sets(manifest, data, model, partition, args.output.parent / "score-cache",
                                worker_command=command)
            write_json(args.output, {
                "manifest_sha256": args.sha256, "rehearsal": not args.oos, "market_id": data.market.id,
                "split": {"train": [data.days[i] for i in partition.train],
                          "test": [data.days[i] for i in partition.test]}, **result,
            })
        print(args.output)
        return 0
    except (KeyError, ValueError, OSError) as exc:
        print(f"qr score: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
