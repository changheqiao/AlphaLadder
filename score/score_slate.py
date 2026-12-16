"""The one scoring pass over the whole slate (score/slate.py). Factor code runs in a separate, sandboxed worker.

    python -m score.score_slate --slate S --sha256 H --development "$DEV" --cache C --output O --prepare-only
    python -m score.score_slate --slate S --sha256 H --development "$DEV" --cache C --output O --rehearse-from 2026-05-01
    python -m score.score_slate --slate S --sha256 H --development "$DEV" --cache C --output O --oos STORE      # once

The order is fixed, and the sealed store is opened only after the first three steps have passed:

1. The slate, its manifests and the code agree with the committed hash.
2. Every factor's development values are computed (or found in the cache). This can be done days earlier.
3. Every cell's development CV is recomputed on this machine and must equal the archived one. The model ID covers
   only the LightGBM version; this also covers numpy, pandas, the chip and the data files.
4. The factors run on the test days under the failure rule in score/panels.py. If many fail at once, that is the
   machine and not the factors: the pass stops before any score is computed, and can be run again.
5. Every set is fitted on the development days and scored on the test days, the per-factor scores are taken, and one
   file is written. A receipt beside the slate and beside each manifest then refuses a second pass.

A crash before the file is written publishes nothing; the next start finds the factor values on disk.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import platform
import sys
from threading import Lock
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from baselines.brute_force import brute_factors
from qrbase import pipeline, sandbox
from qrbase.artifacts import write_json
from qrbase.cv import cv, folds_for
from qrbase.data import DEV_FIRST, DEV_LAST
from qrbase.model import FixedModel
from qrbase.portfolio import score_day
from qrbase.runner import Runner, factor_id
from score.manifest import BASELINES
from score.panels import Panels
from score.score_oos import packed, release
from score.slate import COMPARED, ROOT, compared_sets, development_cv, load_slate

TOLERANCE = 1e-6           # bps a day: how far a recomputed development CV may be from the archived one
MAX_FAILED = 0.01          # share of (factor, test day) pairs; more than this is the machine, not the factors
MAX_FAILED_ONE_DAY = 0.05  # share of factors that fail on one and the same test day
BLOCK = 400                # columns of one block when every factor goes into one model


def fit_blocks(params, blocks, labels):
    """The fixed model on columns that arrive in blocks, so the raw matrix never exists in memory. Same trees as
    `FixedModel.fit` on the whole matrix (tested)."""
    whole = None
    for block in blocks:
        part = lgb.Dataset(block, label=labels if whole is None else None, params=params, free_raw_data=True)
        part.construct()
        if whole is None:
            whole = part
        else:
            with warnings.catch_warnings():        # "Resetting categorical features": there are none
                warnings.simplefilter("ignore")
                whole.add_features_from(part)
    return lgb.train({key: value for key, value in params.items() if key != "n_estimators"}, whole,
                     num_boost_round=params["n_estimators"])


class Scorer:
    """Scores any set of factors on the test days from panels on disk, through the shared pipeline."""

    def __init__(self, panels, data, model, partition):
        self.panels, self.data, self.model, self.partition = panels, data, model, partition
        self.target, self.known, self.lock = data.target, {}, Lock()

    def score(self, selection):
        key = (selection.strategy, tuple(spec.id for spec in selection.specs))
        with self.lock:
            if key in self.known:
                return self.known[key]
        values = [self.panels.values(spec.id) for spec in selection.specs]
        shape = (len(self.data.days), len(self.data.tickers))
        X = pipeline.Features(self.data, np.stack(values, axis=-1) if values else np.empty((*shape, 0)), selection)
        fitted = pipeline.train(X, self.target, self.partition, fixed_model=self.model)
        report = pipeline.evaluate(fitted, X, self.data, self.partition.test)
        result = {**packed(report), "model_gain": fitted.importance(), "factors": len(selection.specs)}
        with self.lock:
            return self.known.setdefault(key, result)

    def ids(self, keys):
        return self.score(pipeline.factors(extra=[pipeline.Factor(key, self.panels.sources[key]) for key in keys]))

    def every(self, keys):
        """The fixed model on all of `keys`, however many (`union-all`, `brute-all`)."""
        keys, rows = sorted(keys), list(self.partition.train)
        target = self.target[rows]
        eligible = np.isfinite(target)
        counts = eligible.sum(axis=1)
        sums = np.where(eligible, target, 0).sum(axis=1)
        mean = np.divide(sums, counts, out=np.zeros_like(sums), where=counts != 0)
        labels = (target - mean[:, None])[eligible]

        def blocks():
            for start in range(0, len(keys), BLOCK):
                with ThreadPoolExecutor(self.panels.workers) as pool:
                    columns = list(pool.map(lambda key: self.panels.values(key)[rows][eligible], keys[start:start + BLOCK]))
                yield np.stack(columns, axis=-1)

        booster = fit_blocks(self.model.params, blocks(), labels)
        gain = booster.feature_importance(importance_type="gain")
        used = np.flatnonzero(booster.feature_importance(importance_type="split"))
        test = {i: self.panels.test_values(keys[i]) for i in used}
        daily = []
        for position, row in enumerate(self.panels.test_rows):
            features = np.zeros((len(self.data.tickers), len(keys)))
            for i, values in test.items():
                features[:, i] = values[position]
            prediction = booster.predict(features, num_threads=1)
            daily.append({"date": self.data.market.dates[row],
                          **score_day(prediction, self.data.market.target[row], self.data.market.size[row])})
        return {**packed(pipeline.Report(daily)), "factors": len(keys),
                "model_gain": {keys[i]: float(gain[i] / gain.sum()) for i in used}}

    def oracle(self):
        """C4: the true target as the factor, through the same portfolio on the same days."""
        oracle = pipeline.FactorSet((pipeline.Factor("oracle", "the true target"),), "direct")
        X = pipeline.Features(self.data, self.target[..., None], oracle)
        fitted = pipeline.train(X, self.target, self.partition, fixed_model=self.model)
        return packed(pipeline.evaluate(fitted, X, self.data, self.partition.test))

    def alone(self, key):
        """One factor traded as given, no model: its mean daily PnL and rank IC on development and on test days."""
        development = self.panels.development
        periods = {"development": (self.panels.development_values(key), development.market,
                                   development.rows[:self.panels.first_test]),
                   "test": (self.panels.test_values(key), self.data.market, self.panels.test_rows)}
        result = {}
        for label, (values, market, rows) in periods.items():
            days = [score_day(values[i], market.target[row]) for i, row in enumerate(rows)]
            ranks = [day["rank_ic"] for day in days if day["rank_ic"] is not None]
            result[label] = {"pnl_bps": float(np.mean([day["pnl_bps"] for day in days])),
                             "rank_ic": float(np.mean(ranks)) if ranks else None, "days_ranked": len(ranks)}
        return result


def reproduce(slate, manifests, panels, model, workers):
    """{cell id or name: recomputed minus recorded development CV}, on this machine: every cell's final set and the sets
    the rules compare agents with."""
    development, windows = panels.development, folds_for(panels.development)

    def one(cell):
        run = manifests[cell["manifest"]]["runs"][cell["run"]]
        selection = pipeline.factors(extra=[pipeline.Factor(key, panels.sources[key]) for key in run["final_set"]])
        values = np.stack([panels.development_values(spec.id) for spec in selection.specs], axis=-1)
        X = pipeline.Features(development, values, selection)
        return cell["id"], cv(X, development, model, windows)["pnl_bps"] - run["cv"]["pnl_bps"]

    def compared(name):
        daily = development_cv(panels, model, windows, sets[name])
        recorded = slate["development_cv"][name]
        return name, float(np.mean([day["pnl_bps"] for day in daily]) - np.mean([day["pnl_bps"] for day in recorded]))

    sets = compared_sets(slate["references"], panels.sources)
    with ThreadPoolExecutor(workers) as pool:
        return {**dict(pool.map(one, slate["cells"])), **dict(pool.map(compared, COMPARED))}


def broken_machine(records, keys, days):
    """A message when factors fail on the test days in a pattern that points at the machine, else None."""
    by_day = Counter(date for key in keys for date in records.get(key, {}).get("raised", ()))
    share = sum(by_day.values()) / (len(keys) * len(days))
    worst = max(by_day.values(), default=0) / len(keys)
    differs = sum(bool(records.get(key, {}).get("differs")) for key in keys) / len(keys)
    if share > MAX_FAILED or worst > MAX_FAILED_ONE_DAY or differs > MAX_FAILED:
        return (f"{share:.2%} of factor-days failed, {worst:.1%} of the factors on the worst day, and {differs:.1%} "
                "differed between two runs. That is the machine, not the factors; no score was computed")
    return None


@contextmanager
def release_all(output, sha256, slate_path, manifests, sealed, root=ROOT):
    """`release` for the slate, plus a receipt beside every manifest so that none can be scored again."""
    if not sealed:
        with release(output, sha256):
            yield
        return
    receipts = {Path(root) / Path(path).parent / f".sealed-{digest}.json": digest for path, digest in manifests.items()}
    for receipt in receipts:
        if receipt.exists():
            prior = json.loads(receipt.read_text())
            if prior["published"] or Path(prior["output"]).exists():
                raise ValueError(f"A manifest of this slate has already published its sealed scores: {receipt}")
    with release(output, sha256, slate_path.resolve().parent / f".sealed-{sha256}.json"):
        for receipt, digest in receipts.items():
            write_json(receipt, {"sha256": digest, "output": str(output.resolve()), "published": False, "slate": sha256})
        yield
        for receipt, digest in receipts.items():
            write_json(receipt, {"sha256": digest, "output": str(output.resolve()), "published": True, "slate": sha256})


def score_slate(slate, manifests, scorer, workers):
    """Every set, reference and factor of the slate, on the test days."""
    def cell_scores(cell):
        run = manifests[cell["manifest"]]["runs"][cell["run"]]
        sets = {"final_set": run["final_set"], "pool": run["pool"], **cell["extra_sets"]}
        return {**{key: cell[key] for key in ("id", "experiment", "trial", "family", "model", "design", "n", "seed")},
                "scores": {label: scorer.ids(keys) for label, keys in sets.items()}}

    references = slate["references"]
    with ThreadPoolExecutor(workers) as pool:
        scored = list(pool.map(cell_scores, slate["cells"]))
        alone = dict(zip(references["union-all"] + references["brute-all"],
                         pool.map(scorer.alone, references["union-all"] + references["brute-all"])))
    return {
        "baselines": {name: scorer.score(pipeline.factors(baseline=name)) for name in BASELINES},
        "references": {"oracle": scorer.oracle(), "union-32": scorer.ids(references["union-32"]),
                       "brute-32": scorer.ids(references["brute-32"]), "union-all": scorer.every(references["union-all"]),
                       "brute-all": scorer.every(references["brute-all"])},
        "cells": scored, "factors": alone,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m score.score_slate")
    parser.add_argument("--slate", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path, help="Factor values; keep it between a crash and the next start")
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepare-only", action="store_true", help="Development values and the machine check, then stop")
    source.add_argument("--rehearse-from", help="First test session inside the development store")
    source.add_argument("--oos", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--worker-command", type=json.loads, help="Sandboxed factor-worker argv as a JSON array")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE, help="Largest accepted difference of a recomputed CV")
    parser.add_argument("--accept-failures", action="store_true", help="Score although many factors failed; recorded")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        slate, manifests = load_slate(args.slate, args.sha256, args.root)
        development = pipeline.load_data("dev", root=args.development, verify=True)
        model = FixedModel()
        if (development.market.id, model.id) != (slate["data_id"], slate["model_id"]):
            raise ValueError("Scoring inputs differ from the trial inputs")
        command = args.worker_command or sandbox.worker_command(
            [args.development, args.output.resolve().parent, *([args.oos] if args.oos else [])])
        if args.oos and not command:
            raise ValueError("Real OOS requires an isolated worker command")
        panels = Panels(development, args.cache, worker_command=command, workers=args.workers)
        panels.add({key: code for manifest in manifests.values() for key, code in manifest["factors"].items()})
        panels.add({factor_id(code): code for code in brute_factors().values()})
        panels.add({spec.id: spec.source for name in BASELINES for spec in pipeline.factors(baseline=name).specs})
        union, grid = slate["references"]["union-all"], slate["references"]["brute-all"]
        wanted = sorted({*union, *grid, *(spec.id for name in BASELINES for spec in pipeline.factors(baseline=name).specs)})
        panels.prepare(wanted, "development", progress=200)
        differences = reproduce(slate, manifests, panels, model, args.workers)
        worst = max(differences, key=lambda key: abs(differences[key]))
        print(f"development CV of {len(differences)} sets recomputed; largest difference {differences[worst]:+.2e} ({worst})")
        if abs(differences[worst]) > args.tolerance:
            raise ValueError(f"This machine does not reproduce the archived development scores: {worst} differs by "
                             f"{differences[worst]:+.4f} bps a day. The sealed store was not opened")
        if args.prepare_only:
            return 0

        if args.oos:
            if development.market.stores[0].split != "development" or (
                development.days[0], development.days[-1]) != (DEV_FIRST, DEV_LAST):
                raise ValueError("Real OOS requires the full development store")
            oos = pipeline.load_data("oos", root=args.oos, development=development, verify=True)
            data, first_test = pipeline.from_market(oos.market), len(development.days)
        else:
            data = development
            if args.rehearse_from not in data.days:
                raise ValueError("Rehearsal start must be a full session in the development store")
            first_test = data.days.index(args.rehearse_from)
        if first_test == 0:
            raise ValueError("Scoring needs at least one earlier training session")
        partition = pipeline.split(data.days, train_end=data.days[first_test - 1], test_start=data.days[first_test])
        with release_all(args.output, args.sha256, args.slate,
                         {item["path"]: item["sha256"] for item in slate["manifests"]}, bool(args.oos), args.root):
            if args.oos:
                Runner(data.market, args.cache / "unused", worker_command=command).verify_isolation(
                    [store.root / name for store in data.market.stores for name in store.checksums])
            panels.attach(data, first_test)
            panels.prepare(wanted, "test", progress=200)
            problem = broken_machine(panels.records.get("test", {}), wanted, data.days[first_test:])
            if problem and not args.accept_failures:
                raise ValueError(problem)
            result = score_slate(slate, manifests, Scorer(panels, data, model, partition), args.workers)
            write_json(args.output, {
                "version": 2, "slate_sha256": args.sha256, "rehearsal": not args.oos, "market_id": data.market.id,
                "policy": slate["policy"], "accepted_failures": problem,
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                                "lightgbm": lgb.__version__, "machine": platform.machine(), "system": platform.platform(),
                                "largest_cv_difference": differences[worst], "tolerance": args.tolerance},
                "split": {"train": [data.days[i] for i in partition.train], "test": [data.days[i] for i in partition.test]},
                "problems": panels.records, **result,
            })
        print(args.output)
        return 0
    except (KeyError, ValueError, OSError) as exc:
        print(f"score slate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
