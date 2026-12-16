"""Factor values for the one scoring pass: one file per factor, computed in parallel, resumable.

A cube of every factor (about 6,700) does not fit in memory, so a factor's values live in a file and a set is
assembled only when it is scored. Two kinds of panel:

- **development**: every development session, computed on the development store alone (no sealed data is needed,
  so it can be prepared days before the unseal). Where a trial already cached the same factor, that file is used.
- **test**: the sealed sessions, or the last development sessions in a rehearsal.

**What happens when a factor fails** (POLICY; fixed before the sealed window is opened, part of the registration).
The trials' rule, "any error refuses the factor", would let one bad day of one factor abort the whole pass.

| event | rule |
|---|---|
| the code raises or runs over the CPU limit on a day | the factor is missing on that day, and only there |
| its output changes when bars after the cutoff change, or between two runs, on a sampled test day | the factor is missing on every test day and listed |
| the same on a sampled development day | the values are kept and the factor is listed: the trial had accepted it |
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

from qrbase.artifacts import digest
from qrbase.runner import SCHEMA, FactorError, Runner, factor_id, scan

POLICY = {
    "version": 1,
    "cpu_seconds_per_day": 60,
    "raises_or_runs_over_on_a_day": "missing for that factor on that day only",
    "output_differs_on_a_test_day": "missing for that factor on every test day, and listed",
    "output_differs_on_a_development_day": "kept, and listed",
    "sampled_days_for_the_difference_check": 5,
}


def sample_rows(source, rows):
    """The same seeded draw as Runner.run: five days, fixed by the factor's own code."""
    rng = np.random.default_rng(int(factor_id(source)[:16], 16))
    return sorted(rng.choice(rows, size=min(POLICY["sampled_days_for_the_difference_check"], len(rows)),
                             replace=False).tolist())


def run_days(runner, source, rows, *, perturb=False):
    """({row: values}, {row: message}). A worker that fails is replaced before the next day."""
    done, failed, queue = {}, {}, list(rows)
    while queue:
        row = None
        try:
            with runner.worker(source) as worker:
                while queue:
                    row = queue.pop(0)
                    done[row] = runner._day(worker, row, perturb=perturb)
        except FactorError as exc:
            if row is None:                        # the worker never started, so no later day can run either
                failed.update({later: f"did not start: {exc}"[:200] for later in queue})
                break
            failed[row] = str(exc)[:200]
    return done, failed


def tolerant(runner, source, rows):
    """(values, record): every day that runs, and what went wrong. Nothing raises for the factor's own faults.

    `record["raised"]` is {date: message}; `record["differs"]` lists sampled days on which a second run, with the
    bars after the cutoff overwritten, gave other values or failed."""
    scan(source)
    market, rows = runner.market, tuple(rows)
    done, failed = run_days(runner, source, rows)
    values = np.full((len(rows), len(runner.columns)), np.nan)
    for i, row in enumerate(rows):
        if row in done:
            values[i] = done[row]
    sample = [row for row in sample_rows(source, rows) if row in done]
    again, refused = run_days(runner, source, sample, perturb=True)
    differs = [market.dates[row] for row in sample
               if row in refused or not np.array_equal(done[row], again[row], equal_nan=True)]
    record = {}
    if failed:
        record["raised"] = {market.dates[row]: message for row, message in failed.items()}
    if differs:
        record["differs"] = differs
    return values, record


class Panels:
    """Values of any factor by ID. `development` is the development data; `data` is the data the pass scores
    (the same object in a rehearsal, the development store followed by the sealed store otherwise)."""

    def __init__(self, development, cache, *, worker_command=None, workers=4, cpu_seconds=POLICY["cpu_seconds_per_day"]):
        self.development, self.cache, self.workers = development, Path(cache), workers
        self.worker_command, self.cpu_seconds = worker_command, cpu_seconds
        self.sources, self.records = {}, {}
        self._development = Runner(development.market, self.cache / "factors", timeout=cpu_seconds,
                                   worker_command=worker_command)
        self._test = None

    def add(self, sources):
        """{factor ID: code} of factors this pass may ask for."""
        for key, source in sources.items():
            if key != factor_id(source):
                raise ValueError(f"Factor code does not match its ID: {key}")
            self.sources[key] = source

    # --- development days -------------------------------------------------------------------------

    def _file(self, kind, key, market, rows):
        name = digest([kind, SCHEMA, key, market.id, rows, self.cpu_seconds, sys.version_info[:3],
                       np.__version__, pd.__version__])
        return self.cache / "panels" / f"{name}.npz"

    def _saved(self, path, compute):
        if path.is_file():
            with np.load(path) as stored:
                return stored["values"], json.loads(str(stored["record"]))
        values, record = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            np.savez_compressed(stream, values=values, record=json.dumps(record))
        os.replace(stream.name, path)
        return values, record

    def development_values(self, key):
        """(development session x security) values. Reads the trials' cache when it has the factor."""
        rows, source = self.development.rows, self.sources[key]
        path = self._file("development", key, self.development.market, rows)
        if not path.is_file():
            try:
                return self._development.run(source, rows=rows)
            except FactorError:
                pass                                # the per-day route below says which days, and why
        values, record = self._saved(path, lambda: tolerant(self._development, source, rows))
        if record:
            self.records.setdefault("development", {})[key] = record
        return values

    # --- test days --------------------------------------------------------------------------------

    def attach(self, data, first_test):
        """From here on `values` covers `data`: development sessions before `first_test`, test sessions after."""
        if data.days[:first_test] != self.development.days[:first_test]:
            raise ValueError("The training sessions must be the development sessions")
        self.data, self.first_test = data, first_test
        self.test_rows = data.rows[first_test:]
        self._test = Runner(data.market, self.cache / "unused", timeout=self.cpu_seconds,
                            worker_command=self.worker_command)
        index = {sid: i for i, sid in enumerate(data.market.sids)}
        self.columns = [index[sid] for sid in self.development.market.sids]

    def test_values(self, key):
        source = self.sources[key]
        values, record = self._saved(self._file("test", key, self.data.market, self.test_rows),
                                     lambda: tolerant(self._test, source, self.test_rows))
        if record:
            self.records.setdefault("test", {})[key] = record
        if record.get("differs"):
            return np.full_like(values, np.nan)
        return values

    def values(self, key):
        """(session x security) values over every session of `data`, training sessions from the development panel."""
        train = np.full((self.first_test, len(self.data.market.sids)), np.nan)
        train[:, self.columns] = self.development_values(key)[:self.first_test]
        return np.concatenate([train, self.test_values(key)])

    # --- all at once ------------------------------------------------------------------------------

    def prepare(self, keys, kind, progress=None):
        """Compute and store the panels of `keys`; a later call finds them on disk."""
        one = {"development": self.development_values, "test": self.test_values}[kind]
        keys = list(keys)
        with ThreadPoolExecutor(self.workers) as pool:
            for number, _ in enumerate(pool.map(lambda key: one(key) is None, keys), start=1):
                if progress and (number % progress == 0 or number == len(keys)):
                    print(f"{kind}: {number}/{len(keys)} factors", flush=True)
