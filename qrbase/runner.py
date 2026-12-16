"""Factor validation, deadline-bounded workers and content-addressed Parquet cache."""
import ast
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import psutil
import pandas as pd

from qrbase.artifacts import digest, json_bytes

SCHEMA = 2
MAX_SOURCE = 64 * 1024
MAX_MESSAGE = 4 * 1024 * 1024
ALLOWED_IMPORTS = {
    "__future__", "bisect", "collections", "datetime", "decimal", "fractions", "functools",
    "heapq", "itertools", "math", "numbers", "numpy", "operator", "pandas", "re", "statistics",
    "time", "typing",
}
BLOCKED = {
    "open", "input", "eval", "exec", "compile", "globals", "locals", "vars", "dir", "getattr",
    "setattr", "delattr", "breakpoint", "help", "load", "save", "savez", "savez_compressed",
    "loadtxt", "savetxt", "genfromtxt", "memmap", "fromfile", "tofile", "DataSource",
    "ExcelFile", "ExcelWriter", "HDFStore", "query", "ctypes", "show_config",
    "to_csv", "to_excel", "to_feather", "to_hdf", "to_html", "to_json", "to_latex",
    "to_markdown", "to_orc", "to_parquet", "to_pickle", "to_sql", "to_stata", "to_xml",
    # Found in review: these reach files or interpreter internals through strings or C readers.
    # The scan is only a first filter; the real guard is the OS sandbox in qrbase/sandbox.py.
    "attrgetter", "methodcaller", "ctypeslib", "fromregex", "open_memmap", "memory_map",
    "f2py", "get_handle", "pyarrow",
}


class FactorError(ValueError):
    pass


def scan(source):
    if not isinstance(source, str) or len(source.encode()) > MAX_SOURCE:
        raise FactorError("Factor source must be Python text up to 64 KiB")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        raise FactorError("Invalid factor source") from exc
    if not any(isinstance(node, ast.FunctionDef) and node.name == "factor" for node in tree.body):
        raise FactorError("Define factor(day) at module scope")
    for node in ast.walk(tree):
        names = []
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if getattr(node, "level", 0) or any(
                not m or m.split(".")[0] not in ALLOWED_IMPORTS or any(part.startswith("_") for part in m.split(".") if part != "__future__")
                for m in modules
            ):
                raise FactorError("Factor imports must come from the supported math and data modules")
            if isinstance(node, ast.ImportFrom):
                names.extend(a.name for a in node.names)
        if isinstance(node, ast.Name):
            names.append(node.id)
        if isinstance(node, ast.Attribute):
            names.append(node.attr)
        if any(n in BLOCKED or n == "*" or n.startswith(("__", "read_")) for n in names):
            raise FactorError("Factor uses an unsupported file, network or interpreter operation")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise FactorError("Factor attributes must be public")


def factor_id(source):
    return hashlib.sha256(source.encode()).hexdigest()


class Pipe:
    def __init__(self, process):
        self.process = process
        self.reader = process.stdout.fileno()
        self.writer = process.stdin.fileno()
        self.buffer = bytearray()
        self.check = None   # called while waiting; raises when the factor's CPU time is over its limit
        os.set_blocking(self.reader, False)
        os.set_blocking(self.writer, False)

    def wait(self, readers, writers, deadline):
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise FactorError("Factor worker exceeded its wall-clock time limit")
            if any(select.select(readers, writers, [], min(remaining, 0.25))):
                return
            if self.check is not None:
                self.check()

    def send(self, value, deadline, array=None):
        for frame in (json_bytes(value) + b"\n", array):
            if frame is None:
                continue
            payload = memoryview(frame).cast("B")
            while payload:
                self.wait([], [self.writer], deadline)
                payload = payload[os.write(self.writer, payload):]

    def receive(self, deadline):
        while b"\n" not in self.buffer:
            self.wait([self.reader], [], deadline)
            chunk = os.read(self.reader, 65536)
            if not chunk or len(self.buffer) + len(chunk) > MAX_MESSAGE:
                raise FactorError("Factor worker exited or returned an oversized reply")
            self.buffer.extend(chunk)
        index = self.buffer.index(b"\n")
        try:
            response = json.loads(self.buffer[:index])
        except ValueError as exc:
            raise FactorError("Invalid factor worker protocol") from exc
        del self.buffer[:index + 1]
        if not isinstance(response, dict):
            raise FactorError("Invalid factor worker response")
        if response.get("error"):
            raise FactorError(str(response["error"])[:350])
        return response


def cpu_seconds(pid):
    """User plus system CPU time of a process, which machine load does not inflate."""
    try:
        times = psutil.Process(pid).cpu_times()
    except psutil.Error as exc:
        raise FactorError("Factor worker exited") from exc
    return times.user + times.system


class Runner:
    """`timeout` is the CPU-time limit per day: a factor is refused for its own cost, never because
    the machine is busy. Wall time is only a backstop (six times the limit) against a factor that
    blocks without computing; sending it the data does not count against the CPU limit."""

    def __init__(self, market, cache, *, timeout=10, worker_command=None):
        self.market, self.cache, self.timeout = market, Path(cache), timeout
        self.wall_timeout = 6 * timeout
        self.worker_command = worker_command
        self.columns = {ticker: i for i, ticker in enumerate(market.sids)}

    @contextmanager
    def _process(self):
        with tempfile.TemporaryDirectory(prefix="qr-factor-") as workdir:
            env = {
                "PATH": os.defpath, "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            command = self.worker_command or [sys.executable, "-m", "qrbase.factor_worker"]
            with subprocess.Popen(
                command, cwd=workdir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, start_new_session=True,
            ) as process:
                pipe = Pipe(process)
                try:
                    yield pipe
                except (BrokenPipeError, OSError) as exc:
                    raise FactorError("Factor worker communication failed") from exc
                finally:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except PermissionError:
                        if process.poll() is None:
                            process.kill()

    @contextmanager
    def worker(self, source):
        with self._process() as pipe:
            deadline = time.monotonic() + self.wall_timeout + 15
            pipe.send({"source": source}, deadline)
            if pipe.receive(deadline).get("ready") is not True:
                raise FactorError("Factor worker failed to load the source")
            yield pipe

    def verify_isolation(self, paths):
        with self._process() as pipe:
            deadline = time.monotonic() + self.wall_timeout + 15
            pipe.send({"probe": [str(path) for path in paths]}, deadline)
            if pipe.receive(deadline).get("readable") != []:
                raise FactorError("Factor worker can open protected store files")

    def _day(self, pipe, row, *, perturb=False):
        deadline = time.monotonic() + self.wall_timeout
        start = cpu_seconds(pipe.process.pid)

        def check():
            used = cpu_seconds(pipe.process.pid) - start
            if used > self.timeout:
                raise FactorError(f"Factor exceeded its CPU time limit on {self.market.dates[row]} "
                                  f"({used:.1f} s, limit {self.timeout:g} s)")

        pipe.check = check
        section = self.market.cross_section(row)
        columns = {ticker: self.columns[sid] for ticker, sid in zip(section["tickers"], self.market.security_ids(row))}
        pipe.send(section, deadline)
        while True:
            result = pipe.receive(deadline)
            if "values" in result:
                check()
                pipe.check = None
                values = result["values"]
                array = np.full(len(self.columns), np.nan)
                if not isinstance(values, dict) or set(values) - set(section["tickers"]):
                    raise FactorError("Invalid factor cross section")
                for ticker, value in values.items():
                    if type(value) not in (int, float) or not np.isfinite(value):
                        raise FactorError("Invalid factor value")
                    array[columns[ticker]] = value
                return array
            for date, tickers, array in self.market.bars_for(
                result.get("request"), row, result.get("lookback", 0), perturb=perturb
            ):
                array = np.ascontiguousarray(array)
                pipe.send(
                    {"date": date, "tickers": tickers, "bytes": array.nbytes,
                     "shape": array.shape, "dtype": array.dtype.str},
                    deadline, array,
                )
            pipe.send({"end": True}, deadline)

    def run(self, source, *, rows=None, cached=True):
        scan(source)
        rows = self.market.scoring_rows if rows is None else tuple(rows)
        if not rows or rows != tuple(sorted(set(rows))) or rows[0] < 0 or rows[-1] >= len(self.market.dates):
            raise ValueError("Factor rows must be nonempty, unique and in chronological order")
        code_id = factor_id(source)
        key = digest([SCHEMA, code_id, self.market.id, rows, sys.version_info[:3], np.__version__, pd.__version__])
        path = self.cache / f"{key}.parquet"
        if cached and path.is_file():
            frame = pd.read_parquet(path)
            return frame["value"].to_numpy().reshape(len(rows), len(self.columns))

        rng = np.random.default_rng(int(code_id[:16], 16))
        sample = sorted(rng.choice(rows, size=min(5, len(rows)), replace=False).tolist())
        with self.worker(source) as original, self.worker(source) as perturbed:
            for row in sample:
                expected = self._day(original, row)
                actual = self._day(perturbed, row, perturb=True)
                if not np.array_equal(expected, actual, equal_nan=True):
                    raise FactorError(f"Lookahead or nondeterministic output on {self.market.dates[row]}")
        with self.worker(source) as worker:
            values = np.stack([self._day(worker, row) for row in rows])
        if cached:
            self.cache.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame({
                "date": np.repeat([self.market.dates[row] for row in rows], len(self.columns)),
                "ticker": np.tile(self.market.sids, len(rows)), "value": values.ravel(),
            })
            with tempfile.NamedTemporaryFile(dir=self.cache, suffix=".parquet") as temporary:
                frame.to_parquet(temporary.name, index=False)
                # The cache file must survive closure of the temporary writer.
                try:
                    os.link(temporary.name, path)
                except FileExistsError:
                    pass
        return values
