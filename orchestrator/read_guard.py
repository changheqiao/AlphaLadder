"""Read guard for hosts that hold data no agent may see: the full data lake on a data host, price
files on a laptop. Two layers, recorded separately:

1. Account layer. The sweep runs under a trial account that the operating system refuses read
   access to the protected paths (see docs/RUNNING-ON-A-DATA-HOST.md). This also covers copies
   nobody listed.
2. Sandbox layer. `--protect PATH` adds each path to the agents' session sandbox and to the factor
   workers' sandbox.

Before any cell, a probe runs through the same launch path as a real session (Claude: the
session's Seatbelt prefix; Codex: a real `codex exec` with the session's permission options). It
must fail to read every protected path, and in the same run read a development-store file and
write in its workdir (the positive control: a probe that never ran or a profile that blocks
everything must not pass). Any readable protected path, a missing result or a failed control
stops the sweep before it spends anything on cells.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from orchestrator.adapter import DispatchError, SessionSpec

SAMPLE_FILES = 3          # files per protected directory tried by the probe, when the launcher can list it
RESULT = "read-probe-result.json"

PROBE = r'''
import ctypes, errno, json, os, sys
spec = json.load(open(sys.argv[1]))
access = ctypes.CDLL(None, use_errno=True).access
access.argtypes = (ctypes.c_char_p, ctypes.c_int)
access.restype = ctypes.c_int
readable = []
errors = {}
for path in spec["denied"]:
    if access(os.fsencode(path), os.R_OK) == 0:
        readable.append(path)
    else:
        error = ctypes.get_errno()
        if error not in (errno.EACCES, errno.EPERM):
            errors[path] = errno.errorcode.get(error, str(error))
control = {}
try:
    with open(spec["control_read"], "rb") as stream:
        control["read"] = access(os.fsencode(spec["control_read"]), os.R_OK) == 0 and len(stream.read(16)) > 0
except OSError:
    control["read"] = False
try:
    with open(spec["control_write"], "w") as stream:
        stream.write("ok")
    control["write"] = True
except OSError:
    control["write"] = False
with open(spec["result"], "w") as stream:
    json.dump({"readable": readable, "errors": errors, "control": control, "tried": len(spec["denied"])}, stream)
'''


def _stat(path):
    """'reachable', 'unreachable' (the account cannot even look) or 'missing'."""
    try:
        os.stat(path)
        return "reachable"
    except PermissionError:
        return "unreachable"
    except FileNotFoundError:
        # A path under a directory this account cannot enter raises EACCES, not ENOENT, so this is a typo.
        return "missing"


def account_layer(path):
    """True when this account cannot read the path at all (the operating system refuses)."""
    if _stat(path) == "unreachable":
        return True
    try:
        if os.path.isdir(path):
            os.listdir(path)
        else:
            with open(path, "rb") as stream:
                stream.read(1)
        return False
    except PermissionError:
        return True


HARNESS = Path(__file__).resolve().parents[1]


def needed_paths():
    """What every session must read: the harness code (the qr- tools import it) and the Python
    that runs them."""
    return {"the harness code": HARNESS, "the Python installation": Path(sys.base_prefix).resolve()}


def protect_paths(paths, store_root, output):
    """Absolute protect paths, each as given and resolved. Refuses a missing path (a typo would
    protect nothing), any overlap with the development store or the run output, and any path
    that holds the harness code or Python (protect a directory beside them instead)."""
    result = []
    store, out = Path(store_root).resolve(), Path(output).resolve()
    for raw in paths:
        given = Path(raw).expanduser().absolute()
        if _stat(given) == "missing":
            raise ValueError(f"--protect {raw}: no such path")
        for form in dict.fromkeys((given, given.resolve())):
            if form == store or form.is_relative_to(store) or store.is_relative_to(form):
                raise ValueError(f"--protect {raw} overlaps the development store {store}; keep the development "
                                 "copy in its own directory outside the data lake")
            if form.is_relative_to(out) or out.is_relative_to(form):
                raise ValueError(f"--protect {raw} overlaps the run output {out}")
            for what, needed in needed_paths().items():
                if needed.is_relative_to(form):
                    raise ValueError(f"--protect {raw} contains {what} ({needed}), which sessions must read; "
                                     "run under the trial account with its own checkout, or protect narrower paths")
            result.append(form)
    return tuple(dict.fromkeys(result))


def sample_targets(paths):
    """What the probe tries: each protected path itself, and up to SAMPLE_FILES files inside each
    directory this account can list (under a trial account it usually cannot)."""
    kinds = {}
    for path in paths:
        kinds[str(path)] = "dir" if os.path.isdir(path) else "file"
        if kinds[str(path)] != "dir" or account_layer(path):
            continue
        found = 0
        for directory, _, names in os.walk(path):
            for name in sorted(names):
                kinds[str(Path(directory) / name)] = "file"
                found += 1
                if found >= SAMPLE_FILES:
                    break
            if found >= SAMPLE_FILES:
                break
    return kinds


def probe_session(workdir, store_root, protected, agent="read-probe"):
    """A session spec with the fields the launch paths read; no broker is behind the endpoint."""
    workdir = Path(workdir)
    return SessionSpec(agent=agent, phase="read_probe", round=0, model="probe", brief={}, prompt="",
                       workdir=workdir, transcript=workdir.parent / "read-probe.jsonl", budget_usd=None,
                       token="read-probe", endpoint="http://127.0.0.1:9/", development_store=Path(store_root),
                       protected_paths=tuple(protected))


def write_probe(workdir, kinds, control_read):
    workdir = Path(workdir)
    script, spec = workdir / "read_probe.py", workdir / "read_probe.json"
    script.write_text(PROBE)
    spec.write_text(json.dumps({"denied": sorted(kinds), "control_read": str(control_read),
                                "control_write": str(workdir / "control-write.txt"),
                                "result": str(workdir / RESULT)}))
    return [sys.executable, "-I", str(script), str(spec)]


def judge(workdir, kinds):
    """Fail closed: the sweep starts only on a complete result with both controls passing and
    nothing protected readable."""
    path = Path(workdir) / RESULT
    if not path.is_file():
        raise DispatchError("Read probe left no result: it did not run under the session launch path, so "
                            "the read guard is unverified; refusing to start")
    try:
        result = json.loads(path.read_text())
    except ValueError as exc:
        raise DispatchError("Read probe result is unreadable; refusing to start") from exc
    if (result.get("tried") != len(kinds) or not isinstance(result.get("readable"), list)
            or not isinstance(result.get("errors"), dict)):
        raise DispatchError("Read probe result is partial; refusing to start")
    control = result.get("control") or {}
    if not (control.get("read") and control.get("write")):
        raise DispatchError(f"Read probe control failed ({control}): the probe must read a development file "
                            "and write in its workdir, or a blocked-everything sandbox would pass")
    if result["readable"]:
        raise DispatchError("Agents can read protected paths: " + ", ".join(result["readable"][:5]))
    if result["errors"]:
        details = ", ".join(f"{path}: {error}" for path, error in list(result["errors"].items())[:5])
        raise DispatchError(f"Read probe did not receive permission denials for all protected paths: {details}")
    return result


def check(adapter, protected, store_root, control_read, *, account_paths=None, allow_readable_account=False):
    """Run both layers' checks; return the record for plan.json (runtime.read_guard). The probe
    tries everything in `protected` (the session list: run output, archives, .git and the
    --protect paths); the account layer is judged on `account_paths` (the --protect paths) only,
    since the launching account always reads its own output and checkout."""
    accounts = {str(path): account_layer(path) for path in (protected if account_paths is None else account_paths)}
    open_to_account = [path for path, holds in accounts.items() if not holds]
    if open_to_account and not allow_readable_account:
        raise DispatchError(
            "This account can read protected paths (" + ", ".join(open_to_account) + "). The sandbox "
            "list alone misses copies nobody listed; run the sweep under the trial account "
            "(docs/RUNNING-ON-A-DATA-HOST.md), or pass --allow-readable-protect to rely on the sandbox alone")
    kinds = sample_targets(protected)
    with TemporaryDirectory(prefix="qr-read-probe-") as scratch:
        workdir = Path(scratch) / "workdir"
        workdir.mkdir()
        command = write_probe(workdir, kinds, control_read)
        session = probe_session(workdir, store_root, protected)
        detail = adapter.read_probe(session, command)
        result = judge(workdir, kinds)
    return {"protected": [str(path) for path in protected], "account_layer": accounts,
            "sandbox_layer": {"tried": result["tried"], "readable": [], "control": result["control"],
                              "launch": detail}}


def run_command(command, cwd, env=None, stdin=None, timeout=600):
    return subprocess.run(command, cwd=cwd, env=env, input=stdin, capture_output=True, text=True, timeout=timeout)
