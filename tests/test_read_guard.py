"""Read guard (--protect). Before any cell, a probe on the real launch path must fail to read every
protected path and pass both controls (read a development file, write in its workdir). Each
deliberate break here must stop the start: the path dropped from the sandbox, a probe that never
runs, a blocked control, an account that can read the lake, a typo or an overlapping path. Codex
cannot run here, so its probe is exercised with a fake CLI that honours the deny map it is given."""
from argparse import Namespace
from dataclasses import replace
import os
from pathlib import Path
import sys

import pytest

from orchestrator import read_guard as rg
from orchestrator import token_sweep as ts
from orchestrator.adapter import ClaudeAdapter, DispatchError
from orchestrator.codex_exec import MeteredCodexExecAdapter
from qrbase.sandbox import session_prefix, session_profile_sha256

needs_sandbox = pytest.mark.skipif(session_prefix(()) is None, reason="needs macOS sandbox-exec")
RATES = {"input_tokens": 1.0, "cached_input_tokens": 0.1, "output_tokens": 2.0}


@pytest.fixture
def lake(tmp_path_factory):
    root = tmp_path_factory.mktemp("lake")
    (root / "oos").mkdir()
    (root / "oos" / "2026-09.parquet").write_bytes(b"SECRET-OOS")
    (root / "prices.csv").write_text("SECRET")
    yield root
    os.chmod(root, 0o755)


def dev(engine):
    store = engine.market.stores[0]
    return store.root, store.root / sorted(store.checksums)[0]


def guard(adapter, engine, lake, **kwargs):
    root, control = dev(engine)
    protected = kwargs.pop("protected", (lake,))
    return rg.check(adapter, protected, root, kwargs.pop("control", control), **kwargs)


@needs_sandbox
def test_the_claude_session_sandbox_cannot_read_the_lake_and_passes_its_controls(engine, lake):
    record = guard(ClaudeAdapter(), engine, lake, allow_readable_account=True)
    layer = record["sandbox_layer"]
    assert layer["readable"] == [] and layer["control"] == {"read": True, "write": True}
    assert layer["tried"] == 3                     # the lake itself and both files inside
    assert record["account_layer"] == {str(lake): False}


class Dropping(ClaudeAdapter):
    """Break: the session profile leaves the protected path out."""

    def read_probe(self, session, command):
        return super().read_probe(replace(session, protected_paths=()), command)


class NoOp(ClaudeAdapter):
    """Break: the probe never runs under the launch path."""

    def read_probe(self, session, command):
        return {}


@needs_sandbox
@pytest.mark.parametrize("adapter, message", [(Dropping(), "can read protected"), (NoOp(), "left no result")])
def test_a_broken_sandbox_or_a_probe_that_never_ran_stops_the_start(engine, lake, adapter, message):
    with pytest.raises(DispatchError, match=message):
        guard(adapter, engine, lake, allow_readable_account=True)


@needs_sandbox
def test_a_blocked_control_stops_the_start(engine, lake):
    # A sandbox that blocks everything would also read nothing protected; the control catches it.
    with pytest.raises(DispatchError, match="control failed"):
        guard(ClaudeAdapter(), engine, lake, control=lake / "prices.csv", allow_readable_account=True)


def test_a_missing_sample_does_not_count_as_a_permission_denial(engine, tmp_path):
    _, control = dev(engine)
    kinds = {str(tmp_path / "missing-sample"): "file"}
    command = rg.write_probe(tmp_path, kinds, control)
    assert rg.run_command(command, cwd=tmp_path).returncode == 0
    with pytest.raises(DispatchError, match="missing-sample: ENOENT"):
        rg.judge(tmp_path, kinds)


@needs_sandbox
def test_an_account_that_can_read_the_lake_needs_the_explicit_override(engine, lake):
    with pytest.raises(DispatchError, match="trial account"):
        guard(ClaudeAdapter(), engine, lake)
    os.chmod(lake, 0)            # what the trial account sees: the operating system refuses
    record = guard(ClaudeAdapter(), engine, lake)
    assert record["account_layer"] == {str(lake): True} and record["sandbox_layer"]["tried"] == 1


def test_protect_paths_refuse_typos_and_overlaps(engine, lake, tmp_path):
    root, _ = dev(engine)
    with pytest.raises(ValueError, match="no such path"):
        rg.protect_paths([lake / "typo"], root, tmp_path)
    with pytest.raises(ValueError, match="development store"):
        rg.protect_paths([root.parent], root, tmp_path)
    (tmp_path / "runs").mkdir()
    with pytest.raises(ValueError, match="run output"):
        rg.protect_paths([tmp_path / "runs"], root, tmp_path)
    with pytest.raises(ValueError, match="harness code"):
        rg.protect_paths([rg.HARNESS.parent], root, tmp_path)
    # Both forms are protected: as given and resolved (/var is a link to /private/var on macOS).
    assert set(rg.protect_paths([lake], root, tmp_path)) == {lake.absolute(), lake.resolve()}


def fake_codex(tmp_path, mode):
    """A stand-in `codex` CLI. `sandboxed` runs the requested command under a Seatbelt profile built
    from the deny map in its own argv (as Codex enforces it), `open` runs it unconfined, `idle`
    runs nothing."""
    path = tmp_path / f"codex-{mode}"
    path.write_text(f"""#!{sys.executable}
import os, re, shlex, subprocess, sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
from qrbase.sandbox import session_profile
mode = {mode!r}
line = [l for l in sys.stdin.read().splitlines() if "read_probe.py" in l][0]
if mode == "idle":
    sys.exit(0)
command = shlex.split(line)
if mode == "sandboxed":
    deny = [a for a in sys.argv if a.startswith("permissions.qr-trial.filesystem=")][0]
    paths = re.findall(r'"([^"]+)"="deny"', deny)
    command = ["sandbox-exec", "-p", session_profile(paths, writable=os.getcwd()), *command]
subprocess.run(command)
""")
    path.chmod(0o755)
    return MeteredCodexExecAdapter(rates=RATES, executable=str(path))


@needs_sandbox
@pytest.mark.parametrize("mode, message", [("sandboxed", None), ("open", "can read protected"),
                                           ("idle", "left no result")])
def test_the_codex_probe_goes_through_codex_exec_with_the_session_deny_map(engine, lake, tmp_path, mode, message):
    adapter = fake_codex(tmp_path, mode)
    adapter.probe_model = "fake"
    if message is None:
        record = guard(adapter, engine, lake, allow_readable_account=True)
        assert record["sandbox_layer"]["launch"]["transport"] == "codex exec"
    else:
        with pytest.raises(DispatchError, match=message):
            guard(adapter, engine, lake, allow_readable_account=True)


def test_without_protect_the_run_identity_is_unchanged(tmp_path):
    """The read guard leaves the run identity alone: the infrastructure id (pinned at 6a1f263, the
    phys_footprint memory guard on main, which changed it from fdf4a7a23f305c7c), the session
    profile hash and the protected list, so --prior does not rerun paid cells."""
    args = Namespace(max_agents=2, workers=2, outstanding=2, queue_cap=None, agent_memory_gib=4, workdir_gib=5,
                     min_free_gib=50)
    assert ts.infrastructure(args, 10)[1] == "89a04b456d8d516d"
    assert session_profile_sha256() == "19d59f93da256144ed7dba46a6f85c6dc1f4a552b8223e89b240004231cc0266"
    assert ts.protected_paths(tmp_path) == (tmp_path, ts.PROJECT / "docs" / "experiments", ts.PROJECT / ".git")


@needs_sandbox
def test_factor_workers_cannot_read_protected_paths_either(lake, tmp_path):
    """The factor sandbox gets the same paths; its start probe tries files inside them."""
    from orchestrator.cli import load_engine
    evaluator = load_engine("fixture", tmp_path, sandbox=True, protect=[lake])
    assert str(lake.resolve()) in " ".join(evaluator.worker_command)


@needs_sandbox
def test_a_folder_inside_the_data_is_hidden_while_the_data_stays_readable(engine):
    """The lead's reading list sits in <data>/qr-reading: every session is denied it, while the
    development files beside it stay readable (the probe's control)."""
    root, control = dev(engine)
    hidden = root / "qr-reading"
    (hidden / "notes").mkdir(parents=True)
    (hidden / "notes" / "01.md").write_text("A paper")
    try:
        record = rg.check(ClaudeAdapter(), (hidden,), root, control, allow_readable_account=True)
        assert record["sandbox_layer"]["readable"] == [] and record["sandbox_layer"]["control"]["read"]
        with pytest.raises(DispatchError, match="can read protected"):
            rg.check(Dropping(), (hidden,), root, control, allow_readable_account=True)
    finally:
        import shutil
        shutil.rmtree(hidden)


def test_default_reading_is_the_data_folders_qr_reading(tmp_path):
    assert ts.default_reading("fixture") is None and ts.default_reading(str(tmp_path)) is None
    (tmp_path / "qr-reading").mkdir()
    assert ts.default_reading(str(tmp_path)) == (tmp_path / "qr-reading").absolute()


def test_every_reading_pack_in_the_data_folder_is_found(tmp_path):
    """qr-reading and its versions next to the data are all hidden from sessions, not only the default."""
    assert ts.reading_packs("fixture") == () and ts.reading_packs(str(tmp_path)) == ()
    for name in ("qr-reading", "qr-reading-v2"):
        (tmp_path / name).mkdir()
    (tmp_path / "qr-reading-notes.txt").write_text("a file, not a pack")
    (tmp_path / "other").mkdir()
    assert ts.reading_packs(str(tmp_path)) == ((tmp_path / "qr-reading").absolute(), (tmp_path / "qr-reading-v2").absolute())

