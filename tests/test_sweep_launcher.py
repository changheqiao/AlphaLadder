"""The sweep launcher end to end with a fake adapter: infrastructure failure and rerun, spend cap,
disk check, and --prior with the same and with different infrastructure."""
import csv
import json
import os
from collections import namedtuple

import pytest

from orchestrator import token_sweep as ts
from orchestrator.adapter import ClaudeAdapter, FakeAdapter, SessionResult
from qrbase.sandbox import session_prefix
from orchestrator.token_sweep import PROTOCOL_SEEDS

SEED = str(PROTOCOL_SEEDS[0])
FACTOR = "def factor(day):\n    return {t: float(i) for i, t in enumerate(day.universe())}\n"


class LauncherAdapter(FakeAdapter):
    """Submits one factor and nominates it; writes a usage log like a metered session. The first
    `fail_first` sessions end with no model response, an infrastructure failure."""
    calls = 0
    fail_first = 0
    charged = 900

    def __init__(self, **kwargs):
        super().__init__(self._script)

    def check_ready(self, models):
        return {"fake": True}

    def probe(self, model):
        return True

    read_probe = ClaudeAdapter.read_probe        # the read guard's probe, under the session sandbox
    seen_protected = set()


    def _script(self, session, tool):
        path = session.workdir / "f.py"
        path.write_text(FACTOR)
        key = tool("submit", str(path), "--name", "rank", "--why", "Fixture.", "--wait")["factor_id"]
        tool("select", key)

    def run(self, session, request):
        type(self).calls += 1
        type(self).seen_protected.update(str(path) for path in session.protected_paths)
        session.transcript.with_name("token-usage.jsonl").write_text(
            json.dumps({"total_tokens": 10 * self.charged, "charged_tokens": self.charged}) + "\n")
        if type(self).calls <= self.fail_first:
            return SessionResult(session.transcript, status="no_model_response")
        return super().run(session, request)


@pytest.fixture
def launcher(engine, monkeypatch, tmp_path):
    LauncherAdapter.calls, LauncherAdapter.fail_first = 0, 0
    LauncherAdapter.seen_protected = set()
    monkeypatch.setattr(ts, "load_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(ts, "check_development", lambda evaluator: {"compared": 1, "mismatches": 0})
    monkeypatch.setattr(ts, "MeteredCodexExecAdapter", LauncherAdapter)

    def sweep(name, *extra):
        code = ts.main(["--data", "fixture", "--output", str(tmp_path), "--name", name, "--model", "fake",
                        "--seeds", SEED, "--order", "as_listed", "--token-budget", "1000",
                        "--breaker-wait", "0.01", "--min-free-gib", "0", *extra])
        root = tmp_path / "token-experiments" / name
        return code, root, json.loads((root / "progress.json").read_text())
    return sweep


def test_an_infrastructure_failure_pauses_probes_and_reruns_the_cell(launcher):
    LauncherAdapter.fail_first = 1
    code, root, progress = launcher("infra", "--arms", "1")
    assert code == 0 and progress["complete"]
    cell = f"n01-random_direction-s{SEED}"
    assert [a["status"] for a in progress["attempts"][cell]] == ["failed_infrastructure", "ok"]
    rows = list(csv.DictReader((root / "registry.csv").open()))
    assert [row["status"] for row in rows] == ["failed_infrastructure", "ok"]
    plan = json.loads((root / "plan.json").read_text())
    assert rows[-1]["infrastructure_id"] == plan["infrastructure_id"] and rows[-1]["busy_refusals"] == "0"
    ledger = json.loads((root / "ledger.json").read_text())
    assert ledger["this_experiment"]["sessions"] == 2 and ledger["charged_tokens_total"] == 1800


def test_the_spend_cap_stops_before_a_cell_that_could_pass_it(launcher):
    code, root, progress = launcher("cap", "--arms", "1", "2", "--spend-cap", "2500")
    assert code == 2 and progress["completed"] == [f"n01-random_direction-s{SEED}"]
    assert "spend cap" in progress["stopped"]


def test_low_disk_stops_the_sweep(launcher, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(ts.shutil, "disk_usage", lambda path: usage(1, 1, 1 << 30))
    code, root, progress = launcher("disk", "--arms", "1", "--min-free-gib", "50")
    assert code == 2 and progress["completed"] == [] and progress["stopped"].startswith("disk")


def test_prior_cells_are_skipped_only_on_the_same_infrastructure(launcher):
    _, first, _ = launcher("first", "--arms", "1")
    _, same, progress = launcher("same", "--arms", "1", "2", "--prior", str(first))
    plan = json.loads((same / "plan.json").read_text())
    assert progress["completed"] == [f"n02-random_direction-s{SEED}"] and plan["prior_spend"]["charged_tokens"] == 900
    _, other, progress = launcher("other", "--arms", "1", "--workers", "1", "--prior", str(first))
    plan = json.loads((other / "plan.json").read_text())
    assert progress["completed"] == [f"n01-random_direction-s{SEED}"]           # rerun under the new harness
    assert plan["prior_cells_rerun_for_other_infrastructure"] == [f"n01-s{SEED}"]
    # After the equivalence check, prior cells from other infrastructure may be reused on purpose.
    _, reuse, progress = launcher("reuse", "--arms", "1", "2", "--workers", "1", "--prior", str(first),
                                  "--reuse-prior-cells")
    assert progress["completed"] == [f"n02-random_direction-s{SEED}"]
    assert json.loads((reuse / "plan.json").read_text())["prior_cells_reused_across_infrastructure"] is True


def test_a_four_round_shared_board_sweep_runs_end_to_end(launcher):
    code, root, progress = launcher("collab", "--arms", "1", "2", "--rounds", "4", "--visibility", "shared_board",
                                    "--token-budget", "1800000", "--cached-weight", "0.1")
    assert code == 0 and progress["complete"]
    rows = list(csv.DictReader((root / "registry.csv").open()))
    assert {(row["rounds"], row["visibility"]) for row in rows} == {("4", "shared_board")}
    summary = json.loads((root / "trials" / f"n02-random_direction-s{SEED}" / "summary.json").read_text())
    assert summary["collaboration"]["visibility"] == "shared_board"
    assert len(summary["agents"]["r01"]["round_charged_tokens"]) == 4


def test_a_shared_design_needs_rounds(launcher, tmp_path):
    code = ts.main(["--data", "fixture", "--output", str(tmp_path), "--name", "x", "--model", "fake",
                    "--visibility", "shared_library", "--rounds", "1", "--arms", "1"])
    assert code == 2 and not (tmp_path / "token-experiments" / "x").exists()


@pytest.mark.skipif(session_prefix(()) is None, reason="needs macOS sandbox-exec")
def test_protect_reaches_every_session_and_leaves_the_run_identity_alone(launcher, tmp_path_factory, monkeypatch,
                                                                          capsys):
    lake = tmp_path_factory.mktemp("lake")
    (lake / "2026-09.parquet").write_bytes(b"SECRET-OOS")
    _, plain, _ = launcher("plain", "--arms", "1")
    assert "read_guard" not in json.loads((plain / "plan.json").read_text())["runtime"]
    code = ts.main(["--data", "fixture", "--output", str(plain.parents[1]), "--name", "refused", "--model", "fake",
                    "--seeds", SEED, "--arms", "1", "--protect", str(lake), "--min-free-gib", "0"])
    err = capsys.readouterr().err
    assert code == 2 and "trial account" in err and str(lake.resolve()) in err   # this account can read the lake
    code, guarded, progress = launcher("guarded", "--arms", "1", "--protect", str(lake), "--allow-readable-protect")
    assert code == 0 and progress["complete"]
    plan, before = (json.loads((root / "plan.json").read_text()) for root in (guarded, plain))
    record = plan["runtime"]["read_guard"]
    assert record["sandbox_layer"]["readable"] == [] and record["sandbox_layer"]["control"]["read"]
    assert str(lake.resolve()) in LauncherAdapter.seen_protected
    assert plan["variation_id"] == before["variation_id"] and plan["infrastructure_id"] == before["infrastructure_id"]
    # Break: the probe never runs. The sweep must not start a cell.
    monkeypatch.setattr(LauncherAdapter, "read_probe", lambda self, session, command: {})
    calls = LauncherAdapter.calls
    code = ts.main(["--data", "fixture", "--output", str(plain.parents[1]), "--name", "noprobe", "--model", "fake",
                    "--seeds", SEED, "--arms", "1", "--protect", str(lake), "--allow-readable-protect",
                    "--min-free-gib", "0"])
    assert code == 2 and LauncherAdapter.calls == calls and "left no result" in capsys.readouterr().err


@pytest.mark.skipif(session_prefix(()) is None, reason="needs macOS sandbox-exec")
def test_a_lake_this_account_cannot_read_starts_without_the_override(launcher, tmp_path_factory):
    """The trial-account case: only the --protect paths count for the account layer, not the run
    output or the checkout, which the launching account always reads."""
    lake = tmp_path_factory.mktemp("lake")
    (lake / "2026-09.parquet").write_bytes(b"SECRET-OOS")
    os.chmod(lake, 0)
    try:
        code, root, progress = launcher("trial-account", "--arms", "1", "--protect", str(lake))
    finally:
        os.chmod(lake, 0o755)
    assert code == 0 and progress["complete"]
    record = json.loads((root / "plan.json").read_text())["runtime"]["read_guard"]
    assert record["account_layer"] and all(record["account_layer"].values())
    assert set(record["account_layer"]) <= {str(lake), str(lake.resolve())}


def test_the_reading_folder_is_hidden_from_every_session_in_other_designs(launcher, monkeypatch, tmp_path_factory):
    reading = tmp_path_factory.mktemp("qr-reading")
    (reading / "README.md").write_text("index")
    monkeypatch.setattr(ts, "default_reading", lambda data, name=None: reading)
    code, root, progress = launcher("hidden", "--arms", "1", "2", "--rounds", "2", "--visibility", "shared_board",
                                    "--token-budget", "1800000", "--cached-weight", "0.1")
    assert code == 0 and str(reading) in LauncherAdapter.seen_protected
    plan = json.loads((root / "plan.json").read_text())
    assert plan["reading"] == {"lead_copy_from": None, "hidden_from_sessions": [str(reading)]}
