"""Mixed teams (orchestrator/seats.py): the seat rule, the adapter that sends each seat to its own model and
transport, and the launcher's --mix from the plan to the trial's records."""
import csv
import hashlib
import json

import pytest

from orchestrator import seats, token_sweep as ts
from orchestrator.adapter import ClaudeAdapter, DispatchError, FakeAdapter, SessionResult
from orchestrator.read_guard import probe_session
from orchestrator.token_sweep import PROTOCOL_SEEDS
from qrbase.sandbox import session_prefix

GPT, OPUS = ("gpt-6.2-sol", "exec"), ("claude-opus-5-5", "claude")
MIX = ["gpt-6.2-sol:exec", "claude-opus-5-5:claude"]
LABEL = "mixed:gpt-6.2-sol+claude-opus-5-5"
FACTOR = "def factor(day):\n    return {{t: float(i * {k} % 101) for i, t in enumerate(day.universe())}}\n"


def test_parse_reads_kinds_and_refuses_what_is_not_a_mix():
    assert seats.parse(MIX) == (GPT, OPUS)
    assert seats.label((GPT, OPUS)) == (LABEL, "mixed:exec+claude")
    for bad in (["gpt-6.2-sol:exec"], ["gpt-6.2-sol", "claude-opus-5-5:claude"], ["a:app-server", "b:claude"],
                ["a:exec", "a:exec"], ["a:exec", "a:claude"], [":exec", "b:claude"]):
        with pytest.raises(ValueError):
            seats.parse(bad)


def test_seats_are_shared_equally_and_move_with_the_seed():
    rows = [[seats.assign((GPT, OPUS), 4, position)[f"r0{seat}"][0][:3] for seat in (1, 2, 3, 4)] for position in range(3)]
    assert rows == [["gpt", "gpt", "cla", "cla"], ["cla", "gpt", "gpt", "cla"], ["cla", "cla", "gpt", "gpt"]]
    for position in range(len(PROTOCOL_SEEDS)):
        for n in (2, 4, 8):
            row = list(seats.assign((GPT, OPUS), n, position).values())
            assert row.count(GPT) == row.count(OPUS) == n // 2
    # Over the first three seeds no seat is held by one model throughout.
    assert all(len({row[seat] for row in rows}) == 2 for seat in range(4))
    with pytest.raises(ValueError, match="cannot be shared equally"):
        seats.assign((GPT, OPUS), 1, 0)
    with pytest.raises(ValueError, match="cannot be shared equally"):
        seats.assign((GPT, OPUS, ("third", "exec")), 4, 0)


class Recorder:
    paid = True

    def __init__(self, name):
        self.name, self.seen = name, []

    def check_ready(self, models):
        return {"models": list(models)}

    def run(self, session, request):
        self.seen.append((session.agent, session.model))
        return self.name


def test_the_adapter_sends_each_seat_to_its_transport_with_its_model(tmp_path):
    codex, claude = Recorder("codex"), Recorder("claude")
    cell = seats.SeatAdapter({"exec": codex, "claude": claude}).for_cell(seats.assign((GPT, OPUS), 4, 1))
    spec = probe_session(tmp_path, tmp_path, ())
    answers = [cell.run(probe_session(tmp_path, tmp_path, (), agent=f"r0{seat}"), None) for seat in (1, 2, 3, 4)]
    assert answers == ["claude", "codex", "codex", "claude"]
    assert codex.seen == [("r02", "gpt-6.2-sol"), ("r03", "gpt-6.2-sol")]
    assert claude.seen == [("r01", "claude-opus-5-5"), ("r04", "claude-opus-5-5")]
    assert cell.check_ready((GPT, OPUS)) == {"by_transport": {"exec": {"models": ["gpt-6.2-sol"]},
                                                              "claude": {"models": ["claude-opus-5-5"]}}}
    with pytest.raises(DispatchError, match="researcher seats only"):
        cell.run(spec, None)                                  # the probe's agent has no seat
    assert not hasattr(cell, "probe")                        # so an infrastructure failure stops the sweep, as for Codex


class MixAdapter(FakeAdapter):
    """One of the two transports of a mixed sweep. Each seat submits a factor of its own and nominates it."""
    paid = False
    transport = None
    ran = []
    ledger = False
    salt = 0              # set per sweep when several sweeps must leave different factors
    read_probe = ClaudeAdapter.read_probe
    probe_model = None

    def __init__(self, **kwargs):
        super().__init__(self._script)

    def check_ready(self, models):
        return {"fake": self.transport, "models": list(models)}

    def _script(self, session, tool):
        path = session.workdir / "f.py"
        path.write_text(FACTOR.format(k=(10 if self.transport == "claude" else 1) + int(session.agent[1:]) + MixAdapter.salt))
        ledger = ["--hypothesis", "Rank order should predict the close", "--family", "other"] if self.ledger else []
        tool("select", tool("submit", str(path), "--name", "rank", "--why", "Fixture.", *ledger, "--wait")["factor_id"])

    def run(self, session, request):
        MixAdapter.ran.append((self.transport, session.agent, session.model))
        session.transcript.with_name("token-usage.jsonl").write_text(json.dumps({"total_tokens": 9000, "charged_tokens": 900}) + "\n")
        return super().run(session, request)


class FakeCodex(MixAdapter):
    transport = "exec"


class FakeClaude(MixAdapter):
    transport = "claude"


@pytest.fixture
def sweep(engine, monkeypatch, tmp_path):
    MixAdapter.ran, MixAdapter.ledger, MixAdapter.salt = [], False, 0
    monkeypatch.setattr(ts, "load_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(ts, "check_development", lambda evaluator: {"compared": 1, "mismatches": 0})
    monkeypatch.setattr(ts, "MeteredCodexExecAdapter", FakeCodex)
    monkeypatch.setattr(ts, "MeteredClaudeAdapter", FakeClaude)

    def run(name, *extra, seeds=PROTOCOL_SEEDS[:1]):
        code = ts.main(["--data", "fixture", "--output", str(tmp_path), "--name", name, "--seeds", *map(str, seeds),
                        "--order", "as_listed", "--token-budget", "1000", "--min-free-gib", "0", *extra])
        return code, tmp_path / "token-experiments" / name
    return run


def test_a_mixed_sweep_runs_each_seat_on_its_model_and_records_it(sweep):
    code, root = sweep("e7-l0-mixed-fixture", "--mix", *MIX, "--arms", "4", seeds=PROTOCOL_SEEDS[:2])
    assert code == 0
    plan = json.loads((root / "plan.json").read_text())
    first, second = (f"n04-s{seed}" for seed in PROTOCOL_SEEDS[:2])
    assert plan["model"] == LABEL and plan["transport"] == "mixed:exec+claude" and plan["provider"] == "mixed"
    assert plan["mix"]["seats"][first] == {"r01": "gpt-6.2-sol", "r02": "gpt-6.2-sol", "r03": "claude-opus-5-5", "r04": "claude-opus-5-5"}
    assert plan["mix"]["seats"][second] == {"r01": "claude-opus-5-5", "r02": "gpt-6.2-sol", "r03": "gpt-6.2-sol", "r04": "claude-opus-5-5"}
    assert set(plan["runtime"]["by_transport"]) == set(plan["rates_for_estimate"]) - {"claude-opus-5-5", "gpt-6.2-sol"} | {"exec", "claude"}
    # Every session ran on the transport and the model of its seat.
    by_model = {"gpt-6.2-sol": "exec", "claude-opus-5-5": "claude"}
    assert len(MixAdapter.ran) == 8 and all(by_model[model] == transport for transport, _, model in MixAdapter.ran)
    assert {(agent, model) for _, agent, model in MixAdapter.ran[:4]} == set(plan["mix"]["seats"][first].items())
    # The settings row, the trial and the summary carry it; the analysis reads the model from the summary.
    rows = list(csv.DictReader((root / "registry.csv").open()))
    assert {(row["model"], row["transport"], row["status"]) for row in rows} == {(LABEL, "mixed:exec+claude", "ok")}
    assert len({row["variation_id"] for row in rows}) == 1 and "seats" in json.loads(rows[0]["design_constants"])
    trial = f"n04-random_direction-s{PROTOCOL_SEEDS[0]}"
    settings = json.loads((root / "settings" / f"{trial}.json").read_text())
    summary = json.loads((root / "trials" / trial / "summary.json").read_text())
    assert settings["seat_models"] == summary["seat_models"] == plan["mix"]["seats"][first]
    assert summary["researcher_model"] == LABEL and len(summary["agents"]) == 4


def test_a_mixed_team_runs_the_ledger_design_over_rounds(sweep):
    """Step 7's design: L3 (`shared_ledger`), where teammates on different models share one library and one ledger."""
    MixAdapter.ledger = True
    code, root = sweep("e7-l3-mixed-fixture", "--mix", *MIX, "--arms", "2", "--rounds", "2", "--visibility", "shared_ledger",
                       "--token-budget", "1200000", "--cached-weight", "0.1")
    assert code == 0
    summary = json.loads((root / "trials" / f"n02-random_direction-s{PROTOCOL_SEEDS[0]}" / "summary.json").read_text())
    assert summary["collaboration"]["visibility"] == "shared_ledger" and summary["seat_models"] == {
        "r01": "gpt-6.2-sol", "r02": "claude-opus-5-5"}
    # Both seats ran in both rounds, each on its own transport, and both seats' factors reached the team's library.
    assert {(transport, agent) for transport, agent, _ in MixAdapter.ran} == {("exec", "r01"), ("claude", "r02")}
    assert len(MixAdapter.ran) >= 4 and summary["collaboration"]["accepted_factors"] >= 2
    # The prompt is the one-model L3 prompt: no agent is told that the team is mixed.
    row = next(csv.DictReader((root / "registry.csv").open()))
    assert row["prompt_sha256"] == ts.prompt_sha256("shared_ledger")


def test_one_model_sweeps_keep_their_identity_and_records(sweep):
    code, root = sweep("plain", "--model", "fake", "--arms", "1")
    assert code == 0
    plan = json.loads((root / "plan.json").read_text())
    assert "mix" not in plan and plan["provider"] == "codex"
    trial = f"n01-random_direction-s{PROTOCOL_SEEDS[0]}"
    assert "seat_models" not in json.loads((root / "settings" / f"{trial}.json").read_text())
    assert "seat_models" not in json.loads((root / "trials" / trial / "summary.json").read_text())
    # A mix changes the design constants (and so the variation id); without one they are what they were.
    assert ts.design_constants("shared_ledger", None, None) == ts.design_constants("shared_ledger")
    mixed = json.loads(ts.design_constants("shared_ledger", None, (GPT, OPUS)))
    assert mixed.pop("seats") == {"kinds": [list(GPT), list(OPUS)], "rule": seats.RULE}
    assert mixed == json.loads(ts.design_constants("shared_ledger"))


@pytest.mark.parametrize("extra, message", [
    (("--mix", *MIX, "--model", "fake", "--arms", "4"), "not both"),
    (("--arms", "4"), "--model is required"),
    (("--mix", *MIX, "--arms", "1"), "cannot be shared equally"),
    (("--mix", *MIX, "--arms", "4", "--rounds", "2", "--visibility", "review_team"), "researchers only"),
    (("--mix", "gpt-6.2-sol:exec", "--arms", "4"), "at least two"),
])
def test_what_a_mixed_sweep_refuses(sweep, capsys, extra, message):
    code, root = sweep("refused", *extra)
    assert code == 2 and not root.exists() and message in capsys.readouterr().err and not MixAdapter.ran


@pytest.mark.skipif(session_prefix(()) is None, reason="needs macOS sandbox-exec")
def test_every_transport_of_a_mixed_sweep_passes_the_read_probe(sweep, tmp_path_factory, monkeypatch, capsys):
    lake = tmp_path_factory.mktemp("lake")
    (lake / "2026-09.parquet").write_bytes(b"SECRET-OOS")
    code, root = sweep("guarded", "--mix", *MIX, "--arms", "2", "--protect", str(lake), "--allow-readable-protect")
    assert code == 0
    record = json.loads((root / "plan.json").read_text())["runtime"]["read_guard"]["by_transport"]
    assert set(record) == {"exec", "claude"}
    assert all(layer["sandbox_layer"]["readable"] == [] and layer["sandbox_layer"]["control"]["read"] for layer in record.values())
    # Break: one transport's probe never runs. Nothing starts.
    monkeypatch.setattr(FakeClaude, "read_probe", lambda self, session, command: {})
    ran = len(MixAdapter.ran)
    code, _ = sweep("noprobe", "--mix", *MIX, "--arms", "2", "--protect", str(lake), "--allow-readable-protect")
    assert code == 2 and len(MixAdapter.ran) == ran and "left no result" in capsys.readouterr().err


def test_step_7_cells_reach_the_slate_and_the_belief_table(sweep, engine, tmp_path, monkeypatch):
    """What step 8 does with step 7's cells: labelled from their folders, matched to their manifests, paired by seed."""
    from analysis import verdicts
    from baselines.brute_force import brute_factors
    from score import slate as slate_module
    from score.manifest import load_manifest
    from score.panels import Panels

    MixAdapter.ledger = True
    ledger = ("--visibility", "shared_ledger", "--rounds", "2", "--token-budget", "1200000", "--cached-weight", "0.1", "--arms", "4")
    seeds = PROTOCOL_SEEDS[:2]
    names = {"e7-l3-mixed-fixture": ("--mix", *MIX), "e7-l3-opus55-fixture": ("--transport", "claude", "--model", "claude-opus-5-5"),
             "e4-l3-gpt62-sol-fixture": ("--model", "gpt-6.2-sol")}
    for salt, (name, model) in enumerate(names.items()):
        MixAdapter.salt = 20 * salt
        assert sweep(name, *model, *ledger, seeds=seeds)[0] == 0
    runs = tmp_path

    found = slate_module.formal_cells(runs)
    assert sorted((cell["family"], cell["model"], cell["design"], cell["n"]) for cell in found) == sorted(
        (family, model, "L3", 4) for family, model in (("S7", LABEL), ("S7", "claude-opus-5-5"), ("S5", "gpt-6.2-sol")) for _ in seeds)

    manifests = {}
    for name in names:
        path = runs / "token-experiments" / name / "oos-manifest.json"
        manifests[str(path)] = load_manifest(path, hashlib.sha256(path.read_bytes()).hexdigest())
    grid = {name: brute_factors()[name] for name in ("return_last_30m", "return_open_to_1459")}
    monkeypatch.setattr(slate_module, "brute_factors", lambda: grid)
    slate = slate_module.build(engine.data, engine.model, Panels(engine.data, tmp_path / "panels", workers=2), manifests, runs, workers=2)
    assert sorted(cell["id"] for cell in slate["cells"]) == sorted(cell["id"] for cell in found)

    results = {result["id"]: result for result in verdicts.judge_all(verdicts.development_records(runs)[0])}
    assert results["mixed-vs-gpt"]["pairs"] == results["mixed-vs-opus"]["pairs"] == len(seeds)


def test_a_mixed_sweep_builds_the_real_adapters_and_stops_cleanly_without_their_clis(engine, monkeypatch, tmp_path, capsys):
    """No fake adapters here: the launcher builds the Codex and the Claude adapter itself, and each checks its own CLI."""
    monkeypatch.setattr(ts, "load_engine", lambda *args, **kwargs: engine)
    monkeypatch.setenv("PATH", str(tmp_path / "no-clis"))
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    code = ts.main(["--data", "fixture", "--output", str(tmp_path), "--name", "e7-real", "--mix", *MIX, "--arms", "4",
                    "--rounds", "4", "--visibility", "shared_ledger", "--total-tokens", "28800000", "--cached-weight", "0.1",
                    "--effort", "high", "--max-agents", "3", "--workers", "2", "--min-free-gib", "0"])
    assert code != 0 and not (tmp_path / "token-experiments" / "e7-real").exists()
    assert "Traceback" not in capsys.readouterr().err
