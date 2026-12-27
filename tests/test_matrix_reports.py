"""Bounded report schema, filesystem boundary and per-session FIFO, without a model."""
import json
import os
from types import SimpleNamespace

import pytest

from matrix_v2 import client
from matrix_v2.host.rehearsal import MatrixScripted
from matrix_v2.host.reports import INSUFFICIENT, LIMITS, validate
from orchestrator.adapter import SessionResult
from orchestrator.local_broker import channel
from orchestrator.org.codex import PipedScriptedOrg


def report(**updates):
    return {"round": 1, "headline": "Question", "finding": "A negative control",
            "decision": "pivot", "next": "Change mechanism", "ask": "None",
            "ref": "job-000123", **updates}


@pytest.mark.parametrize("ref", ["job-000001", "ef" * 32, None])
def test_normalized_copy_and_exact_fields(ref):
    data = report(headline="  假设  ", ref=ref, finding=INSUFFICIENT if ref is None else "Negative control")
    assert validate(data, 1) == {**data, "headline": "假设"}
    assert data["headline"] == "  假设  "
    for field in data:
        with pytest.raises(ValueError):
            validate({k: v for k, v in data.items() if k != field}, 1)
    with pytest.raises(ValueError):
        validate(dict(data, recipient="another lead"), 1)


@pytest.mark.parametrize("updates", [
    {"round": 2}, {"round": True}, {"round": 1.0}, {"decision": "approved"}, {"decision": []},
    {"ref": None}, {"ref": 42}, {"ref": "job-1"}, {"ref": "job-１２３４５６"}, {"ref": "job-1234567"},
    {"ref": "A" * 64}, {"ref": "a" * 63}, {"ref": "a" * 64 + "\n"}, {"ref": "job-000001 "},
])
def test_invalid_round_decision_or_ref(updates):
    with pytest.raises(ValueError):
        validate(report(**updates), 1)


@pytest.mark.parametrize("key,limit", LIMITS.items())
def test_text_bounds_and_control_characters(key, limit):
    validate(report(**{key: "x" * limit}), 1)
    for invalid in ("x" * (limit + 1), "\nhello", "  ", "a\u2028b", "x\x00", None, 2):
        with pytest.raises(ValueError):
            validate(report(**{key: invalid}), 1)


def test_only_regular_report_in_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "REPORT-1.json"
    path.write_text(json.dumps(report()))
    for invalid in ("../REPORT-1.json", "a/REPORT-1.json", "notes.json", str(path), "-"):
        with pytest.raises(ValueError):
            client.read_report(invalid)
    path.rename("real")
    path.symlink_to("real")
    with pytest.raises(OSError):
        client.read_report(path.name)
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(ValueError, match="regular"):
        client.read_report(path.name)


def test_no_partial_or_duplicate_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "REPORT-1.json"
    for raw in (b'{', b'[]', b'{"round":true}', b'{"round":2}', b'{"round":1,"round":1}',
                b'{"round":1,"z":{"x":1,"x":2}}', b'\xff', b'{"round":1}' + b' ' * client.MAX_BYTES):
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            client.read_report(path.name)


def test_real_fifo_submits_updates_and_propagates_refusals(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QR_TOKEN", "fake")
    records = []

    def broker(action, data):
        assert action == "research_report"
        records.append(validate(data, 1))
        return {"revision": len(records)}

    with channel(tmp_path, broker, "fake") as endpoint:
        monkeypatch.setenv("QR_BROKER_URL", endpoint)
        for index, decision in enumerate(("continue", "stop"), 1):
            data = report(decision=decision)
            (tmp_path / "REPORT-1.json").write_text(json.dumps(data))
            assert client.main(["REPORT-1.json"]) == 0
            assert records[-1] == data
            assert json.loads(capsys.readouterr().out) == {"revision": index}
        (tmp_path / "REPORT-2.json").write_text(json.dumps(report(round=2)))
        assert client.main(["REPORT-2.json"]) == 2
        assert "current research round" in capsys.readouterr().err
        other = tmp_path / "nested"
        other.mkdir()
        (other / "REPORT-1.json").write_text(json.dumps(report()))
        monkeypatch.chdir(other)
        assert client.main(["REPORT-1.json"]) == 2
        assert "work directory" in capsys.readouterr().err
        assert len(records) == 2


def test_scripted_worker_writes_relative_named_report(tmp_path, monkeypatch):
    ref = "a2" * 32
    monkeypatch.setattr(PipedScriptedOrg, "_worker", lambda *a: {"fresh": {"result": {"factor_id": ref}}})
    session = SimpleNamespace(workdir=tmp_path, agent="r02", round=2)

    def send(action, filename):
        assert (action, filename) == ("report", "REPORT-2.json")
        assert validate(json.loads((tmp_path / filename).read_text()), 2)["ref"] == ref
        return {"accepted": True}

    assert MatrixScripted()._worker(session, send)["report"] == {"accepted": True}


def test_scripted_directors_run_once_and_spend_less_in_opening(tmp_path, monkeypatch):
    launched = []

    def run(self, session, request):
        launched.append(session.brief["for_round"])
        return SessionResult(tmp_path / "log", tokens={"total_tokens": 190_000, "charged_tokens": 190_000},
                             status="token_budget", estimated=True)

    monkeypatch.setattr(PipedScriptedOrg, "run", run)
    for number, expected in ((1, 30_000), (2, 190_000)):
        session = SimpleNamespace(phase="direct", brief={"for_round": number})
        result = MatrixScripted().run(session, None)
        assert result.tokens == {"total_tokens": expected, "charged_tokens": expected}
        assert result.status == ("ok" if number == 1 else "token_budget")
    assert launched == [1, 2]
