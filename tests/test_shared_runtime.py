"""Offline checks of the actual meter, policy identity, and a saturated scoring queue."""
import json
import os
import subprocess
from threading import Event

import pytest

from analysis.functional_behavior import operation
from orchestrator import foreground_audit
from orchestrator.adapter import SessionResult
from orchestrator import local_broker, tools
from orchestrator.batch_tools import install_batch_tools, run_batch
from orchestrator.codex_app import TokenMeter
from orchestrator.events import read_events
from orchestrator.org import adaptive, prompts, sweep, template
from orchestrator.org.broker import OrgBroker
from orchestrator.org.rules import Rules
from orchestrator.org.scripted import noise
from orchestrator.token_sweep import reserve
from qrbase.sandbox import session_prefix


@pytest.mark.skipif(session_prefix(()) is None, reason="needs sandbox-exec")
def test_batch_under_session_sandbox_with_private_broker(tmp_path):
    work, commands = tmp_path / "work", tmp_path / "tools"
    work.mkdir()
    commands.mkdir()
    tools.install_tools(commands)
    install_batch_tools(commands)
    prefix = session_prefix(sweep.hidden_paths(tmp_path / "runs"), writable=work, read_only=(sweep.PROJECT,))
    (work / "batch.json").write_text('[["evaluate","id"]]')
    calls = []

    def request(action, data):
        calls.append(action)
        return {"capacity": {"available": 1, "paused": False, "blocked": False},
                "evaluate": {"job": "seen"}, "job": {"status": "done", "result": 23}}[action]

    with local_broker.channel(work, request, "fixture-key") as endpoint:
        env = dict(os.environ, QR_TOKEN="fixture-key", QR_BROKER_URL=endpoint)
        result = subprocess.run([*prefix, str(commands / "qr-batch"), "batch.json", "--timeout", "5"],
                                cwd=work, env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["rows"][0]["result"] == 23
    assert calls == ["capacity", "evaluate", "job"]


def test_batch_is_one_scoring_request_even_when_broker_events_are_mixed():
    cmd = "qr-batch batch.json --parallel 2 > results.json"
    assert operation([(foreground_audit.NAME, cmd)], {"activity": "mixed"}) == "scoring_batch"
    assert operation([(foreground_audit.NAME, "qr-batch --help")], {"activity": "other_command"}) == "inspect"


def test_same_template_three_distinct_settings_and_compatible_rolling():
    lab = template.load("lab")
    rules = Rules(lab)
    variants = [("fixed", False), ("fixed", True), ("adaptive", True)]
    assert len({sweep.prompt_sha256(rules, *v) for v in variants}) == 3
    assert len({sweep.design_constants(lab, "hard", v, shared_runtime=flag) for v, flag in variants}) == 3
    assert "qr-batch" not in prompts.prompt(rules, "r01")
    assert "qr-batch" in prompts.prompt(rules, "r01", shared_runtime=True)
    assert "every seat's budget is fixed" not in prompts.prompt(rules, "r01", "adaptive")
    staged = Rules(template.load("functional"))
    assert "qr-batch" in prompts.prompt(staged, "r01", "rolling", True)
    with pytest.raises(ValueError, match="ordered stages"):
        adaptive.AdaptivePool(staged, staged.budgets(12_000_000), {}, 2, reserve(.1))


def test_real_meter_does_not_deduct_the_reserve_from_small_phases():
    for target in (60_000, 120_000, 240_000):
        meter = TokenMeter(target + int(reserve(.1)), .1, target)
        meter.update({"input_tokens": 150_000, "cached_input_tokens": 150_000,
                      "output_tokens": target - 15_001}, 150_000)
        assert meter.used == target - 1 and not meter.should_interrupt
        meter.update({"input_tokens": 150_000, "cached_input_tokens": 150_000,
                      "output_tokens": target - 15_000}, 150_000)
        assert meter.used == target and meter.should_interrupt


def test_adaptive_preflight_protects_all_phases_and_rejects_overdraft():
    rules = Rules(template.load("matrix"))
    phases = {a: 4 if a in rules.gate_seats else 2 for a in rules.managers}
    # Fixed shares suffice here, but funding every response buffer would harm round two.
    with pytest.raises(ValueError, match="protect"):
        adaptive.AdaptivePool(rules, rules.budgets(7_500_000), phases, 2, reserve(.1))
    pool = adaptive.AdaptivePool(rules, rules.budgets(12_000_000), phases, 2, reserve(.1))
    assert pool.total - sum(pool.limits[a] for a in rules.workers) == 2_856_000
    with pytest.raises(RuntimeError, match="protected funds"):
        pool.release({"function_lead1": 218_001}, {"function_lead1": 3})


def test_saturated_queue_waits_locally_without_replaying_accepted_work(tmp_path, engine, monkeypatch):
    rules = Rules(template.load("lab"))
    broker = OrgBroker(tmp_path / "team", engine, structure="token_team", researchers=rules.workers,
                       visibility="shared_ledger", rules=rules, binding="hard", shared_runtime=True,
                       workers=1, max_outstanding=2, queue_cap=1)
    release = Event()

    def quick(source, days):
        assert release.wait(10)
        return dict(summary={}, values=[], positions=[])

    monkeypatch.setattr(broker.compute, "quick", quick)
    monkeypatch.setattr(broker, "_similar", lambda *args: {})
    try:
        broker.open_round(1)
        first, second = (broker.open_session(a, "research", None) for a in rules.workers[:2])
        broker.call(first, "quick", {"source": noise(42)})
        with pytest.raises(ValueError, match="busy: the scoring queue is full"):
            broker.call(second, "quick", {"source": noise(43)})

        def request(action, data):
            result = broker.call(second, action, data)
            if action == "capacity" and not release.is_set():
                assert result == {"available": 0, "paused": False, "blocked": False}
                release.set()
            return result

        path = tmp_path / "batch.json"
        sources = [tmp_path / f"factor{i}.py" for i in (43, 44)]
        for i, source in enumerate(sources, 43):
            source.write_text(noise(i))
        path.write_text(json.dumps([["quick", str(source)] for source in sources]))
        data = run_batch([str(path), "--timeout", "5"], request)
        assert data["status"] == "done"
        assert [r["job"] for r in data["rows"]] == ["job-000002", "job-000003"]
        for token in (first, second):
            broker.close_session(token, SessionResult(tmp_path / "transcript"))
    finally:
        release.set()
        broker.close()
    events = list(read_events(broker.directory / "events.jsonl"))
    assert sum(e["type"] == "queue_backpressure" for e in events) >= 1
    assert sum(e["type"] == "rejected" for e in events) == 1  # only the explicit async attempt
    assert sum(e["type"] == "job_finished" for e in events) == 3
