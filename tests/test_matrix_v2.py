"""Two real research barriers, eight private reporting channels, four independent directors."""
from concurrent.futures import Future
import json
import os
import subprocess

import pytest

from matrix_v2 import host
from matrix_v2.host.audit import report
from matrix_v2.host.reports import INSUFFICIENT, index
from orchestrator import local_broker, trajectory
from orchestrator.adapter import FakeAdapter
from orchestrator.org import adaptive, checker, scheduler, sweep, template
from orchestrator.org.rules import Rules
from orchestrator.scheduler import Trial
from qrbase.sandbox import session_prefix
from research_runtime.host.team import ResearchScheduler
from tests.test_rolling_broker import session


def read(path):
    return json.loads(path.read_text())


def test_no_gate_and_process_local_bindings():
    old = sweep.run, sweep.templates, adaptive.AdaptivePool, trajectory.CODE_DIRS, scheduler.OrgBroker
    with host.installed():
        original = template.load("matrix")
        design = sweep.templates.load("matrix")
        rules = Rules(design)
        assert design.sha256 != original.sha256 and design.seats == original.seats
        assert not rules.gate_seats and rules.gate_role is None
        assert design.rights["direct"] == original.rights["direct"]
        assert "matrix_v2/host" in sweep.HIDDEN_IN_CHECKOUT
        assert "qr-report" in host.prompt(rules, "r02", "adaptive", True)
        management = host.prompt(rules, "function_lead1", "adaptive", True)
        assert "qr-vote" not in management and "qr-batch" not in management
        assert "Unused management work carries" in management
        with pytest.raises(ValueError):
            sweep.templates.load("functional")
    assert old == (sweep.run, sweep.templates, adaptive.AdaptivePool, trajectory.CODE_DIRS, scheduler.OrgBroker)


@pytest.mark.skipif(session_prefix(()) is None, reason="needs sandbox-exec")
def test_report_under_seat_sandbox(tmp_path, monkeypatch):
    tools, work = tmp_path / "tools", tmp_path / "work"
    tools.mkdir()
    work.mkdir()
    payload = dict(round=1, headline="Blocked", finding=INSUFFICIENT, decision="blocked",
                   next="Check coverage", ask="None", ref=None)
    (work / "REPORT-1.json").write_text(json.dumps(payload))
    with host.installed():
        team = object.__new__(host.MatrixScheduler)
        team.tools_dir, team.adaptive = tools, None
        monkeypatch.setattr(ResearchScheduler, "_make_broker", lambda self: self)
        team._make_broker()
        prefix = session_prefix(sweep.hidden_paths(tmp_path / "runs"), writable=work, read_only=(sweep.PROJECT,))
        calls = []
        with local_broker.channel(work, lambda action, data: calls.append((action, data)) or {"accepted": True},
                                  "fixture-key") as endpoint:
            env = dict(os.environ, QR_TOKEN="fixture-key", QR_BROKER_URL=endpoint)
            result = subprocess.run([*prefix, str(tools / "qr-report"), "REPORT-1.json"], cwd=work,
                                    env=env, text=True, capture_output=True, timeout=15)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["accepted"] and calls == [("research_report", payload)]


def test_matrix_v2_two_rounds_and_delivery(tmp_path, engine, monkeypatch):
    trial = tmp_path / "matrix-hard-s1605851573"
    raw = {}
    original = ResearchScheduler._seat_brief

    def measure(self, broker, agent, phase):
        brief = original(self, broker, agent, phase)
        if phase == "direct" and broker.round == 1:
            raw[agent] = len(json.dumps(brief, ensure_ascii=False))
        return brief

    monkeypatch.setattr(ResearchScheduler, "_seat_brief", measure)
    with host.installed():
        team = host.MatrixScheduler(
            Trial(structure="token_team", n=8, rounds=2, seed=1605851573), engine, FakeAdapter(), trial,
            template=host.design(), binding="hard", jobs=3, token_budget=1_500_000, cached_weight=.1,
            budget_policy="adaptive", shared_runtime=True)
        team.adapter = host.MatrixScripted(subprocess_tools=True)
        result = team.run()
    assert not checker.check(trial)["problems"]
    for n in (1, 2):
        reports = trial / "reports" / f"round-{n}"
        assert len(list(reports.glob("*.json"))) == 12
        for a in team.rules.workers:
            stored = read(reports / f"{a}.json")
            work = trial / "sessions" / f"{n:02}-{a}-research-1" / "work"
            assert stored["payload"] == read(work / f"REPORT-{n}.json")
            assert stored["proof"]["action"] == "submit" and "pnl_bps" in stored["proof"]["metrics"]
            assert sum(a in read(reports / f"{lead}.json") for lead in team.rules.directors) == 2
        for lead in team.rules.directors:
            brief = read(trial / "sessions" / f"{n - 1:02}-{lead}-direct-1" / "brief.json")
            assert not set(brief).intersection({"queue", "library", "board", "ledger"})
            assert brief["management_budget"]["current_work"] == brief["token_budget"] == (
                190_000 if n == 1 else 210_000)
            expected = {} if n == 1 else read(trial / "reports/round-1" / f"{lead}.json")
            assert brief["previous_reports"] == index(expected)
            if n == 2:
                folder = trial / "sessions" / f"01-{lead}-direct-1"
                assert read(folder / "work" / brief["report_file"]) == expected
                assert all("ref" not in row and "proof" not in row for row in brief["previous_reports"].values())
            assert set(read(reports / f"{lead}.json")) == set(team.rules.directs(lead))
    checked = report(trial, tmp_path / "audit")
    sizes = []
    for lead in team.rules.directors:
        final = read(trial / "sessions" / f"01-{lead}-direct-1" / "brief.json")
        for field in ("round", "token_budget", "session_token_budget", "baseline"):
            final.pop(field)
        sizes.append(len(json.dumps(final, ensure_ascii=False)))
    print("Round 2 manager fields, before/after report routing", sum(raw.values()), sum(sizes))
    assert sum(sizes) < sum(raw.values())
    assert checked["verified"] and checked["simulated"] and checked["reports"] == checked["deliveries"] == 16
    assert checked["management_charged_tokens"] == 960_000
    assert checked["charged_tokens"] == result["charged_tokens"] <= 12_000_000
    (trial / "reports/round-2/r01.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        report(trial, tmp_path / "incomplete")


def test_reports_bound_to_metered_actor_and_completed_current_work(tmp_path, engine):
    rules = Rules(host.design())
    broker = host.MatrixBroker(tmp_path / "run", engine, structure="token_team", researchers=rules.workers,
                               visibility="shared_ledger", rules=rules, binding="hard", budget_policy="adaptive",
                               workers=1)
    try:
        submissions = [dict(agent=a, hypothesis=a) for a in rules.workers]
        entry = dict(**submissions[0], submissions=submissions, pnl_bps=2, se_bps=1, ic=.1)
        for lead in rules.directors:
            local = broker._scoped({"factor": entry}, lead)["factor"]
            assert local["hypothesis"] in rules.directs(lead)
            assert {s["agent"] for s in local["submissions"]} == set(rules.directs(lead))
        broker.open_round(1)
        payload = dict(round=1, headline="Waiting", finding=INSUFFICIENT, decision="blocked",
                       next="Check coverage", ask="None", ref=None)
        broker.work_limits["r01"] = (0, 200_000)
        broker.round_targets["r01"] = 200_000
        with session(broker, "r01", label="01-r01-research-1", token_budget=200_000) as token:
            broker.update_tokens(token, {"total_tokens": 70_000, "charged_tokens": 70_000})
            assert "File a short report" in broker.call(token, "research_check", {})["reminder"]
            assert "reminder" not in broker.call(token, "research_check", {})
            assert broker.call(token, "research_report", payload)["revision"] == 1
            broker.update_tokens(token, {"total_tokens": 140_000, "charged_tokens": 140_000})
            assert "Update if conclusions changed" in broker.call(token, "research_check", {})["reminder"]
            assert broker.call(token, "research_report", payload)["unchanged"]
            with pytest.raises(ValueError):
                broker.call(token, "research_report", dict(payload, agent="r02"))
            with pytest.raises(ValueError):
                broker.packet("division_lead1", 1)
            job = "job-000001"
            future = Future()
            broker.refs[1, "r01", job] = (job, "quick")
            broker.jobs[job] = (token, future)
            verified = dict(payload, finding="Negative", ref=job, decision="stop")
            with pytest.raises(ValueError, match="completed score"):
                broker.call(token, "research_report", verified)
            future.set_result({"ic": -.01, "daily": [12]})
            out = broker.call(token, "research_report", verified)
            assert out["revision"] == 2 and out["proof"]["metrics"] == {"ic": -.01}
            assert broker.research_progress("r01") == 0
        for n, a in ((1, "r03"), (2, "r01")):
            with pytest.raises(ValueError, match="your own"):
                broker.proof(n, a, job)
    finally:
        broker.close()
