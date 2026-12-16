import json
from pathlib import Path
import sys

import pytest

from baselines.factors import MOMENTUM
from orchestrator.adapter import ClaudeAdapter, DispatchError, FakeAdapter, SessionResult, SessionSpec
from orchestrator.audit import inspect
from orchestrator.broker import Broker
from orchestrator.budget import BudgetBook, allocate
from orchestrator.events import read_events, replay
from orchestrator.scheduler import Scheduler, Trial


@pytest.mark.parametrize("structure", ["lead", "shared", "independent"])
@pytest.mark.parametrize("n", [1, 2, 8])
def test_t3_fake_trials(engine, tmp_path, structure, n):
    trial = Scheduler(Trial(structure=structure, n=n), engine, FakeAdapter(), tmp_path / "trial")
    result = trial.run()
    assert result["spent_usd"] == 0
    assert len(result["final_set"]) <= 32
    assert not result["select_failure"]
    assert result["evaluate_calls"] == n * 2
    assert len([item for item in read_events(trial.directory / "events.jsonl") if item["type"] == "session_ended"]) == (
        n * 2 + (3 if structure == "lead" else 1)
    )
    state = replay(trial.directory / "events.jsonl")
    assert state["final_set"] == result["final_set"]
    assert state["library"] == json.loads((trial.directory / "library.json").read_text())


def test_serial_and_parallel_snapshots(engine, tmp_path):
    config = Trial(n=4, fix=True)
    answers = []
    for concurrency in (1, 4):
        trial = Scheduler(config, engine, FakeAdapter(), tmp_path / str(concurrency), jobs=concurrency)
        answers.append(trial.run())
    assert answers[0]["final_set"] == answers[1]["final_set"]
    assert answers[0]["cv"] == answers[1]["cv"]
    assert answers[0]["distinct_factors"] == answers[1]["distinct_factors"]


def test_lead_fallbacks(engine, tmp_path):
    def no_response(session, tool):
        if session.phase in {"plan", "review"}:
            with pytest.raises(ValueError):
                tool("assign", "{}")
        elif session.phase == "research":
            source = session.workdir / "first.py"
            source.write_text(MOMENTUM)
            tool("submit", str(source), "--name", "momentum", "--why", "fixture")

    trial = Scheduler(Trial(), engine, FakeAdapter(no_response), tmp_path / "trial")
    result = trial.run()
    assert result["select_failure"]
    assert result["final_set"] == json.loads((trial.directory / "pool_diagnostic.json").read_text())["factor_ids"]
    assert sum(item["type"] == "lead_failure" for item in read_events(trial.directory / "events.jsonl")) == 2


def test_t6_t7_caps_and_permissions(engine, tmp_path):
    broker = Broker(tmp_path / "trial", engine, workers=1, structure="independent", researchers=["r01", "r02"])
    try:
        broker.open_round(1)
        a = broker.open_session("r01", "research", 0.25)
        b = broker.open_session("r02", "research", 0.25)
        with pytest.raises(ValueError, match="Only the lead"):
            broker.call(a, "select", {"ids": []})
        submitted = broker.call(a, "submit", {"source": MOMENTUM, "name": "momentum", "why": "test"})
        with pytest.raises(ValueError, match="unavailable"):
            broker.call(b, "evaluate", {"ids": [submitted["factor_id"]]})
        with pytest.raises(PermissionError):
            broker.call(b, "job", {"job": submitted["job"]})
        broker.close_session(a, SessionResult(Path("a")))
        broker.close_session(b, SessionResult(Path("b")))
        with pytest.raises(PermissionError):
            broker.call(a, "library", {})
        broker.finish_round()
        broker.open_round(2)
        a = broker.open_session("r01", "research", 0.25)
        b = broker.open_session("r02", "research", 0.25)
        assert [e["id"] for e in broker.call(a, "library", {})["factors"]] == [submitted["factor_id"]]
        assert broker.call(b, "library", {})["factors"] == []
        broker.close_session(a, SessionResult(Path("a")))
        broker.close_session(b, SessionResult(Path("b")))
        broker.finish_round()
        lead = broker.open_session("lead", "select", 0.25)
        with pytest.raises(ValueError, match="1 to 32"):
            broker.call(lead, "select", {"ids": [str(i) for i in range(33)]})
        with pytest.raises(ValueError, match="1 to 32"):
            broker.call(lead, "select", {"ids": []})
        broker.call(lead, "select", {"ids": [submitted["factor_id"]]})
        with pytest.raises(ValueError, match="select once"):
            broker.call(lead, "select", {"ids": [submitted["factor_id"]]})
    finally:
        broker.close()


def test_t6_budget_reservations_and_truncated_usage(tmp_path):
    book = BudgetBook(tmp_path / "ledger.sqlite3", cap=1)
    book.reserve("first", 0.75)
    assert book.available_usd() == 0.25
    with pytest.raises(ValueError, match="budget"):
        book.reserve("other", 0.3)
    book.settle("first", 0.7)
    assert book.available_usd() == 0.3
    book.reserve("other", 0.3)
    assert allocate(0.61, 2) == [0.31, 0.3]

    executable = tmp_path / "stub"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, time\n"
        "print(json.dumps({'type':'assistant','message':"
        "{'id':'one','usage':{'input_tokens':150000}}}), flush=True)\n"
        "time.sleep(60)\n"
    )
    executable.chmod(0o700)
    session = SessionSpec("r01", "research", 1, "claude-sonnet-5-5", {}, "",
                          tmp_path, tmp_path / "session.jsonl", 0.25, "test", "http://127.0.0.1:1", tmp_path)
    result = ClaudeAdapter(executable=str(executable), timeout=10).run(session, None)
    assert result.status == "budget"
    assert result.estimated and result.cost_usd == pytest.approx(0.3)


def test_t7_transcript_audit(tmp_path):
    workdir, dev = tmp_path / "a", tmp_path / "dev"
    flagged = tmp_path / "b" / "thing.py"
    state = tmp_path / "events.jsonl"
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text("\n".join(json.dumps(event) for event in [
        {"type": "error", "message": "Reconnecting... 2/5 (workspace routing discovery timed out)"},
        {"type": "file_access", "path": str(flagged)},
        {"type": "file_access", "path": str(state)},
        {"type": "file_access", "path": str(workdir / "good.py")},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "input": {"command": 'python scratch.py "$QR_DEV_STORE"'}},
        ]}},
    ]))
    result = inspect(transcript, workdir, dev)
    assert [item["path"] for item in result["flagged"]] == [str(flagged), str(state)]
    assert result["scratch_analyses"] == 1


def test_sweep_plan():
    import tomllib

    from orchestrator.sweep import plan

    settings = tomllib.loads((Path(__file__).parents[1] / "config" / "sweep.example.toml").read_text())
    trials, projected = plan(settings)
    for n in (4, 8):
        lead_seeds = {trial.seed for label, trial in trials.items() if label.startswith(f"lead-n{n}-")}
        fix_seeds = {trial.seed for label, trial in trials.items() if label.startswith(f"fix-n{n}-") and trial.fix}
        assert fix_seeds == lead_seeds == {0, 1, 2}
    assert len(trials) == 31
    assert projected == 99.75
    assert trials["matched-n8-s0"].spend_limit == trials["lead-n8-s0"].spend_limit
    assert trials["shared-n4-s1"].structure == "shared"
    assert "shared-n4-s2" not in trials
    assert "independent-n4-s2" not in trials
    settings["main"]["pilot_usd"] = 10
    with pytest.raises(ValueError, match=r"100[.]75 USD"):
        plan(settings)


def test_workdirs_live_outside_the_trial(engine, tmp_path):
    seen = []

    def script(session, tool):
        seen.append(session.workdir)
        assert (session.workdir / "TASK.md").is_file()
        assert len(list((session.workdir / "baseline_factors").glob("*.py"))) == 10
        assert isinstance(session.brief["baseline"]["cv_pnl_bps"], float)
        # Nothing of the trial is reachable by walking up from the workdir.
        for up in range(1, 4):
            assert not (session.workdir / ("../" * up) / "events.jsonl").exists()
            assert not (session.workdir / ("../" * up) / "factors").exists()
        from orchestrator.adapter import scripted_agent
        scripted_agent(session, tool)

    trial = Scheduler(Trial(structure="independent", n=2), engine, FakeAdapter(script), tmp_path / "trial")
    trial.run()
    assert seen and not any(path.resolve().is_relative_to(trial.directory) for path in seen)
    assert all(not path.exists() for path in seen)  # temporary workdirs are removed
    assert list(trial.directory.glob("sessions/*/work/TASK.md"))  # archived copies stay


class _LoopBroker:
    round = 1

    def __init__(self):
        self.count, self.events = 0, []

    def activity(self, agent):
        return self.count

    def log(self, kind, **fields):
        self.events.append((kind, fields))


@pytest.mark.parametrize("busy_sessions,cap,expected", [
    (10, 1.0, 3),   # 0.30 per session: stops when less than the 0.25 minimum is left
    (1, 1.0, 2),    # second session does no tool work: idle stop
    (10, 5.0, 6),   # long budget: capped at MAX_RESEARCH_SESSIONS
])
def test_research_sessions_loop_until_budget_is_spent(engine, tmp_path, busy_sessions, cap, expected):
    scheduler = Scheduler(Trial(), engine, FakeAdapter(), tmp_path / "trial")
    scheduler.adapter = type("Paid", (), {"paid": True})()
    broker, calls = _LoopBroker(), []

    def session(broker_, endpoint, phase, agent, budget, assignment=None):
        calls.append(budget)
        if len(calls) <= busy_sessions:
            broker.count += 1
        return SessionResult(Path("t"), cost_usd=0.30)

    scheduler._session = session
    scheduler._research(broker, None, "r01", cap, None)
    assert len(calls) == expected
    assert all(budget <= cap for budget in calls)
    assert broker.events[-1][0] == "research_done"


def test_pool_diagnostic_picks_a_factor_even_when_all_scores_are_negative():
    from analysis.pool_diagnostic import select_pool

    class Scores:
        def evaluate(self, sources):
            return {"pnl_bps": -1.0 + 0.1 * len(sources)}

    assert select_pool(Scores(), {"a": "a", "b": "b"}) == ["a", "b"]


def test_attempts_count_across_sessions_of_one_round(engine, tmp_path):
    broker = Broker(tmp_path / "trial", engine, workers=1, structure="lead", researchers=["r01"], fix=True)
    try:
        broker.open_round(1)
        first = broker.open_session("r01", "research", 0.3)
        submitted = broker.call(first, "submit", {"source": MOMENTUM, "name": "momentum", "why": "test"})
        broker.call(first, "evaluate", {"ids": [submitted["factor_id"]]})
        broker.close_session(first, SessionResult(Path("a")))
        second = broker.open_session("r01", "research", 0.3)
        assert broker.call(second, "library", {})["ledger"]["attempts"] == 2
        brief = broker.brief(second)
        assert [item["id"] for item in brief["my_submissions_this_round"]] == [submitted["factor_id"]]
        broker.close_session(second, SessionResult(Path("b")))
    finally:
        broker.close()


def test_cli_wrapper_uses_checkout_from_agent_workdir(tmp_path):
    import subprocess

    from orchestrator.adapter import environment
    from orchestrator.tools import install_tools

    tools_dir = tmp_path / "tool bin"
    tools_dir.mkdir()
    install_tools(tools_dir)
    session = SessionSpec(
        "r01", "research", 1, "claude-sonnet-5-5", {}, "", tmp_path,
        tmp_path / "transcript.jsonl", 0.25, "test", "http://127.0.0.1:1", tmp_path,
        tools_dir=tools_dir,
    )
    result = subprocess.run(
        ["qr-evaluate", "--help"], cwd=tmp_path, env=environment(session), capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "--folds" in result.stdout


def test_claude_auth_check_uses_agent_environment(tmp_path, monkeypatch):
    executable = tmp_path / "claude"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "assert sys.argv[1:] == ['auth', 'status', '--json']\n"
        "assert pathlib.Path.home().resolve() == pathlib.Path.cwd()\n"
        "assert os.environ['CLAUDE_CODE_OAUTH_TOKEN'] == 'fixture-credential'\n"
        "print(json.dumps({'loggedIn':True, 'authMethod':'oauth_token', 'email':'private@example.invalid'}))\n"
    )
    executable.chmod(0o700)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    adapter = ClaudeAdapter(executable=str(executable))
    with pytest.raises(DispatchError, match="CLAUDE_CODE_OAUTH_TOKEN"):
        adapter.check_ready(["claude-sonnet-5-5"])
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "fixture-credential")
    assert adapter.check_ready(["claude-sonnet-5-5"]) == {
        "cli": str(executable), "authentication": "oauth_token",
    }


def test_missing_provider_result_is_a_failed_trial(engine, tmp_path):
    executable = tmp_path / "claude"
    executable.write_text(f"#!{sys.executable}\nprint('{{\"type\": \"system\", \"subtype\": \"init\"}}')\n")
    executable.chmod(0o700)
    scheduler = Scheduler(Trial(), engine, FakeAdapter(), tmp_path / "trial")
    scheduler.adapter = ClaudeAdapter(executable=str(executable), timeout=3)
    book = BudgetBook(tmp_path / "ledger.sqlite3", cap=2)

    with pytest.raises(DispatchError, match="missing_result"):
        scheduler.run(budget_book=book)

    events = list(read_events(scheduler.directory / "events.jsonl"))
    assert events[-1]["type"] == "trial_failed"
    assert not any(event["type"] == "trial_finished" for event in events)
    assert not (scheduler.directory / "summary.json").exists()
    assert book.available_usd() == 2


def test_claude_reads_large_brief_from_stdin(tmp_path):
    executable = tmp_path / "claude"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "assert len(sys.stdin.read()) == 300_000\n"
        "print(json.dumps({'type':'result', 'subtype':'success', 'total_cost_usd':0.1}))\n"
    )
    executable.chmod(0o700)
    session = SessionSpec(
        "r01", "research", 1, "claude-sonnet-5-5", {}, "a" * 300_000, tmp_path,
        tmp_path / "session.jsonl", 0.25, "test", "http://127.0.0.1:1", tmp_path,
    )

    result = ClaudeAdapter(executable=str(executable), timeout=3).run(session, None)

    assert result.status == "ok"
    assert result.cost_usd == 0.1


def test_solo_selects_in_one_unbudgeted_session(engine, tmp_path):
    from orchestrator.adapter import scripted_agent

    def script(session, tool):
        assert session.budget_usd is None
        assert tool("budget")["remaining_usd"] is None
        scripted_agent(session, tool)
        with pytest.raises(ValueError, match="final set is locked"):
            tool("evaluate")

    trial = Scheduler(Trial(structure="solo", rounds=1), engine, FakeAdapter(script), tmp_path / "trial")
    result = trial.run()

    events = list(read_events(trial.directory / "events.jsonl"))
    sessions = [event for event in events if event["type"] == "session_started"]
    assert len(sessions) == 1 and sessions[0]["budget_usd"] is None
    assert result["lead_model"] is None
    assert result["token_usage"]["total_tokens"] == 0
    assert result["baseline"]["cv_pnl_bps"] is not None
    assert result["final_set"] == replay(trial.directory / "events.jsonl")["final_set"]


def test_unbudgeted_codex_reports_usage_without_cutoff(tmp_path):
    from orchestrator.adapter import CodexAdapter

    executable = tmp_path / "codex"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "print(json.dumps({'type':'turn.completed','usage':"
        "{'input_tokens':150000,'cached_input_tokens':2000,'output_tokens':500}}))\n"
    )
    executable.chmod(0o700)
    session = SessionSpec(
        "r01", "research", 1, "gpt-6.2-sol", {}, "Select factors", tmp_path,
        tmp_path / "session.jsonl", None, "test", "http://127.0.0.1:1", tmp_path,
    )
    adapter = CodexAdapter(
        executable=str(executable), timeout=10,
        rates={"input_tokens": 2, "cached_input_tokens": 0.1, "output_tokens": 10},
    )

    result = adapter.run(session, None)

    assert result.status == "ok"
    assert result.tokens["input_tokens"] == 150000
    assert result.tokens["output_tokens"] == 500
    assert result.cost_usd > 0.25
