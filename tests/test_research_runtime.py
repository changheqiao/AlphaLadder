"""Real foreground stdio and broker path, with synthetic messages and no model."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from analysis.research_support import idea_replay, outcomes, returned_hints
from orchestrator import local_broker, tools, trajectory
from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.events import read_events
from orchestrator.org import adaptive, checker, foreground_launch, prompts, sweep, template
from orchestrator.org.rules import Rules
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.scheduler import Trial
from research_runtime import host
from research_runtime.host import team
from research_runtime.host.progress import ResearchBroker, Window
from tests.test_foreground import server, start, result
from tests.test_rolling_broker import idea, session


def functional():
    t = template.load("functional")
    return replace(t, knob={**t.knob, "developer_tools": True})


@pytest.fixture
def desk(engine, tmp_path):
    rules = Rules(functional())
    b = ResearchBroker(tmp_path / "desk", engine, structure="token_team", researchers=rules.workers,
                       visibility="shared_ledger", rules=rules, binding="hard",
                       shared_runtime=True, budget_policy="rolling")
    try:
        b.open_round(1)
        b.open_step("idea", 1)
        yield b
    finally:
        b.close()


def advance(b, token, start, stop):
    for n in range(start, stop + 1):
        for _ in range(2):
            b.update_tokens(token, {"total_tokens": 100*n, "charged_tokens": 10*n})


def test_window_honors_new_attempts_and_delayed_reporting():
    win = Window(4)
    for i in range(1, 7):
        win.observe(4, i)
        win.observe(4, i)
        win.observe(4)
    win.observe(5)
    assert not win.check(True)[1] and not win.idle and win.requests == 6
    for i in range(7, 13):
        win.observe(5, i)
    assert not win.check(False)[1]
    assert win.check(True)[1] and not win.check(True)[1]
    for i in range(13, 41):
        win.observe(5, i)
        assert win.check(True)[1] == (i == 24)


def test_cheap_requests_defer_first_check_and_counters_restart_on_delivery():
    win = Window(0, target=1000)
    for i in range(1, 13):
        win.observe(0, i * 100, i)
        assert win.check(True)[1] == (i == 12)
    win.observe(1, charged=300)
    for i in range(13, 20):
        win.observe(1, i * 100, 300 + (i - 12) * 15)
        assert win.check(True)[1] == (i == 19)
    win.observe(2, charged=450)
    for i in range(20, 32):
        win.observe(2, i * 100, 1000)
        assert not win.check(True)[1]


def test_only_research_own_progress_no_budget_or_activity_change(desk, monkeypatch):
    b = desk
    with session(b, "r01", token_budget=600, label="s1") as one, session(b, "r02") as two:
        def check():
            return b.call(one, "research_check", {})
        advance(b, one, 1, 5)
        assert "reminder" not in check()
        b.call(two, "handover", {"ideas": [idea(1)]})
        advance(b, one, 6, 6)
        with monkeypatch.context() as mp:
            mp.setattr(b, "outstanding", lambda agent: ["job"])
            assert "reminder" not in check()
        assert "6 metered" in check()["reminder"]
        for _ in range(8):
            assert "reminder" not in check()
        with pytest.raises(ValueError):
            b.call(one, "research_checkpoint", {"evidence": "market details", "decision": "stop"})
        answer = {"evidence": "negative", "decision": "pivot"}
        b.call(one, "research_checkpoint", answer)
        with pytest.raises(ValueError):
            b.call(one, "research_checkpoint", answer)
        assert not b.activity_in_last_session("r01")
        assert b.call(one, "budget", {})["remaining_tokens"] == 540
        advance(b, one, 7, 18)
        assert "18 metered" in check()["reminder"]
        b.call(one, "handover", {"ideas": [idea(2)]})
        with pytest.raises(ValueError, match="Duplicate"):
            b.call(one, "handover", {"ideas": [idea(2)]})
        advance(b, one, 19, 23)
        assert "reminder" not in check()
        advance(b, one, 24, 24)
        assert "6 metered" in check()["reminder"]
        assert b.step_progress("r01") == 1
        assert b.windows[two].requests == 0
    assert not b.windows


def test_skip_self_reports_validated_and_protected(desk):
    b = desk
    b.toolbox.call("lead1", "lead", 1, dict(op="request", name="fmt", text="Shorten a note"))
    b.toolbox.call("r03", "code", 1, dict(op="claim", name="fmt"))
    pub = b.toolbox.call("r03", "code", 1, dict(op="publish", name="fmt",
                         text="Format notes for test", source="def fmt(x):\n    return x\n"))
    skip = dict(reason="already_local", name="fmt")
    with session(b, "r02", label="my-session") as token:
        for bad in [dict(skip, name="unknown"), dict(skip, note=1), dict(skip, reason="secret")]:
            with pytest.raises(ValueError):
                b.call(token, "research_skip", bad)
        for bad in [[], ["not_a_helper"], ["rank", "rank"], "rank"]:
            with pytest.raises(ValueError):
                b.call(token, "stats_called", dict(names=bad))
        assert b.call(token, "research_skip", skip) == {"recorded": True}
        with pytest.raises(ValueError):
            b.call(token, "research_skip", skip)
        assert not b.activity_in_last_session("r02")
    b.support_agent = "r03"
    support = b.open_session("r03", "support", None)
    for action, data in [("research_skip", skip), ("research_check", {}), ("stats_called", {"names": ["rank"]})]:
        with pytest.raises(ValueError, match="Research session"):
            b.call(support, action, data)
    b.close_session(support, SessionResult(b.directory / "t"))
    events = list(read_events(b.directory / "events.jsonl"))
    receipt, = [e for e in events if e["type"] == "tool_skipped"]
    assert receipt["sha256"] == pub["sha256"] and receipt["session"] == "my-session"
    assert not b.toolbox.export()["tools"]["fmt"]["fetches"]


def test_foreground_hints_and_math_receipts_in_one_channel(desk, tmp_path):
    b = desk
    work = tmp_path / "seat"
    work.mkdir()
    tools.install_tools(work)
    team.install_client(work)
    argv = host.launcher("codex", [])[5:]
    assert argv[-2] == str(host.ROOT / "seat.py")
    with session(b, "r01", token_budget=600) as token:
        def request(action, data):
            return b.call(token, action, data)
        with local_broker.channel(work, request, token) as endpoint:
            env = {"PATH": f"{work}:/usr/bin:/bin", "QR_BROKER_URL": endpoint,
                   "QR_TOKEN": token, "QR_DEV_STORE": str(work)}
            with server(work, env, argv) as process:
                advance(b, token, 1, 3)
                start(process, "printf 'def resid(x): return x + 1\\n' > a.py; cp a.py b.py; printf intact")
                first = result(process)
                assert first["output"] == "intact" and "resid" in first["private_reuse"]
                advance(b, token, 4, 6)
                start(process, "qr-python -c 'from research_runtime.stats import rank; "
                      "import pandas as pd; print(rank(pd.Series([2, 1])).sum())'")
                second = result(process)
                assert second["output"].strip() == "0.5", second
                assert "6 metered" in second["research_checkpoint"] and "private_reuse" not in second
                assert b.calls == {"rank": 1}
                start(process, "qr-research checkpoint negative pivot")
                assert json.loads(result(process)["output"]) == {"recorded": True}
                start(process, "printf error; exit 7")
                failed = result(process)
                assert failed["exit_code"] == 7 and "research_checkpoint" not in failed
                assert b.step_progress("r01") == 0


def test_reports_count_each_tail_once():
    events = [
        dict(type="research_reminder", session="a", request=6, idle=6, progress=7, charged=30),
        dict(type="research_decision", session="a", reminder_request=6, evidence="negative", decision="pivot"),
        dict(type="research_reminder", session="a", request=12, idle=12, progress=7, charged=60),
        dict(type="research_window", session="a", progress=8),
        dict(type="session_ended", phase="research", session="a", tokens={"charged_tokens": 75})]
    summary = outcomes(events)
    assert summary["charged_after_first_reminder"] == 45
    assert summary["reminded_sessions"] == summary["sessions_with_progress_later"] == 1
    assert [r["decision"] for r in summary["reminders"]] == ["pivot", None]


def test_returned_hints_ignore_echoed_output(tmp_path):
    root = tmp_path / "sessions" / "s"
    root.mkdir(parents=True)
    events = []
    for payload in [dict(output="research_checkpoint"), dict(output="", research_checkpoint="check"),
                    dict(output="", private_reuse="module"), dict(output="", research_notice_unavailable=True)]:
        item = dict(type="mcp_tool_call", server="qr_foreground", tool="run", arguments={"command": "echo"},
                    result={"content": [{"text": json.dumps(payload)}]})
        events.append(json.dumps(dict(type="item.completed", item=item)))
    (root / "transcript.jsonl").write_text("\n".join(events))
    stats = returned_hints(tmp_path, [dict(session="s", phase="research")])
    assert stats == dict(commands=4, checkpoints=1, private_hints=1, unavailable=1)


def test_idea_replay_ignores_post_session_audit_and_counts_distinct_receipts():
    def event(event_type, **data):
        return dict(type=event_type, agent="r01", phase="research", session="a", **data)

    events = [dict(type="trial_started", org={"seats": {"r01": {"role": "idea"}}}),
              event("session_started", token_budget=600),
              event("handover", kind="ideas", items=[{}, {}])]
    for i in range(1, 7):
        events.extend([event("token_usage", tokens=dict(total_tokens=i*100, charged_tokens=i*10))] * 2)
    events += [event("session_ended", tokens=dict(charged_tokens=60)), event("transcript_audit")]
    row, = idea_replay(events)
    assert row["eligible_at"] == [dict(request=6, gap=6, delivered=2, charged=60)]


def test_launcher_identifies_and_restores_v1():
    t = functional()
    rules = Rules(t)
    base = sweep.prompt_sha256(rules, "rolling", True)
    old_runtime, old_dirs = adaptive.RUNTIME, trajectory.CODE_DIRS
    with pytest.raises(RuntimeError, match="exit"):
        with host.installed():
            assert sweep.prompt_sha256(rules, "rolling", True) != base
            assert "Two testers previously" not in prompts.prompt(rules, "lead1", "rolling", True)
            assert "research_runtime" in trajectory.CODE_DIRS
            assert host.ROOT / "host" in sweep.hidden_paths(Path("out"))
            assert foreground_launch.launcher("exe", ["x"])[-2] == str(host.ROOT / "seat.py")
            assert host.version() in sweep.design_constants(t, "hard", "rolling", shared_runtime=True)
            for name in ("lab", "matrix", "committee", "red_team", "pods"):
                other = Rules(template.load(name))
                worker = prompts.prompt(other, "r01", "adaptive", True)
                assert "qr-toolbox" not in worker and "research_runtime.stats" in worker
                assert all("qr-research" not in prompts.prompt(other, a, "adaptive", True) for a in other.managers)
            raise RuntimeError("exit")
    assert sweep.prompt_sha256(rules, "rolling", True) == base
    assert (adaptive.RUNTIME, trajectory.CODE_DIRS) == (old_runtime, old_dirs)
    assert foreground_launch.launcher is host.BASE_LAUNCHER


def test_suggest_only_relevant_tools_preserves_other_options():
    org = dict(seat="test", directive={"text": "Try compact first."},
               toolbox={"tools": [{"name": n, "text": text} for n, text in [
                   ("fit", "For test"), ("compact", "Any role"), ("wanted", "Other"), ("no", "Unknown")]]})
    catalog = {"tickets": {t["name"]: {"requesters": ["r07"] if t["name"] == "wanted" else []}
                           for t in org["toolbox"]["tools"]}}
    suggestions = team.match_tools(org, "r07", catalog)
    assert [r["name"] for r in suggestions] == ["compact", "wanted", "fit"]
    assert len(org["toolbox"]["tools"]) == 4


class PrivateScripted(ScriptedOrg):
    def _worker(self, session, tool):
        if session.agent == "r01" and session.round == 1:
            for file in ("test_1.py", "test_2.py"):
                (session.workdir / file).write_text("def resid(x): return x + 76951\n")
        return super()._worker(session, tool)


@pytest.mark.parametrize("name", ["lab", "functional"])
def test_shared_scheduling_real_grants_and_private_briefs(engine, tmp_path, name):
    path = tmp_path / name
    desk = name == "functional"
    with host.installed():
        runner = sweep.OrgScheduler(
            Trial(structure="token_team", n=8, rounds=2, seed=1605851573), engine, FakeAdapter(), path,
            template=functional() if desk else template.load(name), binding="hard", jobs=2,
            budget_policy="rolling" if desk else "adaptive", shared_runtime=True,
            token_budget=1_500_000, cached_weight=.1)
        runner.adapter = PrivateScripted(early=desk, ideas=1)
        report = runner.run()
        assert not checker.check(path)["problems"]
        assert report["code"]["source_sha256"] == trajectory.code_identity()["source_sha256"]
        notes = {}
        sweep.behavior_result(path, notes, shared_runtime=True)
        research = json.loads((path / "behavior/research/summary.json").read_text())
        assert not notes and not research["missing_windows"]
        assert research["adoption"]["team_charged_tokens"] == report["charged_tokens"] <= 12_000_000
        assert research["adoption"]["library_enabled"] == desk
        sessions = path / "sessions"
        owner = json.loads((sessions / "02-r01-research-1/brief.json").read_text())
        assert "resid" in owner["research_tools"]["private"]
        neighbor = json.loads((sessions / "02-r02-research-1/brief.json").read_text())
        assert "private" not in neighbor["research_tools"]
        manager, = sessions.glob("01-*-direct-1/brief.json")
        text = manager.read_text()
        assert "test_1.py" not in text and "76951" not in text
        if desk:
            demand = json.loads(text)["toolbox"]["demand"]
            assert demand["cumulative_extra_definitions_by_kind"] == {"residual": 1}
            assert demand["minimum_service_tokens"] == 50_000
            assert any(json.loads(p.read_text())["research_tools"]["suggested"]
                       for p in sessions.glob("*-r01-research-*/brief.json"))
        else:
            assert "toolbox" not in text and "demand" not in text
