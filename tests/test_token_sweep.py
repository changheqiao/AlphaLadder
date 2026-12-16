from dataclasses import replace
import json
from pathlib import Path
import sys
from threading import Event

import pytest

from orchestrator.adapter import DispatchError, FakeAdapter, SessionResult, SessionSpec
from orchestrator.codex_app import MeteredCodexAdapter
from orchestrator.codex_exec import MeteredCodexExecAdapter
from orchestrator.events import read_events, replay
from orchestrator.scheduler import Scheduler, Trial
from score.manifest import make_manifest


def test_codex_app_interrupts_from_live_usage(tmp_path):
    executable = tmp_path / "codex"
    executable.write_text(f"#!{sys.executable}\n" + '''
import json
import sys

def send(value):
    print(json.dumps(value), flush=True)

def update(value):
    send({"method":"thread/tokenUsage/updated","params":{
        "threadId":"thread","turnId":"turn","tokenUsage":{
            "total":{"inputTokens":value-5000,"outputTokens":5000,"cachedInputTokens":value-50000},
            "last":{"inputTokens":40000},
        },
    }})

for line in sys.stdin:
    request=json.loads(line)
    method=request.get("method")
    if method=="initialize":
        send({"id":1,"result":{}})
    if method=="thread/start":
        send({"id":2,"result":{"thread":{"id":"thread"}}})
    if method=="turn/start":
        send({"id":3,"result":{"turn":{"id":"turn"}}})
        if request["params"]["input"][0]["text"]=="Routing probe":
            send({"method":"turn/completed","params":{"threadId":"thread","turn":{
                "status":"failed","error":{"message":"workspace routing discovery timed out"},
            }}})
            continue
        update(1_500_000)
        update(1_650_000)
    if method=="turn/interrupt":
        assert request["params"]=={"threadId":"thread","turnId":"turn"}
        update(1_690_000)
        send({"id":4,"result":{}})
        send({"method":"turn/completed","params":{"threadId":"thread","turn":{"status":"interrupted"}}})
''')
    executable.chmod(0o700)
    recorded = []
    session = SessionSpec(
        "r01","research",1,"gpt-6.2-sol",{},"Research",tmp_path,tmp_path/"session.jsonl",
        None,"test","http://127.0.0.1:1",tmp_path,token_budget=1_800_000,report_tokens=recorded.append,
    )
    adapter = MeteredCodexAdapter(
        executable=str(executable), timeout=20,
        rates={"input_tokens":2,"cached_input_tokens":0.1,"output_tokens":10},
    )
    result = adapter.run(session, None)
    assert result.status == "token_budget"
    assert result.tokens["total_tokens"] == 1_690_000
    assert [usage["total_tokens"] for usage in recorded] == [1_500_000, 1_650_000, 1_690_000]
    failed = adapter.run(replace(session, prompt="Routing probe", transcript=tmp_path / "unavailable.jsonl"), None)
    assert failed.status == "routing_unavailable"
    assert failed.tokens == {}


def test_codex_exec_interrupts_from_rollout_usage(tmp_path, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")
    executable = tmp_path / "codex"
    rollout_root = tmp_path / "rollouts"
    executable.write_text(f"#!{sys.executable}\nROLLOUT_ROOT = {str(rollout_root)!r}\n" + '''
from datetime import date
import json
import os
from pathlib import Path
import signal
import sys
import time

assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:8888"
sys.stdin.read()
thread = "9a1464e9-5395-4d34-8b94-8fd307ae8546"
path = Path(ROLLOUT_ROOT) / date.today().strftime("%Y/%m/%d") / f"rollout-0000-{thread}.jsonl"
path.parent.mkdir(parents=True)

def update(total):
    usage = {"input_tokens": total - 5000, "output_tokens": 5000, "cached_input_tokens": total - 50000}
    event = {"type": "event_msg", "payload": {"type": "token_count", "info": {
        "total_token_usage": usage, "last_token_usage": {"input_tokens": 40000},
    }}}
    with path.open("a") as log:
        log.write(json.dumps(event) + "\\n")

def interrupt(signum, frame):
    update(1_690_000)
    sys.exit(130)

signal.signal(signal.SIGINT, interrupt)
print(json.dumps({"type": "thread.started", "thread_id": thread}), flush=True)
update(1_500_000)
update(1_650_000)
while True:
    time.sleep(0.1)
''')
    executable.chmod(0o700)
    recorded = []
    session = SessionSpec(
        "r01", "research", 1, "gpt-6.2-sol", {}, "Research", tmp_path, tmp_path / "exec.jsonl",
        None, "test", "http://127.0.0.1:1", tmp_path, token_budget=1_800_000, report_tokens=recorded.append,
    )
    adapter = MeteredCodexExecAdapter(
        executable=str(executable), rollout_root=rollout_root, timeout=10,
        rates={"input_tokens": 2, "cached_input_tokens": 0.1, "output_tokens": 10},
    )
    result = adapter.run(session, None)
    assert result.status == "token_budget"
    assert result.tokens["total_tokens"] == 1_690_000
    assert [usage["total_tokens"] for usage in recorded] == [1_500_000, 1_650_000, 1_690_000]
    assert len((tmp_path / "token-usage.jsonl").read_text().splitlines()) == 3


def test_codex_exec_stops_at_a_soft_target(tmp_path, monkeypatch):
    # Far below the 100M hard limit; the 1.6M target stops the session after the 1.65M update.
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")
    executable = tmp_path / "codex"
    rollout_root = tmp_path / "rollouts"
    executable.write_text(f"#!{sys.executable}\nROLLOUT_ROOT = {str(rollout_root)!r}\n" + '''
from datetime import date
import json
import os
from pathlib import Path
import signal
import sys
import time

assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:8888"
sys.stdin.read()
thread = "9a1464e9-5395-4d34-8b94-8fd307ae8546"
path = Path(ROLLOUT_ROOT) / date.today().strftime("%Y/%m/%d") / f"rollout-0000-{thread}.jsonl"
path.parent.mkdir(parents=True)

def update(total):
    usage = {"input_tokens": total - 5000, "output_tokens": 5000, "cached_input_tokens": total - 50000}
    event = {"type": "event_msg", "payload": {"type": "token_count", "info": {
        "total_token_usage": usage, "last_token_usage": {"input_tokens": 40000},
    }}}
    with path.open("a") as log:
        log.write(json.dumps(event) + "\\n")

def interrupt(signum, frame):
    update(1_690_000)
    sys.exit(130)

signal.signal(signal.SIGINT, interrupt)
print(json.dumps({"type": "thread.started", "thread_id": thread}), flush=True)
update(1_500_000)
update(1_650_000)
while True:
    time.sleep(0.1)
''')
    executable.chmod(0o700)
    recorded = []
    session = SessionSpec(
        "r01", "research", 1, "gpt-6.2-sol", {}, "Research", tmp_path, tmp_path / "exec.jsonl",
        None, "test", "http://127.0.0.1:1", tmp_path, token_budget=100_000_000, report_tokens=recorded.append, soft_budget=1_600_000,
    )
    adapter = MeteredCodexExecAdapter(
        executable=str(executable), rollout_root=rollout_root, timeout=10,
        rates={"input_tokens": 2, "cached_input_tokens": 0.1, "output_tokens": 10},
    )
    result = adapter.run(session, None)
    assert result.status == "token_budget"
    assert result.tokens["total_tokens"] == 1_690_000
    assert [usage["total_tokens"] for usage in recorded] == [1_500_000, 1_650_000, 1_690_000]
    assert len((tmp_path / "token-usage.jsonl").read_text().splitlines()) == 3


def test_token_team_uses_two_sessions_and_bundles_the_result(engine, tmp_path: Path):
    trial = Scheduler(
        Trial(structure="token_team", n=2, rounds=1), engine, FakeAdapter(), tmp_path/"team",
        token_budget=1_800_000,
    )
    result = trial.run()
    events = list(read_events(trial.directory/"events.jsonl"))
    starts = [event for event in events if event["type"]=="session_started"]
    assert {event["agent"] for event in starts} == {"r01", "r02"}
    assert len(starts) == 2
    assert all(event["token_budget"] == 1_800_000 for event in starts)
    assert len([event for event in events if event["type"] == "nominate"]) == 2
    assert result["final_set"] == replay(trial.directory/"events.jsonl")["final_set"]
    assert make_manifest([trial.directory])["runs"]["team"]["token_budget_per_agent"] == 1_800_000


def test_startup_routing_failure_stops_queued_agents(engine, tmp_path):
    class UnavailableAdapter(FakeAdapter):
        def run(self, session, request):
            return SessionResult(session.transcript, status="routing_unavailable")

    trial = Scheduler(
        Trial(structure="token_team", n=4, rounds=1), engine, UnavailableAdapter(), tmp_path / "blocked",
        jobs=4, token_budget=1_800_000,
    )
    with pytest.raises(DispatchError, match="r01 \\(routing_unavailable\\)"):
        trial.run()
    events = list(read_events(trial.directory / "events.jsonl"))
    starts = [event["agent"] for event in events if event["type"] == "session_started"]
    assert starts == ["r01"]
    ledger = json.loads((trial.directory / "agent_ledger.json").read_text())
    assert ledger["r02"]["status"] == "not_started_routing_unavailable"
    assert events[-1]["type"] == "trial_failed"


def test_next_agent_starts_after_the_first_model_response(engine, tmp_path):
    second_started = Event()

    class StaggeredAdapter(FakeAdapter):
        def run(self, session, request):
            if session.agent == "r01":
                assert not second_started.wait(0.1)
                session.report_tokens({"total_tokens": 50})
                assert second_started.wait(5)
            else:
                second_started.set()
            return super().run(session, request)

    trial = Scheduler(
        Trial(structure="token_team", n=2, rounds=1), engine, StaggeredAdapter(), tmp_path / "staggered",
        jobs=2, token_budget=1_800_000,
    )
    trial.run()
    events = list(read_events(trial.directory / "events.jsonl"))
    first = next(event["seq"] for event in events if event["type"] == "token_usage" and event["agent"] == "r01")
    second = next(event["seq"] for event in events if event["type"] == "session_started" and event["agent"] == "r02")
    assert first < second
