from dataclasses import replace
import json
import sys

import pytest

from orchestrator.adapter import FakeAdapter
from orchestrator.claude_exec import MeteredClaudeAdapter
from orchestrator.events import read_events
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.token_sweep import main as token_sweep


# Event shapes copied from Claude Code 2.1.332 stream-json with --include-partial-messages.
FAKE_CLAUDE = f"#!{sys.executable}\n" + '''
import json, os, signal, sys, time

args = sys.argv[1:]
if args == ["--version"]:
    print("9.9.9 (Claude Code)")
    sys.exit(0)
if args == ["auth", "status", "--json"]:
    print(json.dumps({"loggedIn": True, "authMethod": "oauth_token"}))
    sys.exit(0)
assert "--include-partial-messages" in args and "--max-budget-usd" not in args
assert args[args.index("--effort") + 1] == "high"
assert args[args.index("--allowedTools") + 1] == "Bash,Read,Edit,Write,Glob,Grep"
assert "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB" not in os.environ and os.environ["QR_TOKEN"]  # the scrub strips QR_TOKEN
assert os.path.realpath(os.environ["HOME"]) == os.path.realpath(os.getcwd())
mode = sys.stdin.read().strip()
totals = dict.fromkeys(("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"), 0)

def send(value):
    print(json.dumps(value), flush=True)

def result(subtype="success", is_error=False, text="Done.", extra=0):
    send({"type": "result", "subtype": subtype, "is_error": is_error, "result": text, "num_turns": 3,
          "total_cost_usd": 0.5, "usage": {**totals, "output_tokens": totals["output_tokens"] + extra}})

def request(n, cached=198_000, written=1_998, output=1_000):
    mid = f"msg_{n:04d}"
    start = {"input_tokens": 2, "cache_creation_input_tokens": written, "cache_read_input_tokens": cached,
             "output_tokens": 1}
    send({"type": "stream_event", "api_message_id": mid,
          "event": {"type": "message_start", "message": {"id": mid, "usage": start}}})
    send({"type": "assistant", "message": {"id": mid, "usage": start, "content": [{"type": "text", "text": "x"}]}})
    end = {**start, "output_tokens": output, "output_tokens_details": {"thinking_tokens": 200}}
    send({"type": "stream_event", "api_message_id": mid, "event": {"type": "message_delta", "usage": end}})
    for key in totals:
        totals[key] += end[key]

send({"type": "system", "subtype": "init", "model": "claude-sonnet-5-5"})
if mode == "limit":
    send({"type": "rate_limit_event", "rate_limit_info": {
        "status": "rejected", "rateLimitType": "seven_day", "unifiedWindows": {"seven_day": {"utilization": 1.0}}}})
    send({"type": "result", "subtype": "success", "is_error": True, "result": "You've hit your limit", "usage": totals})
    sys.exit(1)
if mode == "finish":
    request(1, cached=38_000)
    request(2, cached=38_000)
    result(extra=500)  # the result event counts tokens the stream did not show
    sys.exit(0)
if mode == "linger":  # the agent's turn ends but a background shell it started keeps the CLI alive
    import subprocess
    request(1, cached=38_000)
    result()
    child = subprocess.Popen(["sleep", "300"], start_new_session=True)
    open("linger.pid", "w").write(str(child.pid))
    time.sleep(300)

def stop(signum, frame):
    result("error_during_execution", True, "")
    sys.exit(0)

signal.signal(signal.SIGINT, stop)
n = 0
while True:
    n += 1
    request(n)
    time.sleep(0.6)
'''


def fake(tmp_path, source=FAKE_CLAUDE):
    executable = tmp_path / "claude"
    executable.write_text(source)
    executable.chmod(0o700)
    return executable


def session_for(tmp_path, prompt, recorded):
    from orchestrator.adapter import SessionSpec

    return SessionSpec(
        "r01", "research", 1, "claude-sonnet-5-5", {}, prompt, tmp_path, tmp_path / "transcript.jsonl",
        None, "test", "http://127.0.0.1:1", tmp_path, token_budget=1_800_000, report_tokens=recorded.append,
    )


def test_metered_claude_interrupts_from_stream_usage(tmp_path):
    recorded = []
    adapter = MeteredClaudeAdapter(executable=str(fake(tmp_path)), timeout=30)
    result = adapter.run(session_for(tmp_path, "budget", recorded), None)
    assert result.status == "token_budget"
    totals = [usage["total_tokens"] for usage in recorded]
    assert totals == sorted(totals) and len(set(totals)) == len(totals)
    # Each request is 200,000 input tokens and 1,000 output; headroom is 128,000 + 2 * 200,000.
    assert result.tokens["total_tokens"] == 7 * 201_000 == totals[-1]
    assert result.tokens["input_tokens"] == 7 * 200_000
    assert result.tokens["cached_input_tokens"] == 7 * 198_000
    assert result.tokens["cache_creation_input_tokens"] == 7 * 1_998
    assert result.tokens["reasoning_output_tokens"] == 7 * 200
    assert result.tokens["requests"] == 7
    assert (result.cost_usd, result.estimated) == (0.5, False)
    log = [json.loads(line) for line in (tmp_path / "token-usage.jsonl").read_text().splitlines()]
    assert any(row.get("type") == "token_budget_interrupt" for row in log)


def test_metered_claude_takes_the_larger_result_total(tmp_path):
    recorded = []
    adapter = MeteredClaudeAdapter(executable=str(fake(tmp_path)), timeout=30)
    result = adapter.run(session_for(tmp_path, "finish", recorded), None)
    assert result.status == "ok"
    totals = [usage["total_tokens"] for usage in recorded]
    assert totals[-1] == 82_500 and 82_000 in totals  # live count of both requests, then the result's
    assert result.tokens["total_tokens"] == 82_500
    assert result.tokens["requests"] == 2


def test_metered_claude_reports_a_rejected_rate_limit(tmp_path):
    adapter = MeteredClaudeAdapter(executable=str(fake(tmp_path)), timeout=30)
    result = adapter.run(session_for(tmp_path, "limit", []), None)
    assert result.status == "rate_limit"
    assert result.tokens == {}
    assert result.rate_limits[0]["status"] == "rejected"


def test_metered_claude_check_ready_records_the_cli_version(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "fixture-credential")
    runtime = MeteredClaudeAdapter(executable=str(fake(tmp_path))).check_ready(["claude-sonnet-5-5"])
    assert runtime["version"] == "9.9.9 (Claude Code)"
    assert runtime["authentication"] == "oauth_token"
    with pytest.raises(ValueError, match="effort"):
        MeteredClaudeAdapter(effort="extreme")


TEAM_CLAUDE = f"#!{sys.executable}\n" + '''
import json, os, subprocess, sys
from pathlib import Path

prompt = sys.stdin.read()
brief = json.loads(prompt.rsplit("\\n\\n", 1)[1])
assert set(brief) - {"continuation"} == {"direction", "research_seed", "token_budget", "baseline"}
assert "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB" not in os.environ and os.environ["QR_TOKEN"]  # the scrub strips QR_TOKEN

def send(value):
    print(json.dumps(value), flush=True)

def tool(*argv):
    done = subprocess.run([f"qr-{argv[0]}", *argv[1:]], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)

usage = {"input_tokens": 2, "cache_creation_input_tokens": 1_000, "cache_read_input_tokens": 9_000, "output_tokens": 300}
send({"type": "stream_event", "api_message_id": "msg_1",
      "event": {"type": "message_start", "message": {"id": "msg_1", "usage": usage}}})
assert tool("budget")["token_budget"] == brief["token_budget"]
if "continuation" in brief:  # v2.1: a later session with budget left; this one stops without tool work
    send({"type": "result", "subtype": "success", "is_error": False, "result": "done", "usage": usage,
          "total_cost_usd": 0.01})
    sys.exit(0)
index = brief["research_seed"] % 10   # the environment no longer names the agent
factor = sorted(Path("baseline_factors").glob("*.py"))[index]
submitted = tool("submit", str(factor), "--name", factor.stem, "--why", "Fixture factor.")
tool("evaluate", submitted["factor_id"], "--wait")
tool("select", submitted["factor_id"])
send({"type": "result", "subtype": "success", "is_error": False, "result": "done", "usage": usage,
      "total_cost_usd": 0.01})
'''


def test_claude_token_team_runs_tools_through_the_broker(engine, tmp_path):
    # The fixture store is not the frozen development split, so build with the fake adapter (as the
    # other Claude tests do), then swap in the metered adapter with the HTTP broker the CLI needs.
    trial = Scheduler(Trial(structure="token_team", n=2, rounds=1), engine, FakeAdapter(), tmp_path / "team",
                      jobs=2, http=True, token_budget=1_800_000)
    trial.adapter = MeteredClaudeAdapter(executable=str(fake(tmp_path, TEAM_CLAUDE)), timeout=120)
    result = trial.run()
    assert {agent: entry["status"] for agent, entry in result["agents"].items()} == {"r01": "ok", "r02": "ok"}
    # Each agent: one working session, then one continuation (v2.1) that does no tool work and ends it.
    assert result["total_tokens"] == 2 * 2 * 10_302
    events = list(read_events(trial.directory / "events.jsonl"))
    assert len([event for event in events if event["type"] == "nominate"]) == 2
    assert all(not event["flagged"] for event in events if event["type"] == "transcript_audit")
    assert result["final_set"]


def test_token_sweep_rejects_codex_rates_for_claude(tmp_path):
    code = token_sweep(["--data", str(tmp_path), "--output", str(tmp_path / "runs"), "--name", "claude",
                        "--model", "claude-sonnet-5-5", "--transport", "claude", "--arms", "1",
                        "--rates", "{}"])
    assert code == 2
    assert not (tmp_path / "runs" / "token-experiments" / "claude").exists()


def test_metered_claude_keeps_the_broker_token_in_agent_shells():
    from orchestrator.claude_exec import SESSION_ENV

    # Claude Code's subprocess scrub removes every *_TOKEN variable, QR_TOKEN included.
    assert "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB" not in SESSION_ENV


def test_metered_claude_needs_a_token_budget(tmp_path):
    adapter = MeteredClaudeAdapter(executable=str(fake(tmp_path)), timeout=5)
    with pytest.raises(Exception, match="token budget"):
        adapter.run(replace(session_for(tmp_path, "finish", []), token_budget=None), None)


def test_metered_claude_waits_out_a_cli_reinstall(tmp_path):
    import os
    import threading
    import time

    # Claude Code's auto-updater reinstalls the npm package and removes the CLI for a few seconds.
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir()
    staged = fake(tmp_path)

    def reinstall():
        time.sleep(2)
        os.rename(staged, path)

    threading.Thread(target=reinstall, daemon=True).start()
    adapter = MeteredClaudeAdapter(executable=str(path), timeout=30, cli_wait=20)
    result = adapter.run(session_for(tmp_path, "finish", []), None)
    assert result.status == "ok"
    with pytest.raises(Exception, match="missing"):
        MeteredClaudeAdapter(executable=str(tmp_path / "absent"), cli_wait=1).resolve_cli()


def test_skip_cells_keeps_the_order_of_the_rest():
    from orchestrator.token_sweep import PROTOCOL_SEEDS, plan_cells, skip_cells

    cells = plan_cells("resume", PROTOCOL_SEEDS[:3], (1, 2, 4, 8))
    done = [f"n{n:02d}-s{seed}" for seed, n in cells[:3]]
    rest = skip_cells(cells, done)
    assert rest == cells[3:]
    with pytest.raises(ValueError, match="not in this design"):
        skip_cells(cells, ["n16-s1605851573"])


def test_metered_claude_ends_a_session_that_lingers_after_its_result(tmp_path):
    import os
    import time

    adapter = MeteredClaudeAdapter(executable=str(fake(tmp_path)), timeout=60, result_grace=1)
    started = time.monotonic()
    result = adapter.run(session_for(tmp_path, "linger", []), None)
    assert result.status == "ok" and time.monotonic() - started < 20
    assert result.tokens["total_tokens"] == 41_000
    child = int((tmp_path / "linger.pid").read_text())
    for _ in range(60):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the agent's background process outlived its session")
    log = [json.loads(line) for line in (tmp_path / "token-usage.jsonl").read_text().splitlines()]
    assert any(row.get("type") == "ended_after_result" for row in log)


def test_metered_claude_charges_cache_reads_at_the_weight(tmp_path):
    # Protocol v3: with a cached-input weight the same stream is charged less and runs longer.
    plain = MeteredClaudeAdapter(executable=str(fake(tmp_path)), timeout=30).run(
        session_for(tmp_path, "budget", []), None)
    weighted = MeteredClaudeAdapter(executable=str(fake(tmp_path)), timeout=30).run(
        replace(session_for(tmp_path, "budget", []), cached_weight=0.1), None)
    assert plain.tokens["charged_tokens"] == plain.tokens["total_tokens"]
    assert weighted.tokens["charged_tokens"] < 0.5 * weighted.tokens["total_tokens"]
    assert weighted.tokens["total_tokens"] > plain.tokens["total_tokens"]


GUARD_CLAUDE = f"#!{sys.executable}\n" + '''
import json, sys
args = sys.argv[1:]
assert args[args.index("--disallowedTools") + 1] == "Bash(pkill *),Bash(killall *)"
mode = sys.stdin.read().strip()
usage = {"input_tokens": 2, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1_000, "output_tokens": 50}
def send(value):
    print(json.dumps(value), flush=True)
send({"type": "stream_event", "api_message_id": "m1",
      "event": {"type": "message_start", "message": {"id": "m1", "usage": usage}}})
send({"type": "user", "message": {"content": [{"type": "tool_result", "content": "kill: 123: Operation not permitted"},
                                              {"type": "tool_result", "content": [{"type": "text",
                                               "text": "cat: x: Operation not permitted"}]}]}})
if mode == "api403":
    send({"type": "result", "subtype": "success", "is_error": True, "usage": usage,
          "result": "API Error: Request blocked before it reached Anthropic's API (HTTP 403)"})
    sys.exit(1)
send({"type": "result", "subtype": "success", "is_error": False, "result": "done", "usage": usage,
      "total_cost_usd": 0.01, "permission_denials": [{"tool_name": "Bash", "tool_input": {"command": "pkill -f cat"}}]})
'''


def test_metered_claude_counts_guard_hits_and_api_errors(tmp_path):
    adapter = MeteredClaudeAdapter(executable=str(fake(tmp_path, GUARD_CLAUDE)), timeout=30, result_grace=1)
    result = adapter.run(session_for(tmp_path, "guard", []), None)
    assert result.status == "ok"
    assert result.guard == {"denied_tool_calls": 1, "sandbox_refusals": 2}
    blocked = adapter.run(session_for(tmp_path, "api403", []), None)
    assert blocked.status == "api_error"   # an infrastructure failure: the sweep pauses and probes


def test_metered_claude_stops_at_a_soft_target(tmp_path):
    # Requests of 201k each; the hard limit alone would allow 7, the 500k target stops it after 3.
    adapter = MeteredClaudeAdapter(executable=str(fake(tmp_path)), timeout=30)
    result = adapter.run(replace(session_for(tmp_path, "budget", []), soft_budget=500_000), None)
    assert result.status == "token_budget" and result.tokens["total_tokens"] == 3 * 201_000
