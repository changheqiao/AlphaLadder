"""Run token-metered Claude Code sessions under the token rules of the Codex runs.

The token count is the Codex one: input plus output of every model request, with cache reads and
cache writes counted as input ("cached input is included"). The live meter reads the raw API
stream (`--include-partial-messages`): each request's `message_start` and `message_delta` carry its
full usage, while the `assistant` events alone carry only a snapshot from the start of the message.
The session's `result` event, when the CLI writes one, has the exact totals; it replaces the live
count when it is larger. Budget interrupts use the same `TokenMeter` and headroom as Codex.

Agents run with the scrubbed environment and their workdir as HOME, as in `ClaudeAdapter`. Do not
set `CLAUDE_CODE_SUBPROCESS_ENV_SCRUB`: it strips every variable named like `*_TOKEN`, `*_KEY` or
`*_SESSION` from the agents' shell commands, including the broker's `QR_TOKEN`, so no tool works
(this broke the first Sonnet run). As in `ClaudeAdapter`, the agents' shells can therefore read the
CLI credential.

Each session runs under `sandbox-exec` with `qrbase.sandbox.session_profile`: signals reach only
processes inside the session, and `protected_paths` cannot be read or written, as the Codex
`qr-trial` profile already enforces. The CLI also refuses `pkill` and `killall`. Both add no prompt
tokens. Refusals are counted per session (`guard`).
"""
import os
from pathlib import Path
import signal
import subprocess
import time
from tempfile import TemporaryDirectory

from orchestrator.adapter import (
    ClaudeAdapter, DispatchError, SessionResult, claude_sandbox, decode, environment, executable_path,
    isolated_environment, probe_cli, spawned,
)
from orchestrator.claude_session import DENIED_TOOLS, TOOLS, claude_cmd, usage_cost
from qrbase.sandbox import session_prefix, session_profile_sha256
from orchestrator.codex_app import TokenMeter, session_soft
from orchestrator.codex_exec import JsonlTail, signal_group
from qrbase.artifacts import json_bytes


EFFORTS = ("low", "medium", "high", "xhigh", "max")
SESSION_ENV = {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "DISABLE_AUTOUPDATER": "1",
}
USAGE_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
EXTRA_KEYS = ("cache_creation_input_tokens", "uncached_input_tokens", "requests")
LIMIT_WORDS = ("usage limit", "rate limit", "rate_limit", "hit your limit", "limit reached")
SANDBOX_REFUSAL = "operation not permitted"
SANDBOX_EXEC_FAILED = 71   # sandbox-exec's exit code when it cannot start the CLI


def tool_result_text(event):
    """Text of the tool results in a stream-json user event."""
    content = (event.get("message") or {}).get("content")
    parts = []
    for block in content if isinstance(content, list) else []:
        if isinstance(block, dict) and block.get("type") == "tool_result":
            inner = block.get("content")
            if isinstance(inner, str):
                parts.append(inner)
            elif isinstance(inner, list):
                parts.extend(item.get("text", "") for item in inner if isinstance(item, dict))
    return "\n".join(parts)


def merge_usage(old, raw):
    """One request's usage. Its fields only grow from message_start to message_delta."""
    usage = dict(old or {})
    for key in USAGE_KEYS:
        value = raw.get(key)
        if isinstance(value, int):
            usage[key] = max(usage.get(key, 0), value)
    thinking = (raw.get("output_tokens_details") or {}).get("thinking_tokens")
    if isinstance(thinking, int):
        usage["thinking_tokens"] = max(usage.get("thinking_tokens", 0), thinking)
    if isinstance(raw.get("cache_creation"), dict):
        usage["cache_creation"] = raw["cache_creation"]
    return usage


def request_input(usage):
    return sum(usage.get(key, 0) for key in USAGE_KEYS[:3])


def meter_totals(requests):
    """Cumulative usage in the Codex meter's terms, with the Claude split alongside."""
    requests = list(requests)

    def total(key):
        return sum(usage.get(key, 0) for usage in requests)

    return {
        "input_tokens": sum(request_input(usage) for usage in requests),
        "cached_input_tokens": total("cache_read_input_tokens"),
        "output_tokens": total("output_tokens"),
        "reasoning_output_tokens": total("thinking_tokens"),
        "cache_creation_input_tokens": total("cache_creation_input_tokens"),
        "uncached_input_tokens": total("input_tokens"),
        "requests": len(requests),
    }


def end_session(process, workdir):
    """Kill the CLI and everything it left behind. A background shell the agent started moves to its
    own process group and outlives the CLI (one polled the broker for an hour after its session), so
    kill the groups of the CLI's descendants and of any process naming the agent's private workdir."""
    own = os.getpgrp()
    marker = f"/{Path(workdir).parent.name}/{Path(workdir).name}"
    listing = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,pgid=,command="], capture_output=True, text=True).stdout
    rows = []
    for line in listing.splitlines():
        fields = line.split(None, 3)
        if len(fields) == 4 and fields[0].isdigit():
            rows.append((int(fields[0]), int(fields[1]), int(fields[2]), fields[3]))
    children = {}
    for pid, ppid, _, _ in rows:
        children.setdefault(ppid, []).append(pid)
    tree, stack = set(), [process.pid]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in tree:
                tree.add(child)
                stack.append(child)
    groups = {pgid for pid, _, pgid, command in rows if pid in tree or marker in command}
    for group in groups - {own, 0, 1}:
        try:
            os.killpg(group, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        signal_group(process, signal.SIGKILL)
    except PermissionError:  # macOS refuses a group whose members are all zombies already
        if process.poll() is None:
            process.kill()


class MeteredClaudeAdapter(ClaudeAdapter):
    def __init__(self, *, timeout=3600, executable="claude", effort="high", first_response_seconds=240, cli_wait=60,
                 result_grace=60):
        if effort not in EFFORTS:
            raise ValueError(f"Claude effort must be one of {', '.join(EFFORTS)}")
        super().__init__(timeout=timeout, executable=executable)
        self.effort, self.first_response_seconds, self.cli_wait = effort, first_response_seconds, cli_wait
        self.result_grace = result_grace  # seconds of silence after the final result before the session ends

    def resolve_cli(self):
        """The CLI's path. Claude Code's auto-updater, run by other Claude sessions on the machine,
        reinstalls the npm package and removes the CLI for a few seconds (this failed an Opus cell),
        so wait that out instead of failing the agent."""
        deadline = time.monotonic() + self.cli_wait
        while True:
            try:
                return executable_path(self.executable)
            except DispatchError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    def spawn(self, command, cli=None, **kwargs):
        """Start the CLI, waiting out a reinstall that removes it between lookup and start.

        Under the session sandbox argv[0] is `sandbox-exec`, so a missing CLI no longer raises
        FileNotFoundError: sandbox-exec starts and exits with code 71. Check the CLI path first, and
        retry when sandbox-exec exits with 71 at once."""
        deadline = time.monotonic() + self.cli_wait
        while True:
            try:
                if cli is not None and not os.access(cli, os.X_OK):
                    raise FileNotFoundError(cli)
                process = subprocess.Popen(command, **kwargs)
                if cli is None:
                    return process
                try:
                    code = process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    return process
                if code != SANDBOX_EXEC_FAILED:
                    return process
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream is not None:
                        stream.close()
                raise FileNotFoundError(cli)
            except FileNotFoundError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    def check_ready(self, models):
        self.resolve_cli()
        runtime = super().check_ready(models)
        with TemporaryDirectory(prefix="qr-auth-") as workdir:
            result = probe_cli([runtime["cli"], "--version"], workdir, isolated_environment("preflight", workdir))
        if result.returncode:
            raise DispatchError("Could not read the Claude CLI version")
        if session_prefix(()) is None:
            raise DispatchError("No session sandbox on this host; Claude sessions need sandbox-exec (macOS)")
        return {**runtime, "version": result.stdout.strip(), "effort": self.effort, "session_env": sorted(SESSION_ENV),
                "session_sandbox": {"tool": "sandbox-exec", "profile_sha256_without_paths": session_profile_sha256(),
                                    "protected": "session.protected_paths", "disallowed_tools": DENIED_TOOLS}}

    def probe(self, model):
        """One tiny model request from an isolated environment: is the API reachable again?"""
        command = claude_cmd(model, None)
        command[0] = self.resolve_cli()
        prefix = session_prefix(())
        if prefix is None:
            return False
        command = [*prefix, *command]     # the probe is a full CLI session too, so it runs sandboxed
        with TemporaryDirectory(prefix="qr-probe-") as workdir:
            env = {**isolated_environment("probe", workdir), **SESSION_ENV}
            try:
                done = subprocess.run(command, input="Reply with the single word ok.", capture_output=True,
                                      text=True, timeout=180, cwd=workdir, env=env)
            except (OSError, subprocess.TimeoutExpired):
                return False
        results = [event for event in map(decode, done.stdout.splitlines()) if event.get("type") == "result"]
        return bool(results) and results[-1].get("subtype") == "success" and not results[-1].get("is_error")

    def command(self, session):
        command = claude_cmd(session.model, None)
        command[0] = self.resolve_cli()          # the sandbox prefix must come after this line
        return [*claude_sandbox(session), *command, "--effort", self.effort, "--allowedTools", TOOLS,
                "--include-partial-messages"]

    def run(self, session, request):
        if session.token_budget is None:
            raise DispatchError("Metered Claude sessions need a token budget")
        command = self.command(session)
        cli = command[command.index("--model") - 2]   # claude_cmd: [cli, "-p", "--model", ...]
        env = {**environment(session), **SESSION_ENV}
        guard = {"denied_tool_calls": 0, "sandbox_refusals": 0}
        meter = TokenMeter(session.token_budget, session.cached_weight, session_soft(session))
        requests, latest, limits = {}, {}, []
        current, final, rejected, state, lingered = None, None, False, None, False
        last = {"at": time.monotonic(), "requests_at_result": None}
        tail = JsonlTail(session.transcript.with_name("line-times.jsonl"))
        start = time.monotonic()
        deadline = start + self.timeout
        first_response_deadline = min(deadline, start + self.first_response_seconds)
        with (
            session.transcript.open("wb") as transcript,
            session.transcript.with_suffix(".stderr").open("wb") as stderr,
            session.transcript.with_name("token-usage.jsonl").open("wb") as usage_log,
            self.spawn(command, cli=cli, cwd=session.workdir, env=env, stdin=subprocess.PIPE, stdout=transcript,
                       stderr=stderr, start_new_session=True) as process,
        ):
            spawned(session, process)

            def log(value):
                usage_log.write(json_bytes(value) + b"\n")
                usage_log.flush()

            def report(usage, peak, **note):
                latest.update({key: usage[key] for key in EXTRA_KEYS})
                if meter.update(usage, peak):
                    detail = {**meter.usage, **latest}
                    log({**detail, **note})
                    if session.report_tokens and meter.used:
                        session.report_tokens(detail)

            def collect():
                nonlocal current, final, rejected
                changed = False
                for event in tail.read(session.transcript):
                    kind = event.get("type")
                    last["at"] = time.monotonic()
                    if kind == "stream_event":
                        raw = event.get("event") or {}
                        if raw.get("type") == "message_start":
                            message = raw.get("message") or {}
                            current = event.get("api_message_id") or message.get("id") or f"request-{len(requests) + 1}"
                            requests[current] = merge_usage(requests.get(current), message.get("usage") or {})
                            changed = True
                        elif raw.get("type") == "message_delta":
                            key = event.get("api_message_id") or current
                            if key in requests:
                                requests[key] = merge_usage(requests[key], raw.get("usage") or {})
                                changed = True
                    elif kind == "rate_limit_event":
                        info = event.get("rate_limit_info") or {}
                        limits.append({key: info.get(key) for key in ("status", "rateLimitType", "resetsAt")} | {
                            "utilization": {name: (window or {}).get("utilization")
                                            for name, window in (info.get("unifiedWindows") or {}).items()},
                        })
                        rejected = rejected or info.get("status") == "rejected"
                    elif kind == "user":
                        guard["sandbox_refusals"] += tool_result_text(event).lower().count(SANDBOX_REFUSAL)
                    elif kind == "result":
                        final = event
                        last["requests_at_result"] = len(requests)
                        denials = event.get("permission_denials")
                        guard["denied_tool_calls"] = len(denials) if isinstance(denials, list) else 0
                if changed:
                    report(meter_totals(requests.values()), max(map(request_input, requests.values()), default=0))

            try:
                try:
                    process.stdin.write(session.prompt.encode())
                    process.stdin.close()
                except BrokenPipeError:
                    pass
                while process.poll() is None:
                    collect()
                    now = time.monotonic()
                    if state is None and meter.should_interrupt:
                        state = "token_budget"
                        log({"type": "token_budget_interrupt", "token_limit": meter.limit, "used": meter.used,
                             "headroom": meter.headroom})
                        deadline = min(deadline, now + 20)
                        signal_group(process, signal.SIGINT)
                    if now >= first_response_deadline and not meter.used:
                        state = state or "no_model_response"
                        break
                    if (final is not None and len(requests) == last["requests_at_result"]
                            and now - last["at"] >= self.result_grace):
                        # The agent's turn is over; only something it left running keeps the CLI alive.
                        lingered = True
                        log({"type": "ended_after_result", "grace_seconds": self.result_grace})
                        break
                    if now >= deadline:
                        state = state or "timeout"
                        break
                    time.sleep(0.2)
            finally:
                end_session(process, session.workdir)
                process.wait()
            collect()
            if final is not None:
                exact = merge_usage(None, final.get("usage") or {})
                if request_input(exact) + exact.get("output_tokens", 0) > meter.raw:
                    report({**meter_totals([exact]), "requests": len(requests)}, meter.peak_input, source="result")
        text = str((final or {}).get("result") or "").lower()
        succeeded = final is not None and final.get("subtype") == "success" and not final.get("is_error")
        limited = rejected or bool(final and final.get("is_error") and any(word in text for word in LIMIT_WORDS))
        api_failed = bool(final and final.get("is_error") and "api error" in text)
        if meter.exceeded:
            state = "token_budget_exceeded"
        elif limited and not succeeded and state != "token_budget":
            state = "rate_limit"
        elif not meter.used:
            state = "no_model_response"
        elif api_failed and state is None:
            state = "api_error"   # e.g. HTTP 403 when the network path is gone; an infrastructure failure
        elif state is None:
            state = "ok" if succeeded and (process.returncode == 0 or lingered) else "failed"
        if final is not None and isinstance(final.get("total_cost_usd"), (int, float)):
            cost, estimated = float(final["total_cost_usd"]), False
        else:
            cost, estimated = usage_cost(requests.values(), session.model), True
        tokens = {**meter.usage, **latest} if meter.usage else {}
        return SessionResult(session.transcript, cost, tokens, state, estimated, limits, guard)
