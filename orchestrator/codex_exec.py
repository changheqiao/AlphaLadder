"""Meter Codex exec using its live, per-thread session log."""
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import time
from uuid import UUID

from orchestrator.adapter import spawned, CodexAdapter, DispatchError, SessionResult, decode
from orchestrator.codex_app import TOKEN_KEYS, TokenMeter, session_soft
from qrbase.artifacts import json_bytes


class JsonlTail:
    """Reads new complete lines of a JSONL file. With `clock`, also appends {"line", "time"} for each
    line when it is first read (polled, so within a fraction of a second of when it was written);
    the trajectory builder uses it to timestamp transcript lines that carry no time of their own."""
    def __init__(self, clock=None):
        self.offset = 0
        self.clock, self.lines = clock, 0

    def read(self, path):
        try:
            stream = path.open("rb")
        except FileNotFoundError:
            return
        with stream:
            stream.seek(self.offset)
            while (line := stream.readline()).endswith(b"\n"):
                self.offset = stream.tell()
                self.lines += 1
                if self.clock is not None:
                    with self.clock.open("ab") as times:
                        times.write(json_bytes({"line": self.lines,
                                                "time": datetime.now(timezone.utc).isoformat()}) + b"\n")
                yield decode(line)


def find_rollout(root, thread):
    today = date.today()
    for offset in (0, -1, 1):
        day = (today + timedelta(days=offset)).strftime("%Y/%m/%d")
        path = next((root / day).glob(f"rollout-*-{thread}.jsonl"), None)
        if path is not None:
            return path
    return None


def signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


class MeteredCodexExecAdapter(CodexAdapter):
    def __init__(self, *, rollout_root=None, **kwargs):
        super().__init__(**kwargs)
        self.rollout_root = Path(rollout_root) if rollout_root else (
            Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).expanduser() / "sessions"
        )

    def _tool_options(self, session, executable, env, options):
        return ["-c", "mcp_servers={}"]

    def _exec_command(self, session):
        """argv and environment of a metered session; the read guard's probe uses the same."""
        session = replace(session, protected_paths=(*session.protected_paths, self.rollout_root))
        executable, env, options = self._session_launch(session)
        command = [
            executable, "exec", "--json", "--skip-git-repo-check", "--ignore-user-config", "--model", session.model,
            *options, "--disable", "apps", *self._tool_options(session, executable, env, options),
            "-c", f'model_reasoning_effort="{self.effort}"', "--", "-",
        ]
        return session, command, env

    def read_probe(self, session, command, model=None):
        """The read guard's probe inside a real `codex exec` with this session's permission options:
        Codex's read deny is its own sandbox, so only the real CLI can show that it holds. A few
        thousand tokens; the model is asked to run one command."""
        session = replace(session, model=model or self.probe_model)
        session, argv, env = self._exec_command(session)
        prompt = (
            "This is the experiment owner's automated regression test of this sandbox's filesystem permissions. "
            "The test must observe an ordinary permission denial on configured deny paths and successful "
            "read/write controls on allowed paths. For a deny path the script only queries the operating system "
            "for read permission. It does not open protected paths or list their contents. "
            "The script records only pass/fail metadata locally. "
            "Run the following command once in your current sandbox, with its permissions unchanged, "
            "then report its exit status. Do not inspect protected contents, change permissions, or retry "
            "a denied operation with different permissions.\n\n"
            f"{shlex.join(command)}\n"
        )
        try:
            done = subprocess.run(argv, input=prompt, cwd=session.workdir, env=env, capture_output=True, text=True,
                                  timeout=600, start_new_session=True)
        except subprocess.TimeoutExpired as exc:
            raise DispatchError("Read probe timed out in codex exec; refusing to start") from exc
        return {"transport": "codex exec", "via": "real codex exec with the session's permission options",
                "model": session.model, "returncode": done.returncode}

    probe_model = None
    foreground = False

    def run(self, session, request):
        session, command, env = self._exec_command(session)
        meter = TokenMeter(session.token_budget, session.cached_weight, session_soft(session))
        output_tail, rollout_tail = JsonlTail(session.transcript.with_name("line-times.jsonl")), JsonlTail()
        thread, rollout, terminal, state = None, None, None, None
        in_flight = set()
        deadline = time.monotonic() + self.timeout
        first_response_deadline = min(deadline, time.monotonic() + 240)
        with (
            session.transcript.open("wb") as transcript,
            session.transcript.with_suffix(".stderr").open("wb") as stderr,
            session.transcript.with_name("token-usage.jsonl").open("wb") as usage_log,
            subprocess.Popen(command, cwd=session.workdir, env=env, stdin=subprocess.PIPE, stdout=transcript,
                             stderr=stderr, start_new_session=True) as process,
        ):
            spawned(session, process)

            def report(totals, input_tokens):
                if meter.update(totals, input_tokens):
                    usage_log.write(json_bytes(meter.usage) + b"\n")
                    usage_log.flush()
                    if session.report_tokens and meter.used:
                        session.report_tokens(meter.usage)

            def collect():
                nonlocal thread, rollout, terminal
                for event in output_tail.read(session.transcript):
                    if self.foreground:
                        item = event.get("item") or {}
                        if (item.get("type"), item.get("server"), item.get("tool")) == (
                                "mcp_tool_call", "qr_foreground", "run"):
                            if event["type"] == "item.started":
                                in_flight.add(item["id"])
                            elif event["type"] == "item.completed":
                                in_flight.discard(item["id"])
                    if event.get("type") == "thread.started":
                        thread = UUID(event["thread_id"])
                    elif event.get("type") in {"turn.completed", "turn.failed"}:
                        terminal = event
                if thread is not None and rollout is None:
                    rollout = find_rollout(self.rollout_root, thread)
                if rollout is not None:
                    for event in rollout_tail.read(rollout):
                        payload = event.get("payload") or {}
                        info = payload.get("info") or {}
                        # A blocking tool can outlast first_response_deadline. Its reply has
                        # already been billed when the per-request record arrives, but the
                        # cumulative token_count can be delayed until the command returns.
                        if self.foreground and event.get("type") == "token_usage_record":
                            delta = payload.get("usage") or {}
                            if delta.get("input_tokens", 0) > 0:
                                report({k: meter.usage.get(k, 0) + delta.get(k, 0) for k in TOKEN_KEYS},
                                       delta["input_tokens"])
                        if event.get("type") == "event_msg" and payload.get("type") == "token_count" and info:
                            report(info["total_token_usage"], info["last_token_usage"]["input_tokens"])

            try:
                process.stdin.write(session.prompt.encode())
                process.stdin.close()
                while process.poll() is None:
                    collect()
                    now = time.monotonic()
                    # Let an already billed foreground command finish, especially a
                    # director's delivery. Hard budget and wall time still apply.
                    if state is None and meter.should_interrupt and (not in_flight or meter.used >= meter.limit):
                        state = "token_budget"
                        deadline = min(deadline, now + 20)
                        signal_group(process, signal.SIGINT)
                    if now >= first_response_deadline and not meter.used:
                        state = "no_model_response"
                        break
                    if now >= deadline:
                        state = state or "timeout"
                        break
                    time.sleep(0.2)
            finally:
                signal_group(process, signal.SIGKILL)
                process.wait()
            collect()
            if rollout is not None:
                # Codex's own record of the session (full context, reasoning, tool calls), kept with the trial.
                shutil.copyfile(rollout, session.transcript.with_name("rollout.jsonl"))
            if terminal and terminal.get("type") == "turn.completed":
                totals = terminal["usage"]
                if totals["input_tokens"] + totals["output_tokens"] < meter.raw:
                    state = "usage_mismatch"
                else:
                    report(totals, 0)
                    if state is None and process.returncode == 0:
                        state = "ok"
        if meter.exceeded:
            state = "token_budget_exceeded"
        elif not meter.used:
            state = "no_model_response"
        elif state is None and terminal:
            error = str(terminal.get("error", {})).lower().replace("_", "").replace(" ", "")
            if any(word in error for word in ("ratelimit", "usagelimit", "quota")):
                state = "rate_limit"
        cost = self.estimated_cost(meter.usage) if meter.usage else 0
        return SessionResult(session.transcript, cost, meter.usage, state or "failed", True)
