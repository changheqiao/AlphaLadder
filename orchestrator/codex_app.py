"""Run token-metered Codex threads through the bundled App Server protocol."""
from dataclasses import dataclass, field
import os
import select
import signal
import subprocess
import time

from orchestrator.adapter import CodexAdapter, SessionResult, decode, spawned
from qrbase.artifacts import json_bytes


TOKEN_KEYS = {
    "input_tokens": "inputTokens",
    "cached_input_tokens": "cachedInputTokens",
    "output_tokens": "outputTokens",
    "reasoning_output_tokens": "reasoningOutputTokens",
}


def session_soft(session):
    """A soft target only when it is below the hard limit; otherwise the plain v3 rule applies."""
    soft = getattr(session, "soft_budget", None)
    return soft if soft is not None and soft < session.token_budget else None


def charged(usage, cached_weight=1.0):
    """Tokens charged against a budget: a cached input token counts `cached_weight` of a token.

    `input_tokens` includes cached input, as Codex reports it. With weight 1 this is the plain
    input + output count of protocols v2 and v2.1. A weight near the price ratio (cache reads cost
    about a tenth of fresh input) makes the budget track real spend, so re-reading a long context
    no longer eats most of an agent's budget.
    """
    cached = usage.get("cached_input_tokens", 0)
    return usage.get("input_tokens", 0) - (1 - cached_weight) * cached + usage.get("output_tokens", 0)


@dataclass
class TokenMeter:
    limit: int
    cached_weight: float = 1.0
    soft: int | None = None   # stop here without a reserve: a round's or session's target below the limit
    usage: dict = field(default_factory=dict)
    peak_input: int = 0

    def __post_init__(self):
        if not 0 < self.cached_weight <= 1:
            raise ValueError("The cached-input weight must be in (0, 1]")

    def update(self, totals, input_tokens):
        usage = {key: totals.get(key, 0) for key in TOKEN_KEYS}
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        if usage["total_tokens"] < self.raw:
            raise ValueError("Codex cumulative usage decreased within one thread")
        usage["charged_tokens"] = round(charged(usage, self.cached_weight))
        changed = usage != self.usage
        self.usage = usage
        self.peak_input = max(self.peak_input, input_tokens)
        return changed

    @property
    def raw(self):
        return self.usage.get("total_tokens", 0)

    @property
    def used(self):
        """Charged tokens: input + output when the cached weight is 1."""
        return self.usage.get("charged_tokens", 0)

    @property
    def headroom(self):
        # Reserve one response plus up to twice the largest input seen so far, at the cached rate
        # (the next request re-reads the context from cache). With weight 1 this is the v2.1 rule.
        return min(self.limit, round(128_000 + 2 * self.cached_weight * self.peak_input))

    @property
    def exceeded(self):
        # A request that misses the cache costs its full input, not the cached rate. Allow one such
        # miss before calling the budget broken; with weight 1 the allowance is zero, as in v2.1.
        return self.used > self.limit + (1 - self.cached_weight) * self.peak_input

    @property
    def should_interrupt(self):
        if self.used <= 0:
            return False
        return self.used + self.headroom >= self.limit or (self.soft is not None and self.used >= self.soft)


class AppServer:
    def __init__(self, process, transcript):
        self.process, self.transcript = process, transcript
        self.pending = bytearray()

    def send(self, message):
        self.process.stdin.write(json_bytes(message) + b"\n")
        self.process.stdin.flush()

    def request(self, id_, method, params):
        self.send({"id": id_, "method": method, "params": params})

    def receive(self, deadline):
        fd = self.process.stdout.fileno()
        while b"\n" not in self.pending:
            ready, _, _ = select.select([fd], [], [], max(0, deadline - time.monotonic()))
            if not ready:
                raise TimeoutError
            block = os.read(fd, 65536)
            if not block:
                raise EOFError
            self.pending.extend(block)
        end = self.pending.index(b"\n") + 1
        line = bytes(self.pending[:end])
        del self.pending[:end]
        self.transcript.write(line)
        self.transcript.flush()
        return decode(line)


class MeteredCodexAdapter(CodexAdapter):
    def run(self, session, request):
        meter = TokenMeter(session.token_budget, session.cached_weight, session_soft(session))
        executable, env, options = self._session_launch(session)
        command = [executable, "app-server", *options, "-c", "mcp_servers={}",
                   "-c", f'model_reasoning_effort="{self.effort}"']
        state, stopped = "failed", False
        error = None
        deadline = time.monotonic() + self.timeout
        with session.transcript.open("wb") as transcript, session.transcript.with_suffix(".stderr").open("wb") as stderr:
            with subprocess.Popen(
                command, cwd=session.workdir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=stderr, start_new_session=True,
            ) as process:
                spawned(session, process)
                rpc = AppServer(process, transcript)
                try:
                    rpc.request(1, "initialize", {
                        "clientInfo": {"name": "qr-harness", "version": "1"},
                        "capabilities": {"experimentalApi": False, "requestAttestation": False},
                    })
                    while True:
                        message = rpc.receive(deadline)
                        method = message.get("method")
                        params = message.get("params") or {}
                        if "id" in message and method is not None:
                            rpc.send({"id": message["id"], "error": {"code": -32601, "message": "Unsupported client request"}})
                        elif "error" in message and message.get("id") == 4:
                            # The turn may have finished while the interrupt was in flight.
                            continue
                        elif "error" in message:
                            error = message["error"]
                            break
                        elif message.get("id") == 1:
                            rpc.send({"method": "initialized"})
                            rpc.request(2, "thread/start", {
                                "model": session.model, "modelProvider": "openai",
                                "cwd": str(session.workdir), "ephemeral": True, "approvalPolicy": "never",
                            })
                        elif message.get("id") == 2:
                            thread = message["result"]["thread"]["id"]
                            rpc.request(3, "turn/start", {
                                "threadId": thread,
                                "input": [{"type": "text", "text": session.prompt, "text_elements": []}],
                                "serviceTierForTurn": "default",
                            })
                        elif method == "thread/tokenUsage/updated":
                            snapshot = params["tokenUsage"]
                            totals = {key: snapshot["total"].get(source, 0) for key, source in TOKEN_KEYS.items()}
                            meter.update(totals, snapshot["last"].get("inputTokens", 0))
                            if session.report_tokens:
                                session.report_tokens(meter.usage)
                            if meter.should_interrupt and not stopped:
                                stopped = True
                                transcript.write(json_bytes({
                                    "type": "token_budget_interrupt", "token_limit": meter.limit,
                                    "used": meter.used, "headroom": meter.headroom,
                                }) + b"\n")
                                transcript.flush()
                                rpc.request(4, "turn/interrupt", {
                                    "threadId": params["threadId"], "turnId": params["turnId"],
                                })
                                deadline = min(deadline, time.monotonic() + 30)
                        elif method == "turn/completed":
                            turn = params["turn"]
                            error = turn.get("error")
                            if turn["status"] == "completed":
                                state = "ok"
                            elif turn["status"] == "interrupted" and stopped:
                                state = "token_budget"
                            break
                except TimeoutError:
                    state = "timeout"
                except (EOFError, BrokenPipeError):
                    pass
                finally:
                    try:
                        process.stdin.close()
                        process.wait(timeout=3)
                    except (BrokenPipeError, subprocess.TimeoutExpired):
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
        if meter.exceeded:
            state = "token_budget_exceeded"
        elif state in {"ok", "token_budget"} and not meter.used:
            state = "missing_token_usage"
        elif error is not None:
            message = str(error).lower()
            compact = message.replace("_", "").replace(" ", "")
            if any(word in compact for word in ("ratelimit", "usagelimit", "quota")):
                state = "rate_limit"
            elif not meter.used and "workspace routing discovery" in message:
                state = "routing_unavailable"
        cost = self.estimated_cost(meter.usage) if meter.usage else 0
        return SessionResult(session.transcript, cost, meter.usage, state, True)
