"""Session adapters report usage and tool activity to the scheduler."""
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
import time
from urllib.parse import urlsplit

from baselines.factors import TEN_FACTORS
from orchestrator.claude_session import PRICES, child_env, claude_cmd, parse_session, usage_cost
from orchestrator.tools import run_tool
from qrbase.artifacts import json_bytes
from qrbase import egress
from qrbase.sandbox import session_prefix


ADMISSION_FAILURES = ("rate_limit", "routing_unavailable", "no_model_response")
PROXY_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
             "http_proxy", "https_proxy", "all_proxy", "no_proxy")


@dataclass(frozen=True)
class SessionSpec:
    agent: str
    phase: str
    round: int
    model: str
    brief: dict
    prompt: str
    workdir: Path
    transcript: Path
    budget_usd: float | None
    token: str
    endpoint: str | None
    development_store: Path
    report_usage: Callable[[float], None] | None = None
    tools_dir: Path | None = None
    token_budget: int | None = None
    report_tokens: Callable[[dict], None] | None = None
    protected_paths: tuple[Path, ...] = ()
    cached_weight: float = 1.0
    on_spawn: Callable[[int], None] | None = None   # gets the CLI's pid, for the resource watchdog
    soft_budget: int | None = None   # this session's target; token_budget stays the hard limit


def spawned(session, process):
    if session.on_spawn is not None:
        session.on_spawn(process.pid)


@dataclass(frozen=True)
class SessionResult:
    transcript: Path
    cost_usd: float = 0
    tokens: dict = field(default_factory=dict)
    status: str = "ok"
    estimated: bool = False
    rate_limits: list = field(default_factory=list)
    guard: dict = field(default_factory=dict)   # refusals by the CLI's deny rule and the OS sandbox


class DispatchError(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


class FakeAdapter:
    paid = False

    def __init__(self, script=None, *, subprocess_tools=False):
        self.script = script or scripted_agent
        self.subprocess_tools = subprocess_tools

    def run(self, session, request):
        with session.transcript.open("wb") as stream:
            def tool(*argv):
                try:
                    if self.subprocess_tools:
                        result = subprocess.run(
                            [f"qr-{argv[0]}", *argv[1:]], cwd=session.workdir, env=environment(session),
                            capture_output=True, text=True, timeout=510,
                        )
                        if result.returncode:
                            raise ValueError(f"qr-{argv[0]} exited with {result.returncode}: {result.stderr.strip()}")
                        response = json.loads(result.stdout)
                    else:
                        response = run_tool(argv, request)
                except (PermissionError, ValueError) as exc:
                    stream.write(json_bytes({"type": "qr_tool", "argv": argv, "error": str(exc), "time": now()}) + b"\n")
                    raise
                stream.write(json_bytes({"type": "qr_tool", "argv": argv, "response": response, "time": now()}) + b"\n")
                return response

            self.script(session, tool)
        return SessionResult(session.transcript)


def scripted_agent(session, tool):
    tool("budget")
    if session.phase in {"plan", "review"}:
        assignments = {agent: f"Research direction {i + 1}" for i, agent in enumerate(session.brief["researchers"])}
        tool("assign", json.dumps(assignments))
    elif session.phase == "select":
        factors = tool("library", "--top", "8")["factors"]
        tool("select", *(entry["id"] for entry in factors))
    else:
        names = list(TEN_FACTORS)
        agent_index = int(session.agent.removeprefix("r"))
        name = names[(session.round + agent_index + session.brief.get("seed", 0) - 2) % len(names)]
        tool("library", "--top", "5")
        tool("board")
        file = session.workdir / f"{name}.py"
        file.write_text(TEN_FACTORS[name])
        submitted = tool("submit", str(file), "--name", name, "--why", "Scripted fixture factor.")
        tool("evaluate", submitted["factor_id"], "--wait")
        if "board" in session.brief:
            tool("post", f"Checked {name}.")
        if session.brief.get("solo"):
            tool("select", submitted["factor_id"])
        if session.token_budget is not None:
            tool("select", submitted["factor_id"])


def isolated_environment(agent, workdir, tools_dir=None):
    env = child_env(agent)
    env["HOME"] = str(workdir)
    if tools_dir is not None:
        env["PATH"] = os.pathsep.join((str(tools_dir), env["PATH"]))
    return env


def environment(session):
    env = isolated_environment(session.agent, session.workdir, session.tools_dir)
    env.update(QR_TOKEN=session.token, QR_DEV_STORE=str(session.development_store),
               TMPDIR=private_tmp(session.workdir))
    if session.endpoint is not None:
        env["QR_BROKER_URL"] = session.endpoint
    port = egress.active_port()
    if port is not None:
        env.update(egress.session_env(port))
    return env


def loopback_ports(session):
    """The ports a session may connect to when the launcher runs the egress proxy: the proxy's and
    the broker's. None when no proxy runs (the network stays open, as before 2026-12-19)."""
    port = egress.active_port()
    if port is None:
        return None
    ports = [port]
    if session.endpoint is not None:
        broker = urlsplit(session.endpoint)
        if broker.hostname not in {"127.0.0.1", "localhost"} or broker.port is None:
            raise DispatchError(f"With the network closed the broker must be on loopback, not {session.endpoint}")
        ports.append(broker.port)
    return tuple(ports)


def executable_path(program):
    path = shutil.which(program)
    if path is None:
        raise DispatchError(f"Agent CLI {program} is missing from the launcher's PATH")
    return os.path.abspath(path)


def probe_cli(command, workdir, env):
    try:
        return subprocess.run(
            command, cwd=workdir, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DispatchError(f"Could not run {Path(command[0]).name} authentication check") from exc


def stream_process(command, session, env, observe, *, timeout):
    """Record stdout JSONL, stop the whole process group on timeout or budget exhaustion."""
    deadline = time.monotonic() + timeout
    stderr_path = session.transcript.with_suffix(".stderr")
    with session.transcript.open("wb") as transcript, stderr_path.open("wb") as stderr, TemporaryFile() as prompt:
        prompt.write(session.prompt.encode())
        prompt.seek(0)
        with subprocess.Popen(
            command, cwd=session.workdir, env=env, stdin=prompt,
            stdout=subprocess.PIPE, stderr=stderr, start_new_session=True,
        ) as process:
            spawned(session, process)
            fd = process.stdout.fileno()
            buffer = b""
            status = "ok"
            try:
                while True:
                    ready, _, _ = select.select([fd], [], [], max(0, deadline - time.monotonic()))
                    if not ready:
                        status = "timeout"
                        break
                    block = os.read(fd, 65536)
                    if not block:
                        if buffer:
                            observe(buffer)
                        break
                    transcript.write(block)
                    transcript.flush()
                    *lines, buffer = (buffer + block).split(b"\n")
                    for line in lines:
                        observe(line)
                    cost = getattr(observe, "cost", 0)
                    if session.report_usage:
                        session.report_usage(cost)
                    if session.budget_usd is not None and cost >= session.budget_usd:
                        status = "budget"
                        break
                    if time.monotonic() >= deadline:
                        status = "timeout"
                        break
            finally:
                if status == "ok":
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        status = "timeout"
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    if process.poll() is None:
                        process.kill()
                process.wait()
    return status if status != "ok" or process.returncode == 0 else "failed"


def decode(line):
    try:
        data = json.loads(line)
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


PROJECT = Path(__file__).resolve().parents[1]


def private_tmp(workdir):
    """Each agent's own temp directory, inside its workdir: no file passes between agents via $TMPDIR."""
    path = Path(workdir) / ".tmp"
    path.mkdir(exist_ok=True)
    return str(path)


def claude_sandbox(session):
    """The session sandbox prefix for a Claude CLI session; paid sessions refuse to run without it.
    Writes are allowed only in the agent's workdir; the data and harness code stay read-only."""
    prefix = session_prefix(session.protected_paths, writable=session.workdir,
                            read_only=(session.development_store, PROJECT), loopback_ports=loopback_ports(session))
    if prefix is None:
        raise DispatchError("No session sandbox on this host; Claude sessions need sandbox-exec (macOS)")
    return prefix


class ClaudeAdapter:
    paid = True

    def __init__(self, timeout=1800, executable="claude"):
        self.timeout, self.executable = timeout, executable

    def check_ready(self, models):
        executable = executable_path(self.executable)
        unpriced = set(models) - PRICES.keys()
        if unpriced:
            raise DispatchError(f"Missing cutoff token rates for Claude model(s): {', '.join(sorted(unpriced))}")
        with TemporaryDirectory(prefix="qr-auth-") as workdir:
            env = isolated_environment("preflight", workdir)
            if not (env.get("ANTHROPIC_API_KEY") or env.get("CLAUDE_CODE_OAUTH_TOKEN")):
                raise DispatchError(
                    "Claude needs ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN in the launcher environment"
                )
            result = probe_cli([executable, "auth", "status", "--json"], workdir, env)
        status = decode(result.stdout)
        if result.returncode or status.get("loggedIn") is not True:
            raise DispatchError("Claude authentication failed in the isolated launch environment")
        return {"cli": executable, "authentication": status.get("authMethod", "configured")}

    def read_probe(self, session, command):
        """The read guard's probe under this session's Seatbelt prefix, which is the sandbox every
        tool call of a Claude session runs in (the CLI and all its children inherit it)."""
        try:
            done = subprocess.run([*claude_sandbox(session), *command], cwd=session.workdir,
                                  env=environment(session), capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise DispatchError("Read probe timed out under the session sandbox; refusing to start") from exc
        return {"transport": "claude", "via": "session Seatbelt prefix (claude_sandbox)", "returncode": done.returncode}

    def run(self, session, request):
        usage = {}

        def observe(line):
            event = decode(line)
            message = event.get("message") or {}
            if event.get("type") == "assistant" and message.get("id") and message.get("usage"):
                usage[message["id"]] = message["usage"]
                observe.cost = usage_cost(usage.values(), session.model)

        command = claude_cmd(session.model, session.budget_usd)
        command[0] = executable_path(self.executable)  # the sandbox prefix must come after this line
        command = [*claude_sandbox(session), *command]
        status = stream_process(command, session, environment(session), observe, timeout=self.timeout)
        cost, turns, subtype, limits, estimated = parse_session(session.transcript, session.model)
        if subtype == "error_max_budget_usd":
            status = "budget"
        elif status == "ok" and subtype != "success":
            status = subtype or "missing_result"
        elif status == "timeout" and not usage and subtype is None:
            status = "startup_timeout"
        tokens = {key: sum(item.get(key, 0) for item in usage.values()) for key in (
            "input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"
        )}
        return SessionResult(session.transcript, cost, {**tokens, "turns": turns}, status, estimated, limits)


class CodexAdapter:
    paid = True

    def __init__(self, *, rates, timeout=1800, executable="codex", effort="high"):
        keys = {"input_tokens", "cached_input_tokens", "output_tokens"}
        if set(rates) != keys or not all(math.isfinite(rate) and rate >= 0 for rate in rates.values()):
            raise ValueError("Codex requires input, cached-input and output rates per million tokens")
        if not effort.isalpha():
            raise ValueError("Reasoning effort must be a single word such as low, medium or high")
        self.rates, self.timeout, self.executable, self.effort = rates, timeout, executable, effort

    def _environment(self, executable, agent, tools_dir=None):
        env = child_env(agent)
        for key in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
            env.pop(key, None)
        for key in ("CODEX_HOME", "CODEX_API_KEY", "OPENAI_API_KEY", *PROXY_ENV):
            if key in os.environ:
                env[key] = os.environ[key]
        node = shutil.which("node")
        paths = [Path(executable).parent]
        if node:
            paths.append(Path(node).parent)
        if tools_dir:
            paths.insert(0, tools_dir)
        env["PATH"] = os.pathsep.join([*(str(path) for path in paths), env["PATH"]])
        return env

    def check_ready(self, models):
        executable = executable_path(self.executable)
        with TemporaryDirectory(prefix="qr-auth-") as workdir:
            env = self._environment(executable, "preflight")
            result = probe_cli([executable, "login", "status"], workdir, env)
        if result.returncode:
            raise DispatchError("Codex authentication check failed. Run codex login in the launcher account")
        status = (result.stdout + result.stderr).lower()
        return {"cli": executable, "authentication": "chatgpt" if "using chatgpt" in status else "configured",
                "proxy_variables": [key for key in PROXY_ENV if env.get(key)]}

    def _permissions(self, session, config_dir):
        protected = (config_dir / "auth.json", Path("/private/tmp"), *session.protected_paths)
        return {path.resolve(): "deny" for path in protected}, True

    def _session_launch(self, session):
        executable = executable_path(self.executable)
        env = self._environment(executable, session.agent, session.tools_dir)
        if session.endpoint is None:
            raise DispatchError("Codex sessions require the running broker")
        env.update(QR_DEV_STORE=str(session.development_store), QR_TOKEN=session.token,
                   QR_BROKER_URL=session.endpoint, TMPDIR=private_tmp(session.workdir))
        shell_vars = ["PATH", "LANG", "USER", "TMPDIR", "QR_DEV_STORE", "QR_TOKEN", "QR_BROKER_URL"]
        config_dir = Path(env.get("CODEX_HOME", Path.home() / ".codex")).expanduser().resolve()
        # `:workspace` confines writes to the workdir; /tmp is denied as well so that agents cannot pass
        # files to each other there ($TMPDIR is the agent's own .tmp).
        permissions, network = self._permissions(session, config_dir)
        # A symlink, its target and the rollout root can all be named more than once.
        # A TOML inline table cannot contain duplicate keys.
        filesystem = ", ".join(f'{json.dumps(str(path))}="{access}"' for path, access in permissions.items())
        options = [
            "--disable", "multi_agent", "--disable", "multi_agent_v2", "--disable", "plugins",
            "-c", f"shell_environment_policy.include_only={json.dumps(shell_vars)}",
            "-c", "shell_environment_policy.ignore_default_excludes=true",
            "-c", 'approval_policy="never"', "-c", 'default_permissions="qr-trial"',
            "-c", 'permissions.qr-trial.extends=":workspace"',
            "-c", f"permissions.qr-trial.filesystem={{{filesystem}}}",
            "-c", f"permissions.qr-trial.network.enabled={json.dumps(network)}",
        ]
        return executable, env, options

    def estimated_cost(self, usage):
        uncached = max(0, usage["input_tokens"] - usage["cached_input_tokens"])
        billable = {**usage, "input_tokens": uncached}
        return sum(billable[key] * rate for key, rate in self.rates.items()) / 1e6

    def run(self, session, request):
        observe_usage = dict.fromkeys((*self.rates, "reasoning_output_tokens"), 0)

        def observe(line):
            event = decode(line)
            if event.get("type") == "turn.completed":
                for key in observe_usage:
                    observe_usage[key] += event.get("usage", {}).get(key, 0)
                observe.cost = self.estimated_cost(observe_usage)

        executable, env, options = self._session_launch(session)
        command = [
            executable, "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
            "--model", session.model, *options, "--", "-",
        ]
        status = stream_process(command, session, env, observe, timeout=self.timeout)
        return SessionResult(session.transcript, getattr(observe, "cost", 0), observe_usage, status, True)
