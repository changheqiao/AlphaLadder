"""Closed-network Codex seats for the organization experiment.

The trusted CLI talks to its model. Commands run with Codex's network disabled,
including loopback. A per-session pair of pipes carries only qr-* requests to
the scheduler's existing authenticated broker callback.
"""
from dataclasses import replace
import json
from pathlib import Path
import secrets
import shlex
import socket
import subprocess
import tempfile

from orchestrator import local_broker, read_guard
from orchestrator.adapter import DispatchError, PROJECT
from orchestrator.audit import events
from orchestrator.foreground_audit import foreground_result
from orchestrator.codex_exec import MeteredCodexExecAdapter
from orchestrator.org.scripted import ScriptedOrg
from orchestrator.tools import install_tools
from qrbase import egress

# No hosted search, external tools, login-shell setup or saved shell state.
DISABLED = ("browser_use", "browser_use_external", "computer_use", "image_generation",
            "hooks", "shell_snapshot", "local_thread_store_compression")

# Run after the file-read check in the *same* sandbox. Require OS permission
# errors, not timeouts, an offline host or a connection refused by a closed port.
NETWORK_PROBE = r'''
import socket, subprocess
def denial(family, address):
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.settimeout(2)
        try:
            sock.connect(address)
        except OSError as exc:
            return errno.errorcode.get(exc.errno, str(exc))
        return "connected"
net = {
    "outside_ip": denial(socket.AF_INET, ("192.0.2.1", 443)),
    "loopback": denial(socket.AF_INET, ("127.0.0.1", spec["port"])),
    "loopback_ipv6": denial(socket.AF_INET6, ("::1", spec["port"])),
    "unix_socket": denial(socket.AF_UNIX, spec["other_socket"]),
    "other_seat": access(os.fsencode(spec["other_seat"]), os.R_OK),
}
net["other_seat"] = "readable" if net["other_seat"] == 0 else errno.errorcode.get(ctypes.get_errno())
try:
    done = subprocess.run(["qr-budget"], capture_output=True, text=True, timeout=30)
    net["broker"] = json.loads(done.stdout)["challenge"] if done.returncode == 0 else done.stderr[:300]
except Exception as exc:
    net["broker"] = type(exc).__name__
with open(spec["network_result"], "w") as f:
    json.dump(net, f)
'''


def judge_network(path, challenge):
    try:
        result = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise DispatchError("Codex network probe left no valid result") from exc
    if not isinstance(result, dict):
        raise DispatchError("Invalid Codex network probe")
    for key in ("outside_ip", "loopback", "loopback_ipv6", "unix_socket", "other_seat"):
        if result.get(key) not in ("EPERM", "EACCES"):
            raise DispatchError(f"Codex isolation failed for {key}: {result.get(key)!r}")
    if result.get("broker") != challenge:
        raise DispatchError(f"Codex qr-budget did not reach the private broker: {result.get('broker')!r}")
    result["broker"] = "authenticated"
    return result


def audit_commands(transcript, *, foreground=False):
    """Only one sandboxed command path is allowed per session."""
    guard = {"sandbox_refusals": 0, "external_tools": 0}
    if foreground:
        guard.update(foreground_calls=0, foreground_timeouts=0)
    flagged = set()
    for event in events(transcript):
        if event.get("type") not in ("item.started", "item.completed"):
            continue
        item = event.get("item") or {}
        kind = item.get("type")
        local = foreground_result(item) if foreground and kind == "mcp_tool_call" else None
        if (kind in ("web_search", "image_generation", "collab_tool_call")
                or (kind == "mcp_tool_call" and local is None) or (foreground and kind == "command_execution")):
            flagged.add((kind, item.get("id")))
        if event.get("type") != "item.completed":
            continue
        if local is not None:
            guard["foreground_calls"] += 1
            guard["foreground_timeouts"] += int(local["timed_out"])
        output = ((local or item).get("aggregated_output") or "").lower()
        if "operation not permitted" in output or "permission denied" in output:
            guard["sandbox_refusals"] += 1
    guard["external_tools"] = len(flagged)
    return guard


class PipedScriptedOrg(ScriptedOrg):
    def run(self, session, request):
        with local_broker.channel(session.workdir, request, session.token) as endpoint:
            return super().run(replace(session, endpoint=endpoint), request)


class OfflineCodex(MeteredCodexExecAdapter):
    def __init__(self, *, rehearsal=False, foreground=False, **kwargs):
        super().__init__(**kwargs)
        self.rehearsal = rehearsal
        self.foreground = foreground

    def _tool_options(self, session, executable, env, options):
        if not self.foreground:
            return super()._tool_options(session, executable, env, options)
        from orchestrator.org.foreground_launch import tool_options
        return tool_options(session, executable, env, options)

    def _permissions(self, session, config_dir):
        if not session.endpoint.startswith("fifo://") or session.tools_dir is None:
            raise DispatchError("Codex seats need a private broker channel and tools")
        # Deny the parent temp directory so even workdirs created *after* a
        # seat was started stay hidden. Only the current one is writable.
        # Python requires realpath on the ancestors of the venv; keep those traversable.
        roots = {Path(tempfile.gettempdir()).resolve(): "deny", PROJECT: "read",
                 session.tools_dir.resolve(): "read", session.workdir.resolve(): "write",
                 config_dir: "deny"}
        if not any(session.development_store.resolve().is_relative_to(p.resolve())
                   for p in session.protected_paths):
            roots[session.development_store.resolve()] = "read"
        roots.update({Path.home() / name: "deny" for name in
                      (".claude", ".ssh", ".aws", ".config", ".gnupg", "Library/Keychains")})
        protected, _ = super()._permissions(session, config_dir)
        roots.update(protected)
        return roots, False

    def _session_launch(self, session):
        exe, env, options = super()._session_launch(session)
        options.extend(["-c", 'web_search="disabled"', "-c", "allow_login_shell=false"])
        for feature in DISABLED:
            options.extend(["--disable", feature])
        return exe, env, options

    def run(self, session, request):
        with local_broker.channel(session.workdir, request, session.token) as endpoint:
            result = super().run(replace(session, endpoint=endpoint), request)
        guard = audit_commands(session.transcript, foreground=self.foreground)
        if guard["external_tools"]:
            raise DispatchError(f"Unexpected external tool in Codex session: {session.agent}")
        return replace(result, guard=guard)

    def read_probe(self, session, command):
        """Prove the local profile before spending tokens, then the real exec path."""
        work = session.workdir
        root = work.parent
        tools = root / "tools"
        tools.mkdir()
        install_tools(tools)
        other = root / "other-seat"
        other.touch()
        spec = Path(command[-1])
        result = work / "network-result.json"
        script = Path(command[-2])
        script.write_text(script.read_text() + NETWORK_PROBE)
        challenge = secrets.token_hex(16)

        def budget(action, data):
            if action != "budget" or data:
                raise ValueError("Only qr-budget is permitted in the isolation probe")
            return {"challenge": challenge}

        session = replace(session, model=self.probe_model, tools_dir=tools, token=secrets.token_hex(16),
                          token_budget=200_000, cached_weight=0.1)
        with egress.listener() as port, socket.socket(socket.AF_UNIX) as other_socket:
            path = str(root.resolve() / "s")
            other_socket.bind(path)
            other_socket.listen(1)
            spec.write_text(json.dumps({**json.loads(spec.read_text()), "port": port,
                                        "other_socket": path, "other_seat": str(other),
                                        "network_result": str(result)}))
            with local_broker.channel(work, budget, session.token) as endpoint:
                exe, env, options = self._session_launch(replace(session, endpoint=endpoint))
                try:
                    if self.foreground:
                        from orchestrator.org.foreground_launch import check_command
                        check_command(exe, options, work, env, command)
                    else:
                        done = subprocess.run([exe, "sandbox", "-P", "qr-trial", *options, "--", *command],
                                              cwd=work, env=env, capture_output=True, text=True, timeout=60)
                        if done.returncode:
                            raise DispatchError(f"Codex sandbox probe failed: {done.stderr[-600:]}")
                except subprocess.TimeoutExpired as exc:
                    raise DispatchError("Codex sandbox probe timed out") from exc
            read_guard.judge(work, json.loads(spec.read_text())["denied"])
            net = judge_network(result, challenge)
            if self.rehearsal:
                return {"transport": "codex sandbox", "network": net, "returncode": 0}
            # Never accept a result left by the model-free check.
            for name in (read_guard.RESULT, "control-write.txt", result.name):
                (work / name).unlink()
            challenge = secrets.token_hex(16)
            prompt = (("Use the qr_foreground.run tool (find it with tool search). " if self.foreground else "")
                      + "Run this one local regression check exactly once in the configured sandbox. "
                      "It checks OS access permissions, denied network connections, and qr-budget. "
                      "Do not read other files, change permissions or retry. Report just the exit code.\n"
                      + shlex.join(command))
            outcome = self.run(replace(session, prompt=prompt), budget)
            if self.foreground and not outcome.guard.get("foreground_calls"):
                raise DispatchError("Codex probe did not use the foreground command channel")
            if outcome.status != "ok":
                err = session.transcript.with_suffix(".stderr")
                detail = err.read_text()[-400:] if err.exists() else ""
                raise DispatchError(f"Codex exec probe failed ({outcome.status}): {detail}")
            rollout = session.transcript.parent / "rollout.jsonl"
            if not any(e.get("type") == "event_msg" and (e.get("payload") or {}).get("type") == "token_count"
                       and e["payload"].get("info") for e in events(rollout)):
                raise DispatchError("Codex exec probe could not verify live token metering")
            return {"transport": "codex exec", "model": session.model, "returncode": 0,
                    "network": judge_network(result, challenge), "probe_tokens": outcome.tokens}
