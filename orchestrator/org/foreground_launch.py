"""Expose only one synchronous command tool to rolling Codex seats.

The transport is stdio. The server itself runs *inside* the same OS profile as the
read probe. No command or tool argument can change the executable, cwd or profile.
"""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from orchestrator.adapter import DispatchError, PROJECT

SERVER = "qr_foreground"
ENV_KEYS = ("PATH", "LANG", "TMPDIR", "QR_DEV_STORE", "QR_BROKER_URL", "QR_TOKEN")


def launcher(executable, options):
    return [executable, "sandbox", "-P", "qr-trial", *options, "--", sys.executable,
            "-I", "-S", "-B", str(PROJECT / "orchestrator" / "foreground.py"), "--sandboxed-qr-trial"]


def check_command(executable, options, work, env, command):
    """Run the read and network challenge through the real stdio server without a model."""
    messages = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/call", "params": {
            "name": "run", "arguments": {"command": shlex.join(command), "timeout_seconds": 45}}},
    ]
    stream = "".join(json.dumps({"jsonrpc": "2.0", **m}) + "\n" for m in messages)
    with tempfile.TemporaryDirectory(dir=work.parent) as private:
        clean = {k: env[k] for k in ENV_KEYS if k in env}
        clean.update(HOME=private, CODEX_HOME=private)
        result = subprocess.run(launcher(executable, options), cwd=work, env=clean, input=stream,
                                capture_output=True, text=True, timeout=60)
    try:
        reply = json.loads(result.stdout.splitlines()[-1])
        body = json.loads(reply["result"]["content"][0]["text"])
        if result.returncode or reply["id"] != 2 or body["exit_code"] != 0:
            raise DispatchError("Foreground sandbox challenge failed")
    except (KeyError, ValueError, IndexError, TypeError) as exc:
        raise DispatchError("Foreground sandbox returned no valid command result") from exc


def tool_options(session, executable, env, options):
    if sys.platform != "darwin" or not session.endpoint.startswith("fifo://"):
        raise DispatchError("Foreground commands require the local macOS private FIFO profile")
    # This directory is outside the seat, hidden by the temp-root deny and cleaned
    # with its workdir. Never alter the user's catalog, settings or login.
    private = Path(tempfile.mkdtemp(dir=session.workdir.parent, prefix="command-profile-")).resolve()
    catalog_file = private / "models.json"
    safe_env = {k: env[k] for k in ("PATH", "LANG") if k in env}
    safe_env.update(CODEX_HOME=str(private), HOME=str(private))
    try:
        raw = subprocess.run([executable, "debug", "models", "--bundled"], cwd=private, env=safe_env,
                             stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=20)
        model = next(item for item in json.loads(raw.stdout)["models"] if item["slug"] == session.model)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, StopIteration) as exc:
        raise DispatchError(f"Cannot load bundled tool settings for {session.model}") from exc
    # Feature flags alone leave the model's code_mode_only and async shell defaults in effect.
    model.pop("tool_mode", None)
    model["shell_type"] = "disabled"
    catalog_file.write_text(json.dumps({"models": [model]}))
    cmd = launcher(executable, options)
    # The only noninteractive tool is the same sandboxed seat Bash. None of the
    # user's configured MCP servers, hooks or shell profiles participate.
    config = (f'{{command={json.dumps(cmd[0])},args={json.dumps(cmd[1:])},'
              f'cwd={json.dumps(str(session.workdir.resolve()))},env_vars={json.dumps(ENV_KEYS)},'
              f'env={{CODEX_HOME={json.dumps(str(private))}}},required=true,'
              'enabled_tools=["run"],tools={run={approval_mode="approve"}},'
              'startup_timeout_sec=30,tool_timeout_sec=3660}')
    return ["-c", f"model_catalog_json={json.dumps(str(catalog_file))}",
            "--disable", "code_mode", "--disable", "code_mode_only", "--disable", "shell_tool",
            "-c", f"mcp_servers={{{SERVER}={config}}}"]
