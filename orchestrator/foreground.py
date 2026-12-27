"""Single-tool MCP stdio server for a *pre-sandboxed* trial seat.

Launch with python -I -S -B .../foreground.py --sandboxed-qr-trial. The launcher
supplies OS isolation. The marker and FIFO checks only catch launch mistakes.
"""
import json
import os
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
import time


DEFAULT_TIMEOUT, MAX_TIMEOUT = 900, 3600
MAX_OUTPUT = 32 * 1024
MAX_REQUEST = 256 * 1024
PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
TOOL = {
    "name": "run",
    "description": "Run Bash in your seat directory. Waits for completion and returns exit_code, "
                   "combined output (first 32 KiB), timed_out and truncated. No stdin or background jobs.",
    "inputSchema": {
        "type": "object", "required": ["command"], "additionalProperties": False,
        "properties": {
            "command": {"type": "string", "minLength": 1},
            "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": MAX_TIMEOUT,
                                "default": DEFAULT_TIMEOUT},
        },
    },
}


def environment(work):
    env = {key: os.environ[key] for key in ("PATH", "QR_BROKER_URL", "QR_TOKEN", "QR_DEV_STORE")}
    url = env["QR_BROKER_URL"]
    folder = Path(url.removeprefix("fifo://"))
    if (not all(env.values()) or not url.startswith("fifo:///") or folder.is_symlink()
            or folder.parent.resolve() != work
            or not all(stat.S_ISFIFO((folder / name).lstat().st_mode) for name in ("request", "response"))):
        raise ValueError("Expected a private session broker")
    tmp = work / ".tmp"
    tmp.mkdir(mode=0o700, exist_ok=True)
    if tmp.is_symlink():
        raise ValueError("Invalid temporary directory")
    env.update(HOME=str(work), TMPDIR=str(tmp), LANG=os.environ.get("LANG", "en_US.UTF-8"))
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        value = os.environ.get(name, "1")
        env[name] = value if value.isascii() and value.isdecimal() else "1"
    return env


def run(command, timeout, work, env, connected):
    """Bound memory even for noisy jobs. Never stream command output to the MCP transport."""
    deadline = time.monotonic() + timeout
    output = bytearray()
    timed_out = False
    process = subprocess.Popen(
        ["/bin/bash", "--noprofile", "--norc", "-c", command], cwd=work, env=env,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
    )
    with process:
        try:
            fd = process.stdout.fileno()
            os.set_blocking(fd, False)
            reading = True
            while process.poll() is None:
                if not connected():
                    raise SystemExit(0)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                if select.select([fd] if reading else [], [], [], min(0.1, remaining))[0]:
                    chunk = os.read(fd, 65536)
                    reading = bool(chunk)
                    output.extend(chunk[:MAX_OUTPUT + 1 - len(output)])
        finally:
            # Also reap background work when Bash itself has already exited.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        # The shell may have exited before our first read. Never wait for a pipe
        # still held open by a descendant.
        while len(output) <= MAX_OUTPUT:
            try:
                chunk = os.read(fd, MAX_OUTPUT + 1 - len(output))
            except BlockingIOError:
                break
            if not chunk:
                break
            output.extend(chunk)
    return {"exit_code": 124 if timed_out else process.returncode, "timed_out": timed_out,
            "truncated": len(output) > MAX_OUTPUT, "output": output[:MAX_OUTPUT].decode("utf-8", "replace")}


def error(code, message):
    return {"error": {"code": code, "message": message}}


def call(params, work, env, connected):
    args = params.get("arguments")
    if (params.get("name") != "run" or not isinstance(args, dict)
            or set(args) - {"command", "timeout_seconds"}):
        return error(-32602, "Expected run(command, timeout_seconds?)")
    command, timeout = args.get("command"), args.get("timeout_seconds", DEFAULT_TIMEOUT)
    if (not isinstance(command, str) or not command.strip() or "\0" in command
            or type(timeout) is not int or not 1 <= timeout <= MAX_TIMEOUT):
        return error(-32602, "Expected a Bash command and an optional integer timeout of 1..3600 seconds")
    try:
        result = run(command, timeout, work, env, connected)
    except (OSError, ValueError) as exc:
        result = {"exit_code": 126, "output": str(exc), "timed_out": False, "truncated": False}
    return {"result": {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                       "isError": result["exit_code"] != 0}}


def frames(connected):
    pending = bytearray()
    while connected():
        if not select.select([0], [], [], 0.2)[0]:
            continue
        data = os.read(0, 65536)
        if not data:
            return
        pending.extend(data)
        while (end := pending.find(b"\n")) >= 0:
            if end > MAX_REQUEST or not connected():
                return
            yield pending[:end]
            del pending[:end + 1]
        if len(pending) > MAX_REQUEST:
            return


def serve(work, env):
    parent = os.getppid()
    # A sandbox wrapper may outlive the MCP client whose pipes it passed through.
    client = select.poll()
    client.register(1, select.POLLHUP | select.POLLERR)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    def connected():
        return not stopped and os.getppid() == parent and not client.poll(0)

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    initialized = ready = False
    for frame in frames(connected):
        try:
            message = json.loads(frame)
        except (ValueError, RecursionError):
            print(json.dumps({"jsonrpc": "2.0", "id": None, **error(-32700, "Parse error")}), flush=True)
            continue
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            print(json.dumps({"jsonrpc": "2.0", "id": None, **error(-32600, "Invalid request")}), flush=True)
            continue
        method, params = message.get("method"), message.get("params", {})
        if "id" not in message:
            if method == "notifications/initialized" and initialized:
                ready = True
            continue
        ident = message["id"]
        if type(ident) not in (int, str) or not isinstance(method, str):
            ident, response = None, error(-32600, "Invalid request")
        elif not isinstance(params, dict):
            response = error(-32602, "Invalid params")
        elif method == "initialize" and not initialized:
            version = params.get("protocolVersion")
            response = {"result": {"protocolVersion": version if version in PROTOCOLS else PROTOCOLS[0],
                                   "capabilities": {"tools": {}},
                                   "serverInfo": {"name": "qr-foreground", "version": "1.0.0"}}}
            initialized = True
        elif method == "ping":
            response = {"result": {}}
        elif not ready:
            response = error(-32002, "Not initialized")
        elif method == "tools/list":
            response = {"result": {"tools": [TOOL]}}
        elif method == "tools/call":
            response = call(params, work, env, connected)
        else:
            response = error(-32601, "Method not found")
        print(json.dumps({"jsonrpc": "2.0", "id": ident, **response}), flush=True)


def main():
    if sys.argv[1:] != ["--sandboxed-qr-trial"]:
        sys.exit("Only the sandboxed trial launcher may start this server")
    work = Path.cwd()
    try:
        env = environment(work)
    except (KeyError, OSError, ValueError):
        sys.exit("Expected a private session broker and trial environment")
    try:
        serve(work, env)
    except BrokenPipeError:
        pass


if __name__ == "__main__":
    main()
