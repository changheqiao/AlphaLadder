"""Protocol and lifetime tests for the isolated foreground interpreter. No model or network."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

import pytest

from orchestrator import foreground, local_broker, tools


ARGV = [sys.executable, "-I", "-S", "-B", str(Path(foreground.__file__).resolve()), "--sandboxed-qr-trial"]


@pytest.fixture
def seat(tmp_path):
    tools.install_tools(tmp_path)
    with local_broker.channel(tmp_path, lambda action, _: {"action": action}, "test-token") as endpoint:
        yield {"PATH": f"{tmp_path}:/usr/bin:/bin", "LANG": "en_US.UTF-8", "HOME": "/invalid",
               "TMPDIR": "/invalid", "QR_DEV_STORE": str(tmp_path / "dev"), "QR_BROKER_URL": endpoint,
               "QR_TOKEN": "test-token", "BASH_ENV": "/invalid", "PYTHONPATH": "/invalid",
               "OPENAI_API_KEY": "not-a-real-key", "OMP_NUM_THREADS": "2"}


def send(process, method, params=None, ident=1):
    rpc = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if ident is not None:
        rpc["id"] = ident
    process.stdin.write(json.dumps(rpc).encode() + b"\n")
    process.stdin.flush()


def receive(process, ident=1):
    assert select.select([process.stdout], [], [], 6)[0], "no MCP response"
    message = json.loads(process.stdout.readline())
    assert message["jsonrpc"] == "2.0" and message["id"] == ident
    return message


@contextmanager
def server(work, env, argv=ARGV):
    with subprocess.Popen(argv, cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as process:
        try:
            send(process, "initialize", {"protocolVersion": "2025-06-18"}, ident="init")
            init = receive(process, "init")["result"]
            assert init["protocolVersion"] == "2025-06-18" and init["capabilities"] == {"tools": {}}
            send(process, "notifications/initialized", ident=None)
            yield process
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                raise
            assert process.returncode == 0, process.stderr.read()


def start(process, command, **kwargs):
    send(process, "tools/call", {"name": "run", "arguments": {"command": command, **kwargs}})


def result(process):
    reply = receive(process)["result"]
    item, = reply["content"]
    assert item["type"] == "text"
    record = json.loads(item["text"])
    assert reply["isError"] == (record["exit_code"] != 0)
    return record


def test_marker_private_fifos_and_token_are_required(tmp_path, seat):
    for args, env in [(ARGV[:-1], seat), (ARGV, dict(seat, QR_TOKEN="")),
                      (ARGV, dict(seat, QR_BROKER_URL="http://invalid")),
                      (ARGV, dict(seat, QR_BROKER_URL=f"fifo://{tmp_path}/absent"))]:
        completed = subprocess.run(args, cwd=tmp_path, env=env, input=b"", capture_output=True, timeout=5)
        assert completed.returncode != 0 and not completed.stdout and b"test-token" not in completed.stderr


def test_only_one_tool_and_no_unvalidated_commands(tmp_path, seat):
    with server(tmp_path, seat) as process:
        send(process, "ping")
        assert receive(process)["result"] == {}
        send(process, "tools/list")
        tool, = receive(process)["result"]["tools"]
        assert tool["name"] == "run"
        timeout = tool["inputSchema"]["properties"]["timeout_seconds"]
        assert timeout["default"] == 900 and timeout["maximum"] == 3600
        send(process, "resources/list")
        assert receive(process)["error"]["code"] == -32601
        send(process, "tools/call", {"name": "other", "arguments": {"command": "touch bad"}})
        assert receive(process)["error"]["code"] == -32602
        for invalid in (0, -1, 3601, True, 1.5, "1", None):
            start(process, "touch bad", timeout_seconds=invalid)
            assert receive(process)["error"]["code"] == -32602
        start(process, "touch bad", cwd="/")
        assert receive(process)["error"]["code"] == -32602
        send(process, "tools/call", {"name": "run", "arguments": {"command": "touch bad"}}, ident=None)
        send(process, "ping")
        assert receive(process)["result"] == {}
        assert not (tmp_path / "bad").exists()


def test_foreground_wait_never_yields_and_uses_private_broker(tmp_path, seat):
    with server(tmp_path, seat) as process:
        start(process, "printf 'begin\\n'; sleep 1.3; qr-budget")
        assert not select.select([process.stdout], [], [], 1.05)[0]
        record = result(process)
        first, response = record["output"].split("\n", 1)
        assert first == "begin" and json.loads(response) == {"action": "budget"}
        assert record["exit_code"] == 0 and not record["timed_out"] and not record["truncated"]


def test_clean_environment_private_stdin_and_nonzero_exit(tmp_path, seat):
    with server(tmp_path, seat) as process:
        start(process, 'read -r x && exit 27; cd .tmp; echo "$HOME $TMPDIR $OMP_NUM_THREADS"; '
                       'echo "$BASH_ENV$PYTHONPATH$OPENAI_API_KEY"; echo failure >&2; exit 3')
        record = result(process)
        assert record["output"] == f"{tmp_path.resolve()} {tmp_path.resolve()}/.tmp 2\n\nfailure\n"
        assert record["exit_code"] == 3 and not record["timed_out"]
        start(process, "pwd")
        assert result(process)["output"].strip() == str(tmp_path.resolve())
        start(process, "printf '%200000s' x")
        record = result(process)
        assert len(record["output"]) == foreground.MAX_OUTPUT and record["truncated"]


def wait_for_exit(pid):
    limit = time.monotonic() + 3
    while time.monotonic() < limit:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    pytest.fail(f"process {pid} left running")


def test_timeout_and_normal_completion_clean_up_the_process_group(tmp_path, seat):
    with server(tmp_path, seat) as process:
        for wait in (True, False):
            start(process, "sleep 30 & echo $!; " + ("wait" if wait else "exit 0"), timeout_seconds=1)
            record = result(process)
            assert record["timed_out"] == wait and record["exit_code"] == (124 if wait else 0)
            wait_for_exit(int(record["output"]))


def test_parent_exit_stops_active_command_even_with_open_stdin(tmp_path, seat):
    # Simulate the MCP launcher's disappearance. The test process still holds both pipes.
    parent = """
import os, subprocess, sys, time
child = subprocess.Popen(sys.argv[1:])
open("server.pid", "w").write(str(child.pid))
while not os.path.exists("child.pid"):
    time.sleep(0.01)
"""
    with server(tmp_path, seat, [sys.executable, "-I", "-S", "-B", "-c", parent, *ARGV]) as process:
        start(process, "sleep 30 & echo $! > child.pid; wait")
        process.wait(timeout=4)
        wait_for_exit(int((tmp_path / "server.pid").read_text()))
        wait_for_exit(int((tmp_path / "child.pid").read_text()))


@pytest.mark.parametrize("disconnect", ["signal", "pipe"])
def test_interrupt_cleanly_stops_command_even_if_it_closed_output(tmp_path, seat, disconnect):
    with server(tmp_path, seat) as process:
        start(process, "exec >/dev/null 2>&1; sleep 30 & echo $! > child.pid; wait")
        deadline = time.monotonic() + 3
        while not (tmp_path / "child.pid").exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        if disconnect == "signal":
            process.terminate()
        else:
            process.stdout.close()
        process.wait(timeout=3)
        wait_for_exit(int((tmp_path / "child.pid").read_text()))
