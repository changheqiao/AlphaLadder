"""The network a Claude seat meets (decided 2026-12-19): the session sandbox closes every outbound
connection except the broker's port and the egress proxy's, and the proxy passes only CONNECT to
the model API on port 443."""
import json
import os
from pathlib import Path
import socket
import threading

import pytest

from orchestrator import adapter, read_guard
from orchestrator.org import sweep
from qrbase import egress, sandbox


def test_the_profile_closes_the_network_only_when_given_ports():
    before = sandbox.session_profile((Path("/tmp/x"),), writable=Path("/tmp/w"))
    assert "network" not in before                     # other launchers: unchanged
    closed = sandbox.session_profile((Path("/tmp/x"),), writable=Path("/tmp/w"), loopback_ports=(5001, 6002))
    assert closed.startswith(before)
    tail = closed[len(before):]
    assert tail == ('(deny network-outbound)(allow network-outbound (remote ip "localhost:5001"))'
                    '(allow network-outbound (remote ip "localhost:6002"))')
    assert sandbox.session_profile_sha256(True) != sandbox.session_profile_sha256()
    with pytest.raises(ValueError):
        sandbox.session_profile((), loopback_ports=(0,))


def test_a_session_gets_the_proxy_and_its_two_ports_only_while_the_proxy_runs(tmp_path, monkeypatch):
    session = read_guard.probe_session(tmp_path, tmp_path, ())
    monkeypatch.delenv(egress.ENV_PORT, raising=False)
    assert adapter.loopback_ports(session) is None and "HTTPS_PROXY" not in adapter.environment(session)
    monkeypatch.setenv(egress.ENV_PORT, "4321")
    assert adapter.loopback_ports(session) == (4321, 9)        # the probe session's broker is :9
    env = adapter.environment(session)
    assert env["HTTPS_PROXY"] == env["https_proxy"] == "http://127.0.0.1:4321"
    assert "127.0.0.1" in env["NO_PROXY"] and env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    from dataclasses import replace
    with pytest.raises(adapter.DispatchError):
        adapter.loopback_ports(replace(session, endpoint="http://10.0.0.2:80/"))


@pytest.fixture
def upstream():
    """A local server standing in for the model API: it echoes what it receives."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(4)

    def serve():
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            with conn:
                data = conn.recv(1024)
                conn.sendall(b"echo:" + data)
    threading.Thread(target=serve, daemon=True).start()
    yield server.getsockname()[1]
    server.close()


def ask(port, request):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(request)
        return sock.recv(4096)


def test_the_proxy_passes_connect_to_the_api_and_refuses_everything_else(upstream, tmp_path, monkeypatch):
    monkeypatch.delenv(egress.ENV_PORT, raising=False)
    seen = []

    def connect(address):
        seen.append(address)
        return socket.create_connection(("127.0.0.1", upstream), timeout=5)

    with egress.serve(("api.anthropic.com",), connect=connect) as proxy:
        port = proxy.server_address[1]
        assert os.environ[egress.ENV_PORT] == str(port)
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(b"CONNECT api.anthropic.com:443 HTTP/1.1\r\nHost: api.anthropic.com:443\r\n\r\n")
            assert sock.recv(1024).startswith(b"HTTP/1.1 200")
            sock.sendall(b"hello")
            assert sock.recv(1024) == b"echo:hello"
        for request in (b"CONNECT finance.yahoo.com:443 HTTP/1.1\r\n\r\n",
                        b"CONNECT api.anthropic.com:80 HTTP/1.1\r\n\r\n",
                        b"CONNECT api.anthropic.com.evil.com:443 HTTP/1.1\r\n\r\n",
                        b"GET http://api.anthropic.com/ HTTP/1.1\r\nHost: api.anthropic.com\r\n\r\n",
                        b"nonsense\r\n\r\n"):
            assert ask(port, request).startswith(b"HTTP/1.1 403")
        assert seen == [("api.anthropic.com", 443)]
        proxy.set_log(tmp_path / "egress.jsonl")
        ask(port, b"CONNECT example.com:443 HTTP/1.1\r\n\r\n")
        assert proxy.counts == {"allowed": 1, "refused": 6}
    assert egress.ENV_PORT not in os.environ
    lines = [json.loads(line) for line in (tmp_path / "egress.jsonl").read_text().splitlines()]
    assert len(lines) == 7 and [line["allowed"] for line in lines].count(True) == 1
    assert lines[-1]["host"] == "example.com"


GOOD = {"direct_outside_ip": "blocked: PermissionError", "direct_api_host": "blocked: gaierror",
        "proxy_outside_host": "HTTP/1.1 403 Forbidden", "proxy_api_host": "HTTP/1.1 200 Connection Established",
        "broker_port": "connected", "other_loopback_port": "blocked: PermissionError"}


def test_the_probe_is_judged_closed_only_when_every_check_holds():
    assert egress.judge(GOOD) == []
    assert egress.judge(None) == ["the probe left no result"]
    for key, bad in (("direct_outside_ip", "connected"), ("direct_api_host", "connected"),
                     ("other_loopback_port", "connected"), ("proxy_outside_host", "HTTP/1.1 200 Connection Established"),
                     ("proxy_api_host", "HTTP/1.1 403 Forbidden"), ("broker_port", "blocked: PermissionError")):
        problems = egress.judge({**GOOD, key: bad})
        assert len(problems) == 1 and problems[0].startswith(key)


def test_the_probe_without_a_sandbox_sees_an_open_network_and_is_refused(upstream, tmp_path, monkeypatch):
    """Run the probe script with no sandbox around it: the other loopback port connects, so the
    judge refuses. This is what an unsandboxed or open profile would show."""
    monkeypatch.delenv(egress.ENV_PORT, raising=False)
    with egress.serve(("api.test",), connect=lambda a: socket.create_connection(("127.0.0.1", upstream))) as proxy, \
            egress.listener() as broker, egress.listener() as other:
        script, spec = tmp_path / "probe.py", tmp_path / "spec.json"
        script.write_text(egress.PROBE)
        spec.write_text(json.dumps({"proxy_port": proxy.server_address[1], "broker_port": broker, "other_port": other,
                                    "outside_ip": "127.0.0.1", "outside_host": "finance.yahoo.com",
                                    "api_host": "api.test", "result": str(tmp_path / "result.json")}))
        import subprocess, sys
        subprocess.run([sys.executable, "-I", str(script), str(spec)], check=True, timeout=60)
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["proxy_api_host"].startswith("HTTP/1.1 200") and result["proxy_outside_host"].startswith("HTTP/1.1 403")
    assert result["broker_port"] == "connected" and result["other_loopback_port"] == "connected"
    assert any(problem.startswith("other_loopback_port") for problem in egress.judge(result))


@pytest.mark.skipif(sandbox.session_prefix(()) is None, reason="needs sandbox-exec (macOS)")
def test_under_the_session_sandbox_only_the_broker_and_the_proxy_are_reachable(upstream, tmp_path, monkeypatch):
    """The real check on a Mac, offline: the proxy's upstream is a local stand-in for the API."""
    monkeypatch.delenv(egress.ENV_PORT, raising=False)
    store = tmp_path / "store"
    store.mkdir()
    with egress.serve(("api.test",), connect=lambda a: socket.create_connection(("127.0.0.1", upstream))):
        record = sweep.check_egress(store, (), ("api.test",))
    assert egress.judge(record["probe"]) == []
