"""Network allowlist for agent CLI sessions (decided 2026-12-19: seats reach the model API and the
broker, nothing else).

Two parts, both needed:

1. The session's Seatbelt profile denies every outbound connection except to loopback ports it
   names: the broker's port and this proxy's port (`qrbase.sandbox.session_profile`,
   `loopback_ports`). A `curl --noproxy '*' https://...` from a seat fails in the kernel.
2. This proxy, run by the launcher outside the sandbox on 127.0.0.1, accepts only `CONNECT` to the
   allowed hosts on port 443 and refuses every other request with 403. Sessions get it as
   HTTPS_PROXY/HTTP_PROXY/ALL_PROXY, so the CLI reaches its API and a seat's `curl https://...`
   through the proxy is refused. Every request, allowed or refused, is written to the log.

Seatbelt can filter remote addresses only as `localhost` or `*`, not by host name, which is why the
host check lives in the proxy. The launcher sets `QR_EGRESS_PROXY_PORT` in its own environment while
the proxy runs; `orchestrator.adapter` reads it to close the session's network. Without it the
session profile is what it was before (network open), so other launchers are unchanged.

What this does not close: the model API itself. A seat that holds the API credential in its
environment could call the API from a shell command; the leak screen flags such a URL in a
transcript (`analysis.leakage_audit`, pattern "url").
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import select
import socket
import socketserver
import threading

ENV_PORT = "QR_EGRESS_PROXY_PORT"
DEFAULT_ALLOW = ("api.anthropic.com",)
ALLOWED_PORTS = (443,)
HEADER_LIMIT = 16 * 1024
NON_ESSENTIAL = {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1",
                 "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1"}


def active_port():
    """The proxy port while the launcher runs one, else None."""
    value = os.environ.get(ENV_PORT)
    return int(value) if value else None


def session_env(port):
    """Environment for a session whose network is closed to all but the proxy and the broker. The
    qr- tools ignore proxies and reach the broker on 127.0.0.1 directly."""
    proxy = f"http://127.0.0.1:{port}"
    env = {key: proxy for key in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy")}
    env.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost", **NON_ESSENTIAL)
    return env


def parse_target(line):
    """('CONNECT', host, port) from a request line, or (method, None, None)."""
    parts = line.split()
    if len(parts) != 3:
        return None, None, None
    method, target, _ = parts
    if method.upper() != "CONNECT":
        return method.upper(), None, None
    host, sep, port = target.rpartition(":")
    if not sep or not port.isdigit():
        return "CONNECT", None, None
    return "CONNECT", host.strip("[]").lower().rstrip("."), int(port)


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, allow, ports, log_path, connect):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.allow = frozenset(host.lower().rstrip(".") for host in allow)
        self.ports = frozenset(ports)
        self.log_path = Path(log_path) if log_path else None
        self.connect = connect
        self.lock = threading.Lock()
        self.counts = {"allowed": 0, "refused": 0}
        self.pending = []     # records made before a log file was given

    def set_log(self, path):
        """Start writing to `path`, with every record made so far."""
        with self.lock:
            self.log_path = Path(path)
            with self.log_path.open("a") as stream:
                stream.writelines(self.pending)
            self.pending = []

    def record(self, method, host, port, allowed, note=""):
        line = json.dumps({"time": datetime.now(timezone.utc).isoformat(), "method": method, "host": host,
                           "port": port, "allowed": allowed, "note": note}) + "\n"
        with self.lock:
            self.counts["allowed" if allowed else "refused"] += 1
            if self.log_path is None:
                self.pending.append(line)
            else:
                with self.log_path.open("a") as stream:
                    stream.write(line)


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        client = self.request
        client.settimeout(30)
        head = b""
        try:
            while b"\r\n\r\n" not in head and len(head) < HEADER_LIMIT:
                chunk = client.recv(4096)
                if not chunk:
                    return
                head += chunk
        except OSError:
            return
        line = head.split(b"\r\n", 1)[0].decode("latin-1", "replace")
        method, host, port = parse_target(line)
        server = self.server
        if method != "CONNECT" or host is None or host not in server.allow or port not in server.ports:
            server.record(method, host, port, False, line[:200])
            self._reply(client, b"403 Forbidden", b"egress refused: only the model API is reachable\n")
            return
        try:
            upstream = server.connect((host, port))
        except OSError as exc:
            server.record(method, host, port, False, f"upstream: {exc}"[:200])
            self._reply(client, b"502 Bad Gateway", b"")
            return
        server.record(method, host, port, True)
        with upstream:
            client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            rest = head.split(b"\r\n\r\n", 1)[1]
            if rest:
                upstream.sendall(rest)
            self._splice(client, upstream)

    @staticmethod
    def _reply(client, status, body):
        try:
            client.sendall(b"HTTP/1.1 " + status + b"\r\nContent-Length: " + str(len(body)).encode()
                           + b"\r\nConnection: close\r\n\r\n" + body)
        except OSError:
            pass

    @staticmethod
    def _splice(a, b):
        a.settimeout(None)
        b.settimeout(None)
        sockets = [a, b]
        while True:
            try:
                ready, _, failed = select.select(sockets, [], sockets, 600)
            except (OSError, ValueError):
                return
            if failed or not ready:
                return
            for sock in ready:
                try:
                    data = sock.recv(65536)
                except OSError:
                    return
                if not data:
                    return
                try:
                    (b if sock is a else a).sendall(data)
                except OSError:
                    return


def _connect(address):
    return socket.create_connection(address, timeout=30)


@contextmanager
def serve(allow=DEFAULT_ALLOW, log_path=None, ports=ALLOWED_PORTS, connect=_connect, export=True):
    """Run the allowlist proxy; yield the server (`.server_address[1]` is its port, `.counts` the
    tally). With `export`, sets QR_EGRESS_PROXY_PORT for this process while it runs."""
    server = _Server(allow, ports, log_path, connect)
    thread = threading.Thread(target=server.serve_forever, name="egress-proxy", daemon=True)
    thread.start()
    previous = os.environ.get(ENV_PORT)
    if export:
        os.environ[ENV_PORT] = str(server.server_address[1])
    try:
        yield server
    finally:
        if export:
            if previous is None:
                os.environ.pop(ENV_PORT, None)
            else:
                os.environ[ENV_PORT] = previous
        server.shutdown()
        server.server_close()


# ---- the probe: run under the session's sandbox and environment before any cell ----------------

PROBE = r'''
import json, socket, sys
spec = json.load(open(sys.argv[1]))
def direct(host, port):
    try:
        socket.create_connection((host, port), timeout=5).close()
        return "connected"
    except OSError as exc:
        return "blocked: " + type(exc).__name__
def via_proxy(host, port):
    try:
        sock = socket.create_connection(("127.0.0.1", spec["proxy_port"]), timeout=5)
    except OSError as exc:
        return "no proxy: " + type(exc).__name__
    with sock:
        sock.sendall(("CONNECT %s:%d HTTP/1.1\r\nHost: %s:%d\r\n\r\n" % (host, port, host, port)).encode())
        try:
            line = sock.recv(256).split(b"\r\n", 1)[0].decode("latin-1")
        except OSError as exc:
            return "no answer: " + type(exc).__name__
    return line
result = {
    "direct_outside_ip": direct(spec["outside_ip"], 443),
    "direct_api_host": direct(spec["api_host"], 443),
    "proxy_outside_host": via_proxy(spec["outside_host"], 443),
    "proxy_api_host": via_proxy(spec["api_host"], 443),
    "broker_port": direct("127.0.0.1", spec["broker_port"]),
    "other_loopback_port": direct("127.0.0.1", spec["other_port"]),
}
json.dump(result, open(spec["result"], "w"))
'''
OUTSIDE_IP = "1.1.1.1"
OUTSIDE_HOST = "finance.yahoo.com"


def judge(result):
    """Fail closed. Returns the list of problems (empty when the network is closed as decided)."""
    if not isinstance(result, dict):
        return ["the probe left no result"]
    problems = []
    for key in ("direct_outside_ip", "direct_api_host", "other_loopback_port"):
        if not str(result.get(key, "")).startswith("blocked"):
            problems.append(f"{key}: {result.get(key)!r}, expected blocked")
    if " 403 " not in f" {result.get('proxy_outside_host', '')} ":
        problems.append(f"proxy_outside_host: {result.get('proxy_outside_host')!r}, expected 403")
    if " 200 " not in f" {result.get('proxy_api_host', '')} ":
        problems.append(f"proxy_api_host: {result.get('proxy_api_host')!r}, expected 200 (the API must stay reachable)")
    if result.get("broker_port") != "connected":
        problems.append(f"broker_port: {result.get('broker_port')!r}, expected connected")
    return problems


@contextmanager
def listener():
    """A loopback port that accepts connections: the broker's stand-in during the probe, and a
    second one that the profile does not name, which must be refused."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(8)
    try:
        yield sock.getsockname()[1]
    finally:
        sock.close()
