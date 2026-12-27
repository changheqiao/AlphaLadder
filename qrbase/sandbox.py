"""OS-level isolation for factor code, without extra user accounts.

The static scan in runner.py is a first filter, not a guard: Python offers too many ways to
reach a file (attribute strings, numpy and pyarrow readers). On macOS every factor worker runs
under sandbox-exec with a profile that denies the network and any access to the protected
directories (the market stores and the run outputs). The worker never needs them: market data
reaches it only through its pipe.
"""
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile


def profile(protected):
    rules = ["(version 1)", "(allow default)", "(deny network*)"]
    for path in sorted({str(Path(p).resolve()) for p in protected}):
        if '"' in path or "\\" in path:
            raise ValueError(f"Unsupported character in protected path: {path}")
        rules.append(f'(deny file-read* file-write* (subpath "{path}"))')
    return "".join(rules)


def _quoted(path):
    path = str(Path(path).resolve())
    if '"' in path or "\\" in path:
        raise ValueError(f"Unsupported character in protected path: {path}")
    return f'"{path}"'


def shared_write_roots(extra=()):
    """Places one agent could write and another read: the per-user temp root (where every agent's
    workdir lives), /tmp and the launching user's home (the harness code, possibly the data)."""
    return sorted({str(Path(tempfile.gettempdir()).resolve()), "/private/tmp", str(Path.home().resolve()),
                   *(str(Path(p).resolve()) for p in extra)})


def session_profile(protected, writable=None, read_only=(), loopback_ports=None):
    """Seatbelt profile for an agent CLI session. Signals stay inside the session and the protected
    paths are unreachable. With `writable` (the agent's workdir), the session may write only there:
    the shared temp root, /tmp, the home directory and `read_only` (data, harness code) stay
    readable but not writable, so agents cannot pass files to each other or change the harness.
    With `loopback_ports` (the broker's and the egress proxy's, `qrbase.egress`), every outbound
    connection is denied except to those ports on loopback, so the CLI reaches its API only through
    the proxy's allowlist. Without it the network stays open, as before 2026-12-19. A later allow
    rule overrides an earlier deny (tested), which is what lets the workdir and the ports through."""
    rules = ["(version 1)", "(allow default)", "(deny signal)", "(allow signal (target same-sandbox))"]
    for path in sorted({str(Path(p).resolve()) for p in protected}):
        rules.append(f"(deny file-read* file-write* (subpath {_quoted(path)}))")
    if writable is not None:
        roots = " ".join(f"(subpath {_quoted(path)})" for path in shared_write_roots(read_only))
        rules.append(f"(deny file-write* {roots})")
        rules.append(f"(allow file-write* (subpath {_quoted(writable)}))")
    if loopback_ports is not None:
        rules.append("(deny network-outbound)")
        for port in sorted({int(port) for port in loopback_ports}):
            if not 0 < port < 65536:
                raise ValueError(f"Not a port: {port}")
            rules.append(f'(allow network-outbound (remote ip "localhost:{port}"))')
    return "".join(rules)


def session_prefix(protected, writable=None, read_only=(), loopback_ports=None):
    """argv prefix for an agent CLI on this host, or None when no sandbox tool is available."""
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return ["sandbox-exec", "-p", session_profile(protected, writable, read_only, loopback_ports)]
    return None


def session_profile_sha256(network_closed=False):
    """Hash of the session profile's fixed part (no protected paths, no ports), for run provenance."""
    return hashlib.sha256(session_profile((), loopback_ports=() if network_closed else None).encode()).hexdigest()


def worker_command(protected):
    """The factor-worker argv for this host, or None when no sandbox tool is available."""
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return ["sandbox-exec", "-p", profile(protected), sys.executable, "-m", "qrbase.factor_worker"]
    return None
