"""Claude seats in the Swarm: same commands as the Swarm's own clients, over loopback HTTP."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import threading
from types import SimpleNamespace

import pytest

from orchestrator import claude_exec, tools, trajectory
from orchestrator.org import adaptive, prompts, sweep
from orchestrator.org.rules import Rules
from qrbase.sandbox import session_prefix
import research_runtime.client as research_client
import swarm.client as swarm_client
from swarm import host as swarm
from swarm_claude import client, host

SWARM_CALLS = (["spawn", "Join and test value."], ["spawn", "Same text", "--key", "second"], ["peers"],
               ["send", "r02", "A question"], ["send", "all", "A finding"], ["inbox"], ["inbox", "--after", "0"],
               ["rest"])
RESEARCH_CALLS = (["checkpoint", "negative", "pivot"], ["skip", "fits", "poor_fit"])


def bound():
    return (sweep.run, sweep.OrgScheduler, sweep.ScriptedOrg, sweep.PipedScriptedOrg, sweep.behavior_result,
            sweep.HIDDEN_IN_CHECKOUT, prompts.prompt, trajectory.CODE_DIRS, adaptive.RUNTIME, adaptive.VERSION,
            claude_exec.environment, claude_exec.SESSION_ENV)


@pytest.mark.parametrize("name,original,patch,calls", [
    ("swarm", swarm_client.main, (swarm_client.local_broker, "post"), SWARM_CALLS),
    ("research", research_client.main, (research_client, "post"), RESEARCH_CALLS),
])
def test_same_requests_and_output_as_the_pipe_clients(name, original, patch, calls, monkeypatch, capsys):
    seen = []

    def post(endpoint, token, action, data):
        seen.append((token, action, data))
        return {"action": action, "nested": {"n": 1}}

    monkeypatch.setattr(*patch, post)
    monkeypatch.setattr(tools, "post", post)
    monkeypatch.setenv("QR_TOKEN", "fixture")
    for argv in calls:
        monkeypatch.setenv("QR_BROKER_URL", "fifo:///fixture")
        assert original(list(argv)) == 0
        theirs = capsys.readouterr().out
        monkeypatch.setenv("QR_BROKER_URL", "http://127.0.0.1:1")
        assert client.main([name, *argv]) == 0
        assert capsys.readouterr().out == theirs
        assert seen[-1] == seen[-2] and seen[-1][1].startswith(name + "_")
    assert len(seen) == 2 * len(calls)


def test_refusal_and_lost_broker_are_reported_not_raised(monkeypatch, capsys):
    monkeypatch.setenv("QR_TOKEN", "fixture")
    monkeypatch.setenv("QR_BROKER_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(tools, "post", lambda *_: (_ for _ in ()).throw(ValueError("Recruitment closed")))
    assert client.main(["swarm", "spawn", "text"]) == 2
    assert "qr-swarm: Recruitment closed" in capsys.readouterr().err
    monkeypatch.delenv("QR_TOKEN")
    assert client.main(["swarm", "peers"]) == 2


def test_profile_binds_claude_parts_and_restores_all():
    before = bound()
    plain = trajectory.code_identity()["source_sha256"]
    with swarm.installed():
        theirs = adaptive.RUNTIME
        rules = Rules(sweep.templates.load("swarm"))
        original = prompts.prompt(rules, "r03", "adaptive", True)
    with host.installed():
        assert adaptive.RUNTIME == "swarm-claude-" + trajectory.code_identity()["source_sha256"][:16] != theirs
        assert adaptive.VERSION == "swarm-shared-v1" and trajectory.CODE_DIRS[-2:] == ("swarm", "swarm_claude")
        assert {"swarm/host", "research_runtime/host", "swarm_claude/host"} <= set(sweep.HIDDEN_IN_CHECKOUT)
        text = prompts.prompt(rules, "r03", "adaptive", True)
        assert text == original.replace(host.CODEX_LINE, host.CLAUDE_LINE) != original
        assert claude_exec.SESSION_ENV["BASH_DEFAULT_TIMEOUT_MS"] == "900000" == claude_exec.SESSION_ENV["BASH_MAX_TIMEOUT_MS"]
        assert claude_exec.SESSION_ENV["DISABLE_AUTOUPDATER"] == "1"
        assert issubclass(sweep.OrgScheduler, swarm.SwarmScheduler) and sweep.ScriptedOrg is host.ScriptedClaudeSwarm
        for provider, policy in (("codex", "adaptive"), ("claude", "fixed"), ("claude", "rolling")):
            with pytest.raises(ValueError, match="requires --provider claude"):
                sweep.run(SimpleNamespace(provider=provider, budget_policy=policy))
    assert bound() == before and plain == trajectory.code_identity()["source_sha256"]
    with swarm.installed():
        assert adaptive.RUNTIME == theirs       # the Swarm's own identity does not see this package


def test_cli_temp_root_follows_the_seat(monkeypatch):
    monkeypatch.setattr(host, "BASE_ENVIRONMENT", lambda session: {"TMPDIR": "/seat/work/.tmp", "QR_TOKEN": "t"})
    assert host.environment(None) == {"TMPDIR": "/seat/work/.tmp", "QR_TOKEN": "t",
                                      "CLAUDE_CODE_TMPDIR": "/seat/work/.tmp"}


def test_prompt_change_is_refused_when_the_swarm_wording_moves(monkeypatch):
    monkeypatch.setattr(host, "swarm_prompt", lambda *_: "Coordinate through other tools.")
    with pytest.raises(ValueError, match="Swarm prompt changed"):
        host.prompt(None, "r01")


class Broker(BaseHTTPRequestHandler):
    calls = []

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.calls.append((self.path, self.headers["Authorization"], data))
        body = json.dumps({"child": "r02", "replayed": False}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


@pytest.mark.skipif(session_prefix(()) is None, reason="needs sandbox-exec")
def test_recruit_from_a_closed_session_with_hosts_hidden(tmp_path):
    work, kit = tmp_path / "work", tmp_path / "tools"
    work.mkdir()
    kit.mkdir()
    client.install(kit)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Broker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        with host.installed():
            prefix = session_prefix(sweep.hidden_paths(tmp_path / "runs"), writable=work, read_only=(sweep.PROJECT,),
                                    loopback_ports=(port,))
        env = dict(os.environ, QR_TOKEN="fixture", QR_BROKER_URL=f"http://127.0.0.1:{port}")
        result = subprocess.run([*prefix, str(kit / "qr-swarm"), "spawn", "Invitation"],
                                cwd=work, env=env, text=True, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert Broker.calls == [("/swarm_spawn", "Bearer fixture", {"text": "Invitation"})]
        assert json.loads(result.stdout)["child"] == "r02"
        for hidden in ("swarm_claude/host/__init__.py", "swarm/host/team.py"):
            denied = subprocess.run([*prefix, "/bin/cat", str(sweep.PROJECT / hidden)],
                                    cwd=work, env=env, capture_output=True, timeout=10)
            assert denied.returncode != 0 and not denied.stdout
        closed = subprocess.run([*prefix, str(kit / "qr-swarm"), "peers"], cwd=work, text=True, capture_output=True,
                                env=dict(env, QR_BROKER_URL=f"http://127.0.0.1:{port + 1}"), timeout=30)
        assert closed.returncode == 2 and closed.stderr.startswith("qr-swarm: ")
    finally:
        server.shutdown()
        server.server_close()
