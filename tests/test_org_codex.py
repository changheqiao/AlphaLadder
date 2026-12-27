"""No model requests here. The integrated local check uses the installed Codex sandbox only."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import tomllib

import pytest

from orchestrator import read_guard
from orchestrator.adapter import DispatchError
from orchestrator.org.codex import OfflineCodex, judge_network
from orchestrator.token_sweep import DEFAULT_RATES


def test_offline_command_is_mandatory_and_profile_deduplicates_real_paths(tmp_path):
    hidden = tmp_path / "old"
    hidden.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(hidden)
    work = tmp_path / "work"
    work.mkdir()
    session = read_guard.probe_session(work, tmp_path / "data", (hidden, alias))
    adapter = OfflineCodex(rates=DEFAULT_RATES, executable=sys.executable, rollout_root=hidden)
    with pytest.raises(DispatchError, match="private broker"):
        adapter._exec_command(session)
    session = replace(session, tools_dir=tmp_path / "tools", endpoint="fifo://" + str(work / "fifo"))
    _, argv, env = adapter._exec_command(session)
    options = [argv[i+1] for i, value in enumerate(argv) if value == "-c"]
    assert "permissions.qr-trial.network.enabled=false" in options
    assert "permissions.qr-trial.network.enabled=true" not in options
    assert 'web_search="disabled"' in options and 'approval_policy="never"' in options
    assert "--ignore-user-config" in argv and "mcp_servers={}" in options
    assert "apps" in argv and "plugins" in argv and "computer_use" in argv
    assert env["QR_BROKER_URL"] == session.endpoint
    fs = tomllib.loads(next(value for value in options if ".filesystem=" in value))
    fs = fs["permissions"]["qr-trial"]["filesystem"]
    assert fs[str(hidden.resolve())] == "deny"
    assert fs[str(work.resolve())] == "write"
    assert fs[str(session.tools_dir.resolve())] == "read"


def test_probe_requires_os_denials_and_authenticated_reply(tmp_path):
    path = tmp_path / "result"
    blocked = dict.fromkeys(("outside_ip", "loopback", "loopback_ipv6", "unix_socket", "other_seat"), "EPERM")
    good = dict(blocked, broker="one-use")
    path.write_text(json.dumps(good))
    assert judge_network(path, "one-use")["broker"] == "authenticated"
    for key in good:
        for bad in (None, "connected", "ETIMEDOUT", "ECONNREFUSED"):
            path.write_text(json.dumps({**good, key: bad}))
            with pytest.raises(DispatchError):
                judge_network(path, "one-use")
    path.unlink()
    with pytest.raises(DispatchError):
        judge_network(path, "one-use")


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("codex"), reason="needs macOS Codex CLI")
def test_local_codex_profile_checks_real_tools_without_a_model(tmp_path):
    from orchestrator import tools
    adapter = OfflineCodex(rates=DEFAULT_RATES, rehearsal=True)
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "hidden.txt").write_text("unavailable")
    # Use a harness file for the control, just as the fixture rehearsal does.
    result = read_guard.check(adapter, (hidden,), tmp_path / "dev", Path(tools.__file__),
                              allow_readable_account=True)
    launch = result["sandbox_layer"]["launch"]
    assert launch["transport"] == "codex sandbox"
    assert launch["network"]["broker"] == "authenticated"
    assert launch["network"]["loopback"] in ("EPERM", "EACCES")
    assert not result["sandbox_layer"]["readable"]


def test_command_denials_and_non_shell_tools_are_counted_once(tmp_path):
    from orchestrator.org.codex import audit_commands
    cmd = {"type": "command_execution", "aggregated_output": "Operation not permitted"}
    path = tmp_path / "transcript.jsonl"
    items = [cmd, {"type": "web_search"}, {"type": "mcp_tool_call"}, {"type": "agent_message"}]
    path.write_text("".join(json.dumps({"type": stage, "item": item}) + "\n"
                            for item in items for stage in ("item.started", "item.completed")))
    assert audit_commands(path) == {"sandbox_refusals": 1, "external_tools": 2}


@pytest.mark.parametrize("unexpected", [False, True])
def test_real_adapter_audits_its_own_transcript(tmp_path, monkeypatch, unexpected):
    from orchestrator.adapter import SessionResult
    from orchestrator.codex_exec import MeteredCodexExecAdapter

    def execute(self, session, request):
        assert session.endpoint.startswith("fifo://")
        item = {"type": "web_search"} if unexpected else {
            "type": "command_execution", "aggregated_output": "Permission denied"}
        session.transcript.write_text(json.dumps({"type": "item.completed", "item": item}))
        return SessionResult(session.transcript)

    monkeypatch.setattr(MeteredCodexExecAdapter, "run", execute)
    adapter = OfflineCodex(rates=DEFAULT_RATES)
    session = replace(read_guard.probe_session(tmp_path, tmp_path / "dev", ()),
                      transcript=tmp_path / "transcript.jsonl")
    if unexpected:
        with pytest.raises(DispatchError, match="Unexpected external tool"):
            adapter.run(session, None)
    else:
        assert adapter.run(session, None).guard == {"sandbox_refusals": 1, "external_tools": 0}
