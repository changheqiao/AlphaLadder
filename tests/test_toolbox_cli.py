"""Tool source stays inert. The client, never the broker, opens the seat's files."""
import hashlib
import json
import os
import subprocess

import pytest

from orchestrator import local_broker, tools


@pytest.mark.parametrize("op,args,expected", [
    ("list", [], {}),
    ("request", ["batch", "Split items"], {"name": "batch", "text": "Split items"}),
    ("claim", ["batch"], {"name": "batch"}),
    ("decline", ["batch", "Already supported"], {"name": "batch", "text": "Already supported"}),
    ("feedback", ["batch", "used"], {"name": "batch", "text": "used"}),
    ("feedback", ["batch", "failed"], {"name": "batch", "text": "failed"}),
])
def test_dispatch(op, args, expected):
    message = tools.run_tool(["toolbox", op, *args], lambda action, data: (action, data))
    assert message == ("toolbox", {"op": op, **expected})


def test_publish_preserves_exact_utf8_bytes_and_enforces_limit(tmp_path):
    path = tmp_path / "batch.py"
    args = ["toolbox", "publish", "batch", str(path), "Split items"]
    raw = "# 工具\r\n".encode()
    raw += b" " * (tools.TOOL_SOURCE_BYTES - len(raw))
    path.write_bytes(raw)
    assert tools.run_tool(args, lambda action, data: (action, data)) == (
        "toolbox", {"op": "publish", "name": "batch", "source": raw.decode(), "text": "Split items"})
    for invalid in (raw + b"x", b"\xff"):
        path.write_bytes(invalid)
        with pytest.raises(ValueError):
            tools.run_tool(args, lambda *_: pytest.fail("broker should receive no invalid source"))


@pytest.mark.parametrize("response", [
    {"source": "wrong", "sha256": hashlib.sha256(b"other").hexdigest()},
    {"source": "missing digest"},
    {"sha256": hashlib.sha256(b"").hexdigest()},
    {"source": "a" * 16385, "sha256": hashlib.sha256(b"a" * 16385).hexdigest()},
])
def test_bad_reply_never_printed_or_saved(tmp_path, response):
    out = tmp_path / "batch.py"
    for opt in ([], ["--out", str(out)]):
        with pytest.raises(ValueError):
            tools.run_tool(["toolbox", "get", "batch", *opt], lambda *_: response)
        assert not out.exists()


def test_installed_tool_checks_digest_and_saves_only_to_a_new_path(tmp_path):
    tools.install_tools(tmp_path)
    source = "# 工具\r\nraise AssertionError('never execute a fetched helper')\r\n"
    digest = hashlib.sha256(source.encode()).hexdigest()

    def serve(action, data):
        assert action == "toolbox" and data == {"op": "get", "name": "batch"}
        return {"source": source, "sha256": digest}

    with local_broker.channel(tmp_path, serve, "test-token") as endpoint:
        def run(*args):
            env = {**os.environ, "QR_BROKER_URL": endpoint, "QR_TOKEN": "test-token"}
            return subprocess.run([tmp_path / "qr-toolbox", "get", "batch", *args], cwd=tmp_path,
                                  env=env, text=True, capture_output=True, timeout=10)

        path = tmp_path / "batch.py"
        inspected = run()
        assert inspected.returncode == 0 and json.loads(inspected.stdout)["source"] == source
        assert not path.exists()
        saved = run("--out", path.name)
        assert saved.returncode == 0 and json.loads(saved.stdout) == {"sha256": digest, "saved": path.name}
        assert path.read_bytes() == source.encode() and not os.access(path, os.X_OK)
        path.write_text("preserve")
        assert run("--out", path.name).returncode == 2
        link = tmp_path / "link"
        link.symlink_to(path)
        assert run("--out", link.name).returncode == 2
        assert path.read_text() == "preserve"


@pytest.mark.parametrize("action", ["vote", "handover"])
def test_limits_visible_in_help(action, capsys):
    with pytest.raises(SystemExit) as e:
        tools.run_tool([action, "--help"], None)
    assert e.value.code == 0 and str(tools.NOTE_CHARS) in capsys.readouterr().out
