"""Communication between a network-disabled seat and its session broker."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import pytest

from orchestrator import local_broker
from orchestrator.tools import install_tools, post


def echo(action, data):
    if action == "denied":
        raise PermissionError("Seat not eligible")
    return {"action": action, "body": data}


def test_qr_tool_calls_private_broker_and_channel_is_cleaned(tmp_path):
    install_tools(tmp_path)
    with local_broker.channel(tmp_path, echo, "test-token") as endpoint:
        path = Path(endpoint.removeprefix("fifo://"))
        assert path.parent == tmp_path and (path / "request").is_fifo() and (path / "response").is_fifo()
        env = {**os.environ, "QR_BROKER_URL": endpoint, "QR_TOKEN": "test-token"}
        done = subprocess.run([tmp_path / "qr-budget"], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=10, check=True)
        assert json.loads(done.stdout) == {"action": "budget", "body": {}}
    assert not path.exists()
    with pytest.raises(FileNotFoundError):
        post(endpoint, "test-token", "budget", {})


def test_parallel_clients_large_frames_and_rejections(tmp_path):
    with local_broker.channel(tmp_path, echo, "token") as endpoint:
        with pytest.raises(ValueError, match="Invalid session token"):
            post(endpoint, "wrong", "budget", {})
        with pytest.raises(ValueError, match="Seat not eligible"):
            post(endpoint, "token", "denied", {})
        with pytest.raises(ValueError, match="Invalid broker request"):
            post(endpoint, "token", "submit", [])
        with pytest.raises(ValueError, match="Invalid request size"):
            post(endpoint, "token", "submit", {"text": "x" * local_broker.MAX_REQUEST})
        items = [{"i": i, "text": "你好" + "x" * 240000} for i in range(8)]
        with ThreadPoolExecutor(4) as pool:
            replies = list(pool.map(lambda data: post(endpoint, "token", "submit", data), items))
        assert [reply["body"] for reply in replies] == items


def test_launcher_uses_only_pinned_fifos_and_checks_frame_size(tmp_path):
    other = tmp_path / "other"
    other.write_text("unchanged")
    with local_broker.channel(tmp_path, echo, "token") as endpoint:
        path = Path(endpoint.removeprefix("fifo://"))
        with (path / "response").open("rb", buffering=0) as reader, (path / "request").open("wb") as writer:
            (path / "response").unlink()
            (path / "response").symlink_to(other)
            with pytest.raises(OSError):
                post(endpoint, "token", "budget", {})
            writer.write(b"x" * (local_broker.MAX_REQUEST + 1) + b"\n")
            writer.flush()
            assert json.loads(reader.readline())["error"] == "Invalid request size"
            writer.write(b'{"token":"token","action":"budget","data":{}}\n')
            writer.flush()
            assert json.loads(reader.readline())["result"]["action"] == "budget"
    assert other.read_text() == "unchanged"


def test_incomplete_frame_does_not_block_shutdown(tmp_path):
    with local_broker.channel(tmp_path, echo, "token") as endpoint:
        path = Path(endpoint.removeprefix("fifo://"))
        with (path / "request").open("wb") as writer:
            writer.write(b"{")
    assert not path.exists()
