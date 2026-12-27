"""Catalog lifecycle and static publication checks. Nothing in an artifact is executed."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import pytest

from orchestrator.org.tool_library import MAX_TICKETS, ToolLibrary
from orchestrator.tools import TOOL_SOURCE_BYTES


SOURCE = """def batches(rows, size=2):
    if size < 1:
        raise ValueError('Invalid batch size')
    return [rows[i:i + size] for i in range(0, len(rows), size)]

def check_lengths(rows, limit=1000):
    bad = []
    for key, row in rows.items():
        note = row.get('note', '').strip()
        if not 0 < len(note) <= limit:
            bad.append(f'{key}: {len(note)}')
    return bad
"""


def ask(lib, agent="r01", name="batch", text="Group requests into pairs"):
    return lib.call(agent, "idea", 1, dict(op="request", name=name, text=text))


def develop(lib, op="claim", agent="r03", number=1, **fields):
    return lib.call(agent, "code", number, dict(op=op, name="batch", **fields))


def publish(lib, source=SOURCE):
    return develop(lib, "publish", text="Use batches(rows) to create pairs", source=source)


def test_lifecycle_immutable_results_and_usage_feedback():
    lib = ToolLibrary()
    request = ask(lib)
    request["requesters"].clear()
    assert ask(lib, "r02")["requesters"] == ["r01", "r02"]
    assert ask(lib, "r02")["requesters"] == ["r01", "r02"]
    assert len(lib.brief("lead1")["pending"]) == 1
    assert develop(lib)["claimed_by"] == "r03"
    with pytest.raises(ValueError, match="Claim"):
        develop(lib, "decline", agent="r04", text="One-off request")
    receipt = publish(lib)
    assert receipt["sha256"] == sha256(SOURCE.encode()).hexdigest()
    assert receipt["version"] == 1
    assert ask(lib)["status"] == "published"
    with pytest.raises(ValueError, match="pending"):
        publish(lib)
    brief = lib.call("lead1", "lead", 2, dict(op="list"))
    assert not brief["pending"] and len(brief["tools"]) == 1
    assert "source" not in brief["tools"][0]
    before_get = dict(op="feedback", name="batch", text="used")
    with pytest.raises(ValueError, match="Fetch"):
        lib.call("r05", "test", 2, before_get)
    for _ in range(2):
        result = lib.call("r05", "test", 2, dict(op="get", name="batch"))
        assert result["source"] == SOURCE and result["sha256"] == receipt["sha256"]
    assert lib.export()["tools"]["batch"]["fetches"] == {"r05": 2}
    assert lib.export()["tools"]["batch"]["feedback"] == {}
    assert lib.brief("r05")["tools"][0]["fetched_by_you"]
    assert not lib.brief("r06")["tools"][0]["fetched_by_you"]
    with pytest.raises(ValueError, match="used or failed"):
        lib.call("r05", "test", 2, dict(before_get, text="got it"))
    for review in ("failed", "used", "used"):
        lib.call("r05", "test", 2, dict(before_get, text=review))
    summary = lib.brief("lead1")["tools"][0]
    assert summary["users"] == 1 and summary["failures"] == 0
    archive = lib.export()
    assert json.loads(json.dumps(archive)) == archive
    archive["tools"]["batch"]["source"] = "tampered"
    assert lib.export()["tools"]["batch"]["source"] == SOURCE
    with pytest.raises(ValueError, match="published"):
        ToolLibrary().call("r01", "idea", 1, dict(op="get", name="batch"))


def test_concurrent_claim_release_and_decline():
    lib = ToolLibrary()
    ask(lib)

    def attempt(seat):
        try:
            return develop(lib, agent=seat)["claimed_by"]
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        winners = list(filter(None, workers.map(attempt, ["r03", "r04"])))
    assert len(winners) == 1
    assert lib.release("r06") == []
    assert lib.release(winners[0]) == ["batch"]
    assert lib.brief("r01")["pending"][0]["claimed_by"] is None
    develop(lib)
    with pytest.raises(ValueError, match="Claim"):
        develop(lib, "decline", number=2, text="Already handled privately")
    develop(lib, agent="r04", number=2)
    with pytest.raises(ValueError, match="Claim"):
        publish(lib)
    develop(lib, "decline", agent="r04", number=2, text="Already handled privately")
    assert lib.brief("r03")["declined"][0]["author"] == "r04"
    assert not lib.brief("r03")["pending"]
    with pytest.raises(ValueError, match="pending"):
        develop(lib)


def test_limits_and_permissions():
    lib = ToolLibrary()
    with pytest.raises(ValueError, match="pending"):
        develop(lib)
    for op in ("claim", "publish", "decline"):
        with pytest.raises(ValueError, match="Only code"):
            lib.call("lead1", "lead", 1, dict(op=op, name="batch"))
    for name in ("../paths", "Mixed", "abc def", "name" * 12, "cafebabe", "", None):
        with pytest.raises(ValueError, match="name"):
            ask(lib, name=name)
    for text in ("x" * 241, " ", "a\nb", "exec(code)", "i2-r02-5", "job-123456", "/Users/a",
                 "https://example.org/", "QR_TOKEN", "def f(x): return 1", "2026-12-15", 3):
        with pytest.raises(ValueError):
            ask(lib, text=text)
    for data in ({}, None, {"op": []}, {"op": "list", "source": "x"},
                 {"op": "claim", "name": "batch", "owner": "r04"}):
        with pytest.raises(ValueError):
            lib.call("r03", "code", 1, data)
    assert not lib.brief("r01")["pending"]
    for i in range(MAX_TICKETS):
        ask(lib, name=f"tool_{i}")
    with pytest.raises(ValueError, match="limit"):
        ask(lib)
    assert ask(lib, "r02", name="tool_1")["requesters"] == ["r01", "r02"]


@pytest.mark.parametrize("source", [
    "", None, "if (", "x" * (TOOL_SOURCE_BYTES + 1),
    "import os\ndef f(x): return x", "def f(x):\n    import os\n    return x",
    "def factor(day): return day", "@eval\ndef f(x): return x",
    "def f(x=open('file')): return x", "def f(x: open('file')): return x",
    "def f(x): return x.__class__", "def f(x): return x['callable']()",
    "def f(x): return x.to_csv('file')", "def f(x): return x.read()",
    "def f(x): return x.format_map({})", "def f(x): return '{0.__class__}'.format(x)",
    "def f(x): return getattr(x, 'items')()", "def f(x): return helper(x)",
    "def f(x): return eval(x)", "def f(x): return globals()", "def f(x): return x.os",
    "def f(x): return __import__('sys')", "def f(x): return x.keys",
    "def f(x):\n    global y\n    return x", "def f(x): return 'QR_TOKEN'",
    "def f(x): return 'job-123456'", "def f(x): return b'bytes'",
    "def f(x): return 1e999", "def f(x): return len(x)\nprint(f([]))",
    "def f(x): return 1\ndef f(x): return 2", "def f(len): return len()",
    "def f(x, x): return x", "def f(x): break", "def f(x): return ...",
    "# coding: utf-7\ndef f(x): return x",
])
def test_refuse_unsafe_or_invalid_source_without_closing_request(source):
    lib = ToolLibrary()
    ask(lib)
    develop(lib)
    with pytest.raises(ValueError):
        publish(lib, source)
    assert not lib.export()["tools"]
    assert lib.brief("r03")["pending"][0]["claimed_by"] == "r03"
