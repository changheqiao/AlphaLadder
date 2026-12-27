"""Offline resource traces should never hold up the watchdog or change its decisions."""
from datetime import datetime, timedelta
import json
from threading import Lock
from types import SimpleNamespace

import pytest

from orchestrator import resource_trace
from orchestrator.watchdog import GIB, Limits, Watchdog


def make_broker(tmp_path):
    return SimpleNamespace(directory=tmp_path, round=1, paused=None, blocked_agents={}, lock=Lock(),
                           log=lambda *a, **kw: None, outstanding=lambda: ["a", "b"],
                           sessions={"private-token": object()})


@pytest.fixture
def metrics(monkeypatch):
    ticks = iter([0, 20, 80, 40])
    monkeypatch.setattr(resource_trace.psutil, "cpu_percent", lambda interval: next(ticks))
    monkeypatch.setattr(resource_trace.psutil, "virtual_memory", lambda: SimpleNamespace(total=16 * GIB))


def summary(path):
    return json.loads((path / "resource-summary.json").read_text())


def test_watchdog_trace_and_aggregates_on_exception(tmp_path, metrics):
    broker = make_broker(tmp_path)
    readings = iter([(.50, 0), (.10, 2 * GIB), (.45, 3 * GIB)])
    with pytest.raises(RuntimeError, match="trial failed"):
        with Watchdog(broker, Limits(interval=60), resource_trace=True, host=lambda: next(readings),
                      tree=lambda pid: (GIB, [(GIB, 9876543)]), size=lambda _: 0) as dog:
            dog.register("r03", 1234567, tmp_path / "secret")
            dog.tick()
            broker.round = 2
            broker.sessions["another-private-token"] = object()
            dog.tick()
            dog.unregister("r03")
            broker.sessions.clear()
            with broker.lock:  # cannot reacquire this lock in sample()
                dog.tick()
            raise RuntimeError("trial failed")

    raw = (tmp_path / "resources.jsonl").read_text()
    assert all(item not in raw for item in ("private-token", "secret", "9876543", "1234567"))
    first, second, third = map(json.loads, raw.splitlines())
    assert datetime.fromisoformat(first["time"]).utcoffset() == timedelta(0)
    assert first["round"] == 1 and first["cpu_percent"] is None and not first["paused"]
    assert first["available_bytes"] == 8 * GIB and first["agent_bytes"] == {"r03": GIB}
    assert second["round"] == 2 and second["cpu_percent"] == 20 and second["paused"]
    assert second["active_agents"] == 2 and second["outstanding_jobs"] == 2
    assert second["swap_bytes"] == second["swap_growth_bytes"] == 2 * GIB
    assert third["outstanding_jobs"] is None and not third["agent_bytes"]
    result = summary(tmp_path)
    assert result["samples"] == 3 and result["cpu_samples"] == 2 and result["error_count"] == 0
    assert result["cpu_peak_percent"] == 80 and result["cpu_mean_percent"] == 50
    assert result["min_available_fraction"] == .10 and result["min_available_bytes"] == round(1.6 * GIB)
    assert result["peak_swap_bytes"] == result["max_swap_growth_bytes"] == 3 * GIB
    assert result["max_active_agents"] == result["max_outstanding_jobs"] == result["paused_samples"] == 2
    assert result["jobs_unobserved"] == 1 and result["peak_agent_bytes"] == {"r03": GIB}
    assert broker.paused is None


def test_failed_output_cannot_disable_process_protection(tmp_path, metrics):
    (tmp_path / "resources.jsonl").write_text("preserve")
    killed = []
    with Watchdog(make_broker(tmp_path), Limits(interval=60), resource_trace=True, host=lambda: (.5, 0),
                  tree=lambda pid: (6 * GIB, [(5 * GIB, 22)]), kill=killed.append, size=lambda _: 0) as dog:
        dog.register("r03", 21, tmp_path)
        dog.tick()
    assert killed == [22]
    assert (tmp_path / "resources.jsonl").read_text() == "preserve"
    assert summary(tmp_path)["errors"] == {"write": 1}


def test_trace_opt_in_and_empty_sample_windows(tmp_path):
    with Watchdog(make_broker(tmp_path), Limits(interval=60)):
        pass
    assert not list(tmp_path.iterdir())
    with Watchdog(make_broker(tmp_path), Limits(interval=60), resource_trace=True):
        pass
    result = summary(tmp_path)
    assert result["samples"] == 0 and result["cpu_mean_percent"] is result["peak_swap_bytes"] is None
