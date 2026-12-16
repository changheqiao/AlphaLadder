"""Resource guard: agent memory, host pressure pause and resume, workdir size, scoring admission."""
import subprocess
import sys
import time

import pytest

from orchestrator.watchdog import GIB, Limits, Watchdog


class FakeBroker:
    def __init__(self):
        self.paused, self.blocked_agents, self.events = None, {}, []

    def log(self, event_type, **fields):
        self.events.append((event_type, fields))

    def kinds(self):
        return [name if name != "guard_hit" else fields["kind"] for name, fields in self.events]


def guard(trees=None, host=(0.5, 0), sizes=None, **limits):
    broker, killed, clock = FakeBroker(), [], [0.0]
    state = {"trees": trees or {}, "host": host, "sizes": sizes or {}}
    dog = Watchdog(broker, Limits(**limits), tree=lambda pid: state["trees"].get(pid, (0, [])),
                   host=lambda: state["host"], size=lambda path: state["sizes"].get(path.name, 0),
                   kill=killed.append, clock=lambda: clock[0])
    return dog, broker, killed, state, clock


def test_an_agent_over_its_hard_limit_loses_its_largest_process_not_the_cli(tmp_path):
    dog, broker, killed, state, _ = guard({100: (5 * GIB, [(4 * GIB, 101), (GIB, 102)])})
    dog.register("r01", 100, tmp_path / "w1")
    dog.tick()
    assert killed == [101] and "agent_memory_kill" in broker.kinds()


def test_soft_limit_logs_once():
    dog, broker, killed, _, _ = guard({100: (3 * GIB, [(3 * GIB, 101)])})
    dog.register("r01", 100, "w")
    dog.tick()
    dog.tick()
    assert killed == [] and broker.kinds().count("agent_memory_soft") == 1


def test_host_pressure_pauses_scoring_and_resumes_after_it_holds():
    dog, broker, killed, state, clock = guard(host=(0.10, 0))
    dog.tick()
    assert broker.paused and "host memory low" in broker.paused
    state["host"] = (0.30, 0)
    clock[0] = 10
    dog.tick()
    assert broker.paused                      # healthy, but not for 60 s yet
    clock[0] = 75
    dog.tick()
    assert broker.paused is None and broker.kinds()[-1] == "host_resume"


def test_fast_swap_growth_pauses_and_critical_memory_kills_the_largest_agent_process():
    dog, broker, killed, state, clock = guard({1: (GIB, [(GIB, 11)]), 2: (3 * GIB, [(3 * GIB, 21)])},
                                              host=(0.5, 0))
    dog.register("r01", 1, "a")
    dog.register("r02", 2, "b")
    dog.tick()
    state["host"], clock[0] = (0.5, 2 * GIB), 60
    dog.tick()
    assert "swap grew" in broker.paused
    state["host"] = (0.05, 2 * GIB)
    dog.tick()
    assert killed == [21] and "host_memory_kill" in broker.kinds()


def test_a_full_workdir_blocks_that_agents_scoring_until_cleaned(tmp_path):
    dog, broker, _, state, clock = guard(sizes={"w1": 6 * GIB})
    dog.register("r01", 1, tmp_path / "w1")
    dog.tick()
    assert "6.0 GiB" in broker.blocked_agents["r01"]
    state["sizes"]["w1"], clock[0] = 100, 31
    dog.tick()
    assert "r01" not in broker.blocked_agents


def test_a_real_memory_hog_is_killed(tmp_path):
    hog = subprocess.Popen([sys.executable, "-c",
                            "import time\nx = bytearray(300 * 2**20)\nfor i in range(0, len(x), 4096): x[i] = 1\n"
                            "time.sleep(60)"])
    parent = subprocess.Popen(["sleep", "60"])
    try:
        time.sleep(1.5)
        broker = FakeBroker()
        # The hog stands in for a child of the registered CLI process.
        from orchestrator import watchdog as module
        dog = Watchdog(broker, Limits(agent_soft=50 * 2**20, agent_hard=100 * 2**20),
                       tree=lambda pid: (module.tree_usage(hog.pid)[0] + module.tree_usage(pid)[0],
                                         [(module.private_bytes(module.psutil.Process(hog.pid)), hog.pid)]))
        dog.register("r01", parent.pid, tmp_path)
        dog.tick()
        assert hog.wait(timeout=10) != 0 and parent.poll() is None
    finally:
        for process in (hog, parent):
            if process.poll() is None:
                process.kill()


@pytest.mark.skipif(sys.platform != "darwin", reason="phys_footprint is the macOS measure; Linux USS "
                    "counts clean pages of a file that only one process maps")
def test_reading_the_mapped_store_is_not_an_agents_own_memory_but_a_copy_is(tmp_path):
    """The store is opened with np.load(mmap_mode="r"). A script that reads all of it has the whole
    mapping in its RSS, shared with every other reader; only the copy it makes is its own. Measuring
    RSS killed agent scripts that held 0.2-0.4 GiB of their own (smoke run of 2026-11-26)."""
    import numpy as np
    from orchestrator import watchdog as module

    store = tmp_path / "bars.npy"
    np.save(store, np.ones(192 * 2**20 // 8))
    script = ("import sys, time\nimport numpy as np\n"
              "bars = np.load(sys.argv[1], mmap_mode='r')\n"
              "total = float(bars[::512].sum())\n"                  # reads every page of the mapping
              "copy = np.array(bars[:32 * 2**20 // 8])\n"           # its own copy of a sixth
              "print('ready', flush=True)\ntime.sleep(60)\n")
    reader = subprocess.Popen([sys.executable, "-c", script, str(store)], stdout=subprocess.PIPE, text=True)
    try:
        assert reader.stdout.readline().strip() == "ready"
        process = module.psutil.Process(reader.pid)
        resident, own = process.memory_info().rss, module.private_bytes(process)
        assert resident - own > 128 * 2**20                  # most of the mapping is resident, not own
        assert 32 * 2**20 <= own < 128 * 2**20
    finally:
        reader.kill()
        reader.wait()


def test_a_process_whose_own_memory_cannot_be_read_counts_for_nothing(monkeypatch, tmp_path):
    """No RSS fallback: such a process is logged once and never killed for the agent limit."""
    from orchestrator import watchdog as module

    class Refused:
        pid = 1

        def memory_full_info(self):
            raise module.psutil.AccessDenied(self.pid)

        def memory_info(self):
            raise AssertionError("RSS must not be used")

    monkeypatch.setattr(module, "FOOTPRINT", None)
    assert module.private_bytes(Refused()) is None
    cli = subprocess.Popen(["/bin/sh", "-c", "sleep 60 & wait"])
    try:
        deadline = time.monotonic() + 5
        while not module.psutil.Process(cli.pid).children() and time.monotonic() < deadline:
            time.sleep(0.05)
        monkeypatch.setattr(module, "private_bytes", lambda process: None)
        broker, killed = FakeBroker(), []
        dog = Watchdog(broker, Limits(agent_soft=1, agent_hard=2), host=lambda: (0.5, 0),
                       size=lambda path: 0, kill=killed.append)
        dog.register("r01", cli.pid, tmp_path)
        dog.tick()
        dog.tick()
        assert killed == [] and broker.kinds() == ["memory_unmeasured"]
    finally:
        try:
            for process in module.psutil.Process(cli.pid).children():
                process.kill()
        except module.psutil.Error:
            pass
        cli.kill()
        cli.wait()


def test_the_memory_measure_is_recorded_with_the_limits():
    from orchestrator import watchdog as module

    assert Limits().as_dict()["memory_metric"] == module.MEMORY_METRIC
    assert module.MEMORY_METRIC == ("phys_footprint" if sys.platform == "darwin" else "uss")


def test_scoring_admission_refuses_beyond_the_caps_without_counting_a_try(engine, tmp_path):
    from orchestrator.broker import Broker

    broker = Broker(tmp_path / "t", engine, structure="token_team", researchers=("r01",), workers=1,
                    max_outstanding=1, queue_cap=5)
    try:
        broker.open_round(1)
        token = broker.open_session("r01", "research", None, token_budget=1000)
        slow = "import time\ndef factor(day):\n    time.sleep(0.3)\n    return {}\n"
        broker.call(token, "submit", {"source": slow, "name": "a", "why": "x"})
        with pytest.raises(ValueError, match="busy: you already have 1"):
            broker.call(token, "submit", {"source": slow + "#2\n", "name": "b", "why": "x"})
        broker.paused = "host memory low"
        with pytest.raises(ValueError, match="scoring is paused"):
            broker.call(token, "quick", {"source": slow})
        assert broker.submits == 1 and broker.quick_checks == 0
    finally:
        broker.close()


def test_a_pause_that_never_clears_ends_the_cell_as_host_pressure():
    from orchestrator.watchdog import HostPressure
    dog, broker, _, state, clock = guard(host=(0.10, 0), max_pause=100)
    dog.tick()
    clock[0] = 150
    dog.tick()
    assert dog.aborted and "host_pause_abort" in broker.kinds()
    with pytest.raises(HostPressure, match="host_pressure"):
        dog.wait_until_resumed("r02")
