"""Phase-1 scale checks with fake agents: logical team sizes 1 to 16 on a fixed number of active
agents, bounded scoring queues, daily CV that does not depend on how the work was scheduled, and
a spend ledger that survives a restart."""
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from orchestrator.adapter import FakeAdapter
from orchestrator.events import read_events, replay
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS, cell_label, prior_state, session_spend
from orchestrator.tools import run_tool
from orchestrator.watchdog import Limits
from qrbase.cv import Evaluator

LONG_WINDOW = '''
import numpy as np

def factor(day):
    past = day.minutes({window})
    if past.empty:
        return {{}}
    close = past["close"].unstack("minute")
    drift = close.iloc[:, -1] / close.iloc[:, 0] - 1
    return {{ticker: float(value) for ticker, value in drift.groupby(level="ticker").mean().items()
             if np.isfinite(value)}}  # agent {agent}
'''
ACTIVE, OUTSTANDING, QUEUE_CAP = 2, 2, 4


class Team(FakeAdapter):
    """Each agent fires three long-window factors without waiting, retries when told it is busy,
    then evaluates and nominates. Records how many agents ran at once."""

    def __init__(self):
        super().__init__(self._script)
        self.lock, self.active, self.peak, self.busy = threading.Lock(), 0, 0, 0

    def _retry(self, tool, *argv):
        """What an agent does with a busy refusal: wait a moment and ask again."""
        while True:
            try:
                return tool(*argv)
            except ValueError as exc:
                assert "busy" in str(exc), exc
                with self.lock:
                    self.busy += 1
                time.sleep(0.05)

    def _script(self, session, tool):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        # A first metered response, as from a real model: it lets the scheduler launch the next agent,
        # so only the active-agent limit holds the team back.
        session.report_tokens({"total_tokens": 1})
        try:
            ids = []
            for window in (2, 3, 5):
                path = session.workdir / f"f{window}.py"
                path.write_text(LONG_WINDOW.format(window=window, agent=session.agent))
                ids.append(self._retry(tool, "submit", str(path), "--name", f"w{window}", "--why", "Drift.")["factor_id"])
            for key in ids:
                self._retry(tool, "evaluate", key, "--wait")
            tool("select", *ids)
        finally:
            with self.lock:
                self.active -= 1


def outstanding_profile(events):
    """Highest number of scoring jobs queued or running, per agent and for the trial."""
    open_jobs, per_agent, trial = {}, {}, 0
    for event in events:
        if event["type"] == "job_queued":
            open_jobs[event["job"]] = event["agent"]
            trial = max(trial, len(open_jobs))
            mine = sum(agent == event["agent"] for agent in open_jobs.values())
            per_agent[event["agent"]] = max(per_agent.get(event["agent"], 0), mine)
        elif event["type"] in {"job_finished", "job_failed"}:
            open_jobs.pop(event["job"], None)
    return per_agent, trial


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
def test_logical_team_sizes_run_on_fixed_concurrency_with_bounded_queues(engine, tmp_path, n):
    adapter = Team()
    scheduler = Scheduler(Trial(structure="token_team", n=n, rounds=1, seed=PROTOCOL_SEEDS[0], workers=2), engine,
                          adapter, tmp_path / "t", jobs=min(n, ACTIVE), token_budget=1_000_000,
                          max_outstanding=OUTSTANDING, queue_cap=QUEUE_CAP,
                          limits=Limits(pause_below=0, kill_below=0, swap_growth=1 << 50, interval=0.2))
    result = scheduler.run()
    events = list(read_events(scheduler.directory / "events.jsonl"))
    assert adapter.peak == min(n, ACTIVE)   # concurrency reached the limit and never passed it
    per_agent, trial = outstanding_profile(events)
    assert max(per_agent.values()) <= OUTSTANDING and trial <= QUEUE_CAP
    assert len(per_agent) == n and result["submissions"] == 3 * n
    assert any(event["type"] == "watchdog_started" for event in events)
    assert adapter.busy > 0      # the caps were really reached, not just never tested
    assert result["infrastructure_events"]["busy_refusals"] == adapter.busy
    assert result["infrastructure_events"]["guard_kills"] == 0
    # The event log replays to the same library and final set (finalize checks this too).
    state = replay(scheduler.directory / "events.jsonl")
    library = json.loads((scheduler.directory / "library.json").read_text())
    assert state["final_set"] == result["final_set"] and state["library"] == library and library
    # Daily CV of the final set does not depend on scheduling or the cache: a fresh evaluator with an
    # empty cache gives the same daily PnL.
    sources = [(scheduler.directory / "factors" / f"{key}.py").read_text() for key in result["final_set"]]
    fresh = Evaluator(engine.data, engine.model, tmp_path / "fresh-cache").evaluate(sources)
    np.testing.assert_array_equal([day["pnl_bps"] for day in fresh["daily"]],
                                  [day["pnl_bps"] for day in result["cv"]["daily"]])


def test_tools_return_before_agent_clis_give_up(monkeypatch):
    from orchestrator import tools
    monkeypatch.setattr(tools, "WAIT_SECONDS", 0.3)
    calls = []

    def request(action, data):
        calls.append(action)
        return {"job": "job-1"} if action == "evaluate" else {"status": "pending"}

    start = time.monotonic()
    result = run_tool(["evaluate", "abc", "--wait"], request)
    assert time.monotonic() - start < 2 and result["status"] == "pending" and "Still queued" in result["note"]


def write_session(root, trial, session, lines):
    path = Path(root) / "trials" / trial / "sessions" / session / "token-usage.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_spend_ledger_rebuilds_from_disk_and_prior_experiments_skip_and_count(tmp_path):
    old = tmp_path / "old"
    # A session cut off by a reboot: its last line is its running total; an interrupt note is skipped.
    write_session(old, "n08-random_direction-s1", "01-r01-research-1",
                  [{"total_tokens": 100, "charged_tokens": 40}, {"type": "token_budget_interrupt"},
                   {"total_tokens": 900, "charged_tokens": 300}])
    write_session(old, "n01-random_direction-s1", "01-r01-research-1", [{"total_tokens": 50}])
    (old / "plan.json").write_text(json.dumps({"variation_id": "v"}))
    (old / "progress.json").write_text(json.dumps({"completed": ["n01-random_direction-s1"]}))
    assert session_spend(old) == {"raw_tokens": 950, "charged_tokens": 350, "sessions": 2}
    done, spend, rerun = prior_state([old], "v", "i")
    assert done == set() and rerun == {"n01-s1"} and spend["charged_tokens"] == 350   # other infrastructure
    (old / "plan.json").write_text(json.dumps({"variation_id": "v", "infrastructure_id": "i"}))
    done, _, rerun = prior_state([old], "v", "i")
    assert done == {"n01-s1"} and rerun == set()
    assert cell_label("n02-random_direction-s1605851573-attempt2") == "n02-s1605851573"
    with pytest.raises(ValueError, match="different design"):
        prior_state([old], "other", "i")
