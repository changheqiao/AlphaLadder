import subprocess

import numpy as np
import pytest

from baselines.factors import MOMENTUM
from baselines.run import development_baselines
from qrbase.data import MINUTES
from qrbase import pipeline
from qrbase.cv import Evaluator, folds_for
from qrbase.portfolio import summarize, score_day, weights
from qrbase.runner import FactorError, Runner, scan
from qrbase.sandbox import worker_command


LEAK_SENSE = '''
def factor(day):
    return day.today()["close"].groupby(level="ticker").last().to_dict()
'''.lstrip()


@pytest.mark.parametrize("code", [
    "open('hidden')", "np.load('hidden')", "np.memmap('hidden')", "np.fromfile('hidden')",
    "pd.read_csv('hidden')", "import os", "import gc", "import inspect", "import socket", "__import__('os')",
    "operator.attrgetter('__globals__')", "np.fromregex('hidden', 'x', int)",
    "np.lib.format.open_memmap('hidden')", "np.ctypeslib.load_library('c', '/usr/lib')",
])
def test_t1_static_guards(code):
    with pytest.raises(FactorError):
        scan(f"def factor(day):\n    {code}\n    return {{}}")


# Passes the static scan on purpose: only the OS sandbox can stop it.
def test_t1_sandbox_blocks_worker_store_access(engine, tmp_path):
    store = engine.market.stores[0]
    command = worker_command([store.root])
    if command is None:
        pytest.skip("sandbox-exec is macOS only")
    launch = subprocess.run(
        [*command[:3], "/usr/bin/true"], capture_output=True, text=True, timeout=5,
    )
    if launch.returncode and "Operation not permitted" in launch.stderr:
        pytest.skip("The enclosing environment does not permit a nested macOS sandbox")
    launch.check_returncode()
    sandboxed = Runner(engine.market, tmp_path, worker_command=command)
    protected = [store.root / "target.npy"]
    sandboxed.verify_isolation(protected)
    assert sandboxed.run(MOMENTUM, rows=engine.market.scoring_rows[:1], cached=False).shape[0] == 1


def test_t1_dayview_cutoff_and_perturbation(engine, tmp_path, monkeypatch):
    market = engine.market
    result = Runner(market, tmp_path).run(LEAK_SENSE)
    assert result.shape == market.target.shape
    with pytest.raises(FactorError, match="KeyError"):
        Runner(market, tmp_path).run('def factor(day):\n    return day.today()["close"].xs("15:00", level="minute").to_dict()')
    original = market._window

    def leaky_window(query, row, days):
        selected, limit = original(query, row, days)
        return selected, len(MINUTES) if query == "today" else limit

    monkeypatch.setattr(market, "_window", leaky_window)
    with pytest.raises(FactorError, match="Lookahead"):
        Runner(market, tmp_path).run(LEAK_SENSE, cached=False)


def test_t2_oracle(engine):
    data = engine.data
    oracle = pipeline.Factor("oracle", "test-only trusted true label")
    X = pipeline.Features(data, data.target[..., None], pipeline.FactorSet((oracle,)))
    partition = pipeline.split(data.days, train_end=data.days[7])
    model = pipeline.train(X, data.target, partition, fixed_model=engine.model)
    daily = pipeline.evaluate(model, X, data, partition.test).daily
    assert np.mean([day["pnl_bps"] for day in daily]) > 40
    assert all(day["pnl_bps"] > 0 and day["ic"] > 0.9 for day in daily)


def test_t4_cold_and_cached_determinism(engine, tmp_path):
    fresh = Evaluator(engine.data, engine.model, tmp_path)
    result = fresh.evaluate([MOMENTUM])
    assert result == fresh.evaluate([MOMENTUM])
    assert result == engine.evaluate([MOMENTUM])
    assert all(max(fold.train) < min(fold.test) for fold in folds_for(engine.data))


def test_t5_factor_cache(engine, tmp_path):
    runner = Runner(engine.market, tmp_path)
    np.testing.assert_array_equal(runner.run(MOMENTUM), runner.run(MOMENTUM, cached=False))


def test_t6_factor_timeout(engine, tmp_path):
    source = "import time\ndef factor(day):\n    time.sleep(11)\n    return {}"
    with pytest.raises(FactorError, match="time limit"):
        Runner(engine.market, tmp_path, timeout=0.1).run(source)


def test_t8_portfolio_and_baselines(engine):
    target = [0.02, -0.01, 0.005]
    np.testing.assert_allclose(weights([3, 1, 2]), [0.5, -0.5, 0])
    score = score_day([3, 1, 2], target)
    assert score["pnl_bps"] == 150
    assert score["gross"] == 1
    assert score_day([0, 0, 0], target)["pnl_bps"] == 0
    summary = summarize([score, {**score, "pnl_bps": 50}])
    assert summary["pnl_bps"] == 100 and summary["breakeven_cost_bps_per_side"] == 50
    result = development_baselines(engine)
    assert set(result) == {"zero", "momentum", "reversal", "ten_factors"}
    assert result["momentum"]["pnl_bps"] == -result["reversal"]["pnl_bps"]
    assert result["zero"]["pnl_bps"] == 0


def test_factor_limit_counts_cpu_time_not_machine_load(engine, tmp_path):
    # A factor that computes too long is refused for its CPU time.
    busy = "def factor(day):\n    x = 0\n    for i in range(10**9):\n        x += i\n    return {}"
    with pytest.raises(FactorError, match="CPU time limit"):
        Runner(engine.market, tmp_path, timeout=0.2).run(busy)
    # A factor that waits without computing is not refused for CPU, only by the wall-clock backstop.
    idle = "import time\ndef factor(day):\n    time.sleep(0.5)\n    return {}"
    values = Runner(engine.market, tmp_path / "idle", timeout=0.2).run(idle, rows=engine.data.rows[:2],
                                                                        cached=False)
    assert values.shape[0] == 2
