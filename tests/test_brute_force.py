"""C3's mechanical grid (DESIGN.md section 7): its families, its pinned code and its values."""
from concurrent.futures import ThreadPoolExecutor
import warnings

import numpy as np
import pandas as pd
import pytest

from baselines.brute_force import BODY, brute_factors, grid, grid_id
from baselines.factors import TEN_FACTORS
from qrbase import pipeline
from qrbase.data import CUTOFF
from qrbase.runner import Runner, factor_id, scan
from tests.native import create_native


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    store, bars, daily = create_native(tmp_path_factory.mktemp("native"))
    return pipeline.load_data("dev", root=store, verify=True), bars, daily


def value(data, source, date):
    namespace = {}
    exec(compile(source, "factor", "exec"), namespace)
    return pd.Series(namespace["factor"](data.dayview(date)), dtype=float)


def test_grid_is_the_registered_one():
    items = grid()
    assert len(items) == 100 and {key for _, key, _ in items} == set(BODY)
    factors = brute_factors()
    assert len(factors) == 200 and len({factor_id(source) for source in factors.values()}) == 200
    assert sum(name.endswith("_sector") for name in factors) == 100
    for source in factors.values():
        scan(source)
    # Any change of any factor changes this hash. It was fixed before a score of the grid existed.
    assert grid_id() == "6afb66fa783f11ffc2328066736ffa1f1b4f6b17ac884a1aab987dfb6a1da25a"


def test_grid_matches_the_ten_factor_baseline_where_the_ideas_overlap(native):
    data, _, _ = native
    same = {"return_open_to_1459": "open_to_1500", "return_last_30m": "return_30m", "return_overnight": "overnight_gap",
            "return_1d": "prior_return_1d", "return_open_to_1459_sector": "sector_relative",
            "volatility_last_330m": "volatility", "volume_vs_clock_10d": "relative_volume"}
    factors = brute_factors()
    for mine, theirs in same.items():
        for date in (data.days[4], data.days[-1]):
            left, right = value(data, factors[mine], date), value(data, TEN_FACTORS[theirs], date).dropna()
            assert set(left.index) == set(right.index) and len(left) > 15
            np.testing.assert_allclose(left.sort_index(), right.sort_index(), rtol=1e-6)


def expected(bars, daily, i):
    """Each family on day i, in plain numpy from the store's arrays."""
    opened, high, low, close, volume = np.moveaxis(bars[i, :, :CUTOFF], -1, 0)
    last = close[:, -1]
    first = np.array([row[np.isfinite(row)][0] if np.isfinite(row).any() else np.nan for row in opened])
    day_open, day_high, day_low, day_close, day_volume = np.moveaxis(daily, -1, 0)
    past = lambda array, k: array[i - k:i]
    gaps = np.array([day_open[j] / day_close[j - 1] - 1 for j in range(i - 5, i)])
    logs = np.diff(np.log(past(day_close, 6)), axis=0)
    window_high, window_low = np.nanmax(high[:, -60:], axis=1), np.nanmin(low[:, -60:], axis=1)
    week_high, week_low = np.nanmax(past(day_high, 5), axis=0), np.nanmin(past(day_low, 5), axis=0)
    clock = np.array([bars[j, :, :CUTOFF, 4].sum(axis=1) for j in range(i - 5, i)]).mean(axis=0)
    return {
        "return_last_60m": last / close[:, -61] - 1, "return_open_to_1459": last / first - 1,
        "return_first_60m": close[:, 59] / first - 1, "return_half_hour_1100": close[:, 119] / opened[:, 90] - 1,
        "return_half_hour_1430": last / opened[:, 300] - 1, "return_overnight": first / day_close[i - 1] - 1,
        "return_overnight_5d": gaps.sum(axis=0), "return_5d": day_close[i - 1] / day_close[i - 6] - 1,
        "return_previous_close_to_1459": last / day_close[i - 1] - 1,
        "volatility_last_60m": np.nanstd(np.diff(np.log(close[:, -60:]), axis=1), axis=1, ddof=1),
        "volatility_5d": logs.std(axis=0, ddof=1),
        "range_5d": np.nanmean((past(day_high, 5) - past(day_low, 5)) / past(day_close, 5), axis=0),
        "volume_vs_clock_5d": volume.sum(axis=1) / clock,
        "volume_share_last_60m": volume[:, -60:].sum(axis=1) / volume.sum(axis=1),
        "volume_yesterday_vs_5d": day_volume[i - 1] / past(day_volume, 5).mean(axis=0),
        "range_position_today": (last - np.nanmin(low, axis=1)) / (np.nanmax(high, axis=1) - np.nanmin(low, axis=1)),
        "range_position_last_60m": (last - window_low) / (window_high - window_low),
        "range_position_5d": (last - week_low) / (week_high - week_low),
        "vwap_deviation_today": last / (np.nansum(close * volume, axis=1) / volume.sum(axis=1)) - 1,
        "vwap_deviation_last_60m": last / (np.nansum((close * volume)[:, -60:], axis=1)
                                           / volume[:, -60:].sum(axis=1)) - 1,
    }


def test_every_family_matches_plain_numpy(native):
    data, bars, daily = native
    factors = brute_factors()
    i = 20
    date = data.market.dates[i]
    columns = {ticker: list(data.market.sids).index(sid)
               for ticker, sid in zip(data.market.cross_section(i)["tickers"], data.market.security_ids(i))}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wanted = expected(bars, daily, i)
    assert {key for name, key, _ in grid() if name in wanted} == set(BODY)
    for name, array in wanted.items():
        got = value(data, factors[name], date)
        truth = pd.Series({ticker: array[column] for ticker, column in columns.items()}).dropna()
        assert set(got.index) == set(truth.index) and len(got) > 15, name
        np.testing.assert_allclose(got.sort_index(), truth.sort_index(), rtol=1e-4, atol=1e-6, err_msg=name)
        # The sector version is the same number minus the mean of the stock's sector that day.
        relative = value(data, factors[f"{name}_sector"], date)
        sector = data.dayview(date).sector().reindex(got.index)
        np.testing.assert_allclose(relative.sort_index(),
                                   (got - got.groupby(sector).transform("mean")).sort_index(), atol=1e-9, err_msg=name)


def test_every_family_runs_in_the_factor_worker(native, tmp_path):
    """The real route: a separate process, the look-ahead check and the pipe, on awkward days."""
    data, _, _ = native
    one = {}
    for name, key, _ in grid():
        one.setdefault(key, name)
    names = [name + suffix for name in one.values() for suffix in ("", "_sector")]
    factors = brute_factors()
    rows = tuple(row for row in data.rows if row in (0, 1, 2, 4, 7, 8, 12, 20, 24))
    runner = Runner(data.market, tmp_path)
    with ThreadPoolExecutor(8) as pool:
        panels = list(pool.map(lambda name: runner.run(factors[name], rows=rows, cached=False), names))
    for name, panel in zip(names, panels, strict=True):
        assert panel.shape == (len(rows), len(data.tickers))
        assert np.isfinite(panel[-1]).sum() >= 20, name
