"""Synthetic checks for the common private research helpers."""
import atexit
import runpy

import numpy as np
import pandas as pd
import pytest

from research_runtime import client, stats


def test_residual_aligns_drops_nonfinite_pairs_and_handles_redundant_controls():
    # First three observations have residuals orthogonal to both 1 and x.
    y = pd.Series([103, 102, 107, 9, np.inf, 17], index=list("abcdef"), name="y")
    x = pd.Series({"c": 3, "a": 1, "b": 2, "e": 5, "f": -np.inf, "extra": 10})
    expected = pd.Series([1., -2., 1., np.nan, np.nan, np.nan], index=y.index, name="y")
    pd.testing.assert_series_equal(stats.residual(y, x, 2 * x, min_obs=3), expected)
    assert stats.residual(y, x, min_obs=4).isna().all()


def test_residual_default_minimum_and_intercept_only():
    y = pd.Series([*range(30), pd.NA], dtype="Int64")
    assert stats.residual(y.iloc[:29]).isna().all()
    np.testing.assert_allclose(stats.residual(y), [*(np.arange(30) - 14.5), np.nan])


def test_weighted_mean_matches_labels_and_drops_missing_pairs():
    x = pd.DataFrame({"a": [2, np.nan, 2, 2, np.inf, 9],
                      "b": [4, 8, 4, 4, 6, 0], "unweighted": 500}, index=list("ABCDEF"))
    weights = pd.DataFrame({"b": [3, 5, -1, -2, 1], "a": [1, 3, 1, 1, 1], "absent": 10},
                           index=list("ABCDE")).iloc[::-1]
    expected = pd.Series([3.5, 8., np.nan, np.nan, 6., np.nan], index=x.index)
    pd.testing.assert_series_equal(stats.weighted_mean(x, weights), expected)


def test_rank_averages_ties_and_skips_missing_values_row_by_row():
    x = pd.DataFrame([[1, 3, 3, 5], [8, np.nan, np.nan, 2]], columns=list("dcba"))
    expected = pd.DataFrame([[-.25, .125, .125, .5], [.5, np.nan, np.nan, 0]], columns=x.columns)
    pd.testing.assert_frame_equal(stats.rank(x), expected)
    pd.testing.assert_series_equal(stats.rank(x.iloc[0]), expected.iloc[0])


def test_trailing_mean_respects_input_order_and_excludes_current_and_future():
    x = pd.DataFrame({"a": [2, 4, 8, 12, 51], "b": [1, np.nan, 5, 3, 20]},
                     index=[4, 1, 2, 6, 3])
    expected = pd.DataFrame({"a": [np.nan, np.nan, 3, 6, 10],
                             "b": [np.nan, np.nan, np.nan, np.nan, 4]}, index=x.index)
    pd.testing.assert_frame_equal(stats.trailing_mean(x, 2, 2), expected)
    pd.testing.assert_series_equal(stats.trailing_mean(x.a, 2, 2), expected.a)


def test_reject_invalid_requests_without_reporting_calls(monkeypatch):
    monkeypatch.setattr(stats, "CALLED", set())
    s = pd.Series([3, 1, 2])
    frame = s.to_frame()
    with pytest.raises(ValueError, match="unique"):
        stats.residual(s, s.set_axis([0, 0, 1]))
    with pytest.raises(ValueError, match="unique"):
        stats.weighted_mean(frame, pd.concat([frame, frame], axis=1))
    with pytest.raises(TypeError):
        stats.rank([3, 1, 2])
    for invalid in (True, 0, -1, 1.5):
        with pytest.raises(ValueError):
            stats.residual(s, min_obs=invalid)
        with pytest.raises(ValueError):
            stats.trailing_mean(s, invalid, 1)
    with pytest.raises(ValueError):
        stats.trailing_mean(s, 2, 3)
    assert not stats.CALLED


def test_call_names_are_deduplicated_and_exit_hook_requires_opt_in(monkeypatch):
    callbacks = []
    monkeypatch.setattr(atexit, "register", lambda *args: callbacks.append(args))
    monkeypatch.delenv("QR_REPORT_STATS", raising=False)
    runpy.run_path(stats.__file__)
    assert not callbacks
    monkeypatch.setenv("QR_REPORT_STATS", "1")
    module = runpy.run_path(stats.__file__)
    assert callbacks == [(client.report_stats, set())]
    s = pd.Series([1., 2., 4.])
    module["rank"](s)
    module["rank"](s)
    module["trailing_mean"](s, 2, 1)
    module["residual"](s, min_obs=1)
    module["weighted_mean"](s.to_frame(), s.to_frame())
    assert callbacks == [(client.report_stats, set(client.STATS))]
