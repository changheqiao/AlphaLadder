"""Numeric helpers for private research scripts. All observations come from the caller."""
import atexit
import os

import numpy as np
import pandas as pd


CALLED: set[str] = set()
if os.environ.get("QR_REPORT_STATS") == "1":
    from research_runtime.client import report_stats

    atexit.register(report_stats, CALLED)


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def residual(y, *xs, min_obs=30):
    """OLS residuals with an intercept, aligned to y's index.

    Supply Series with unique labels. Fit only rows where every value is finite.
    Return NaN for excluded rows or the entire series below min_obs.
    With no regressors, subtract the finite mean.
    """
    _positive_int(min_obs, "min_obs")
    for series in (y, *xs):
        if not isinstance(series, pd.Series):
            raise TypeError("Expected pandas Series")
        if not series.index.is_unique:
            raise ValueError("Series must have unique labels")
    target = y.to_numpy(dtype=float, na_value=np.nan)
    controls = [x.reindex(y.index).to_numpy(dtype=float, na_value=np.nan) for x in xs]
    design = np.column_stack([np.ones(len(y)), *controls])
    keep = np.isfinite(target) & np.isfinite(design).all(axis=1)
    values = np.full(len(y), np.nan)
    if keep.sum() >= min_obs:
        a, b = design[keep], target[keep]
        values[keep] = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
    result = pd.Series(values, index=y.index, name=y.name)
    CALLED.add("residual")
    return result


def weighted_mean(x, weights):
    """Return a Series of row means, matching weights to x on both axes.

    Both DataFrames need unique labels. Ignore missing or nonfinite pairs.
    Signed weights are allowed. A nonpositive total weight gives NaN.
    """
    for frame in (x, weights):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Expected pandas DataFrames")
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError("DataFrames must have unique row and column labels")
    values = x.astype(float)
    aligned = weights.reindex(index=x.index, columns=x.columns).astype(float)
    valid = np.isfinite(values) & np.isfinite(aligned)
    aligned = aligned.where(valid)
    total = aligned.sum(axis=1)
    result = (values.where(valid) * aligned).sum(axis=1, min_count=1) / total.where(total > 0)
    CALLED.add("weighted_mean")
    return result


def rank(x):
    """Percentile rank minus 0.5 within a Series or each DataFrame row.

    Average ties, exclude missing values and preserve them in the output.
    """
    if not isinstance(x, (pd.Series, pd.DataFrame)):
        raise TypeError("Expected a pandas Series or DataFrame")
    result = x.rank(axis=x.ndim - 1, method="average", pct=True) - 0.5
    CALLED.add("rank")
    return result


def trailing_mean(x, window, min_periods):
    """Mean over the preceding window rows of a Series or DataFrame.

    Pass one time-ordered series per column. No sorting or grouping is done.
    Exclude the current row. Require min_periods finite values per column.
    """
    if not isinstance(x, (pd.Series, pd.DataFrame)):
        raise TypeError("Expected a pandas Series or DataFrame")
    _positive_int(window, "window")
    _positive_int(min_periods, "min_periods")
    if min_periods > window:
        raise ValueError("min_periods must not exceed window")
    result = x.shift(1).rolling(window, min_periods=min_periods).mean()
    CALLED.add("trailing_mean")
    return result
