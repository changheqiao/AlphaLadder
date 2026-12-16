"""Development-data helper for an agent's own analysis scripts. Run scripts with `qr-python`.

    from qrbase import research as R

    R.days()                                  # development session dates
    day = R.dayview("2026-03-02")             # the same `day` object factor(day) receives
    days = R.sample_days(60, seed=123)        # evenly spread or seeded random dates
    panel = R.panel("my_factor.py", days)     # rows (date, ticker): value, target, size, sector
    R.score(panel)                            # daily IC, rank IC, direct PnL, with standard errors
    R.target("2026-03-02")                    # 15:00-to-close returns by ticker for one day

`panel` accepts a factor file or a function `f(day) -> {ticker: float}`. Your code runs here in
your own process, on development data only; qr-submit still runs it in the harness sandbox.
`target` is the label the score uses. Looking at it many times is how overfitting happens: use
it to test reasons, not to search for windows and thresholds.
"""
from pathlib import Path
import random

import numpy as np
import pandas as pd

from qrbase import pipeline
from qrbase.cv import folds_for, quick_summary
from qrbase.portfolio import score_day

_DATA = None


def data():
    """The development data (`QR_DEV_STORE`), loaded once."""
    global _DATA
    if _DATA is None:
        _DATA = pipeline.load_data("dev")
    return _DATA


def days():
    return list(data().days)


def dayview(date):
    return data().dayview(date)


def sample_days(count, seed=None):
    """`count` development dates: evenly spread, or a seeded random draw when `seed` is given."""
    all_days = days()
    if count >= len(all_days):
        return all_days
    if seed is None:
        return [all_days[i] for i in sorted(set(np.linspace(0, len(all_days) - 1, count).round().astype(int)))]
    return sorted(random.Random(seed).sample(all_days, count))


def _row(date):
    d = data()
    return d.rows[d.days.index(date)]


def _columns(row):
    market = data().market
    index = {sid: i for i, sid in enumerate(market.sids)}
    tickers = market.cross_section(row)["tickers"]
    return tickers, [index[sid] for sid in market.security_ids(row)]


def target(date):
    row = _row(date)
    tickers, columns = _columns(row)
    return pd.Series(data().market.target[row, columns], index=tickers, name="target")


def _load(factor):
    if callable(factor):
        return factor
    namespace = {}
    exec(compile(Path(factor).read_text(), str(factor), "exec"), namespace)
    if not callable(namespace.get("factor")):
        raise TypeError(f"{factor} does not define factor(day)")
    return namespace["factor"]


def panel(factor, dates=None):
    """Factor values with the target, size and sector, one row per (date, ticker)."""
    function = _load(factor)
    market = data().market
    frames = []
    for date in dates or days():
        row = _row(date)
        tickers, columns = _columns(row)
        values = function(dayview(date)) or {}
        section = market.cross_section(row)
        frames.append(pd.DataFrame({
            "date": date, "ticker": tickers,
            "value": [float(values.get(ticker, np.nan)) for ticker in tickers],
            "target": market.target[row, columns], "size": market.size[row, columns],
            "sector": section["sector"],
        }))
    return pd.concat(frames, ignore_index=True).set_index(["date", "ticker"])


def score(frame, column="value"):
    """The same screening statistics as qr-quick, for any column of a panel."""
    daily = []
    for date, group in frame.groupby(level="date", sort=True):
        prediction, label = group[column].to_numpy(float), group["target"].to_numpy(float)
        eligible = np.isfinite(label)
        day = {"date": date, **score_day(prediction, label, group["size"].to_numpy(float))}
        day["coverage"] = float(np.isfinite(prediction[eligible]).mean()) if eligible.any() else 0.0
        daily.append(day)
    d = data()
    fold_of = {d.days[position]: number for number, window in enumerate(folds_for(d)) for position in window.test}
    return quick_summary(daily, fold_of)
