"""C3: a fixed grid of about 200 mechanical factors, with no agent and no search (DESIGN.md section 7).

The registered text asks for "returns over many windows (minutes, open to 14:59, overnight, 1 to 20 days),
volatility, volume ratios, range position, VWAP deviation, each raw and sector-relative". The grid below is
100 raw factors in those families, and each again with its sector mean removed: 200 in all. The windows were
written from that text, after the sweeps and before any score of this grid existed. Nothing in it was chosen or
dropped for its score. `grid_id()` hashes every factor's code and tests/test_brute_force.py pins it, so a silent
change is caught. A window of k days always means k completed sessions before today: k returns need k + 1 closes.

Agents that do not beat this have found nothing beyond enumeration. `brute-32` and `brute-all` use the same rules
as the agents' union (score/slate.py): the 32 best by single-factor development CV after dropping any factor
correlated above 0.9 with a better one, and the fixed model on the whole grid.
"""
from functools import lru_cache

from qrbase.artifacts import digest

# Every factor returns {ticker: value}. `finish` drops infinite and missing values and, for the sector-relative
# version, removes the mean of the ticker's sector.
HEAD = '''
import numpy as np
import pandas as pd


def finish(values, day):
    values = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan)
    if SECTOR:
        sector = day.sector().reindex(values.index)
        values = values - values.groupby(sector).transform("mean")
    return values.dropna().to_dict()


def today_wide(day, field):
    return day.today()[field].unstack("minute")


'''

# ----- returns ----------------------------------------------------------------------------------------------------
LAST = (5, 10, 15, 20, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 210, 240, 270, 300, 315)
FIRST = (5, 10, 15, 30, 45, 60, 90, 120)
HALF_HOURS = ("09:30", "10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00", "14:30")
OVERNIGHT_DAYS = (2, 3, 5, 10, 20)
RETURN_DAYS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20)

BODY = {
    "last_minutes": '''def factor(day):
    close = today_wide(day, "close")
    before = close.iloc[:, -1 - {w}] if close.shape[1] > {w} else close.iloc[:, 0]
    return finish(close["14:59"] / before - 1, day)
''',
    "open_to_1459": '''def factor(day):
    close, opened = today_wide(day, "close"), today_wide(day, "open")
    return finish(close["14:59"] / opened.bfill(axis=1).iloc[:, 0] - 1, day)
''',
    "first_minutes": '''def factor(day):
    close, opened = today_wide(day, "close"), today_wide(day, "open")
    return finish(close.iloc[:, {w} - 1] / opened.bfill(axis=1).iloc[:, 0] - 1, day)
''',
    "half_hour": '''def factor(day):
    close, opened = today_wide(day, "close"), today_wide(day, "open")
    minutes = list(close.columns)
    start = minutes.index("{m}")
    stop = min(start + 29, len(minutes) - 1)
    return finish(close.iloc[:, stop] / opened.iloc[:, start] - 1, day)
''',
    "overnight_gap": '''def factor(day):
    previous = day.daily(1)["close"].droplevel("date")
    opened = today_wide(day, "open").bfill(axis=1).iloc[:, 0]
    return finish(opened / previous.reindex(opened.index) - 1, day)
''',
    "overnight_sum": '''def factor(day):
    daily = day.daily({k} + 1)
    close, opened = daily["close"].unstack("ticker"), daily["open"].unstack("ticker")
    gaps = opened / close.shift(1) - 1
    return finish(gaps.sum(min_count=1), day)
''',
    "days_return": '''def factor(day):
    close = day.daily({k} + 1)["close"].unstack("ticker")
    if len(close) < 2:
        return {{}}
    return finish(close.iloc[-1] / close.iloc[0] - 1, day)
''',
    "previous_close_to_1459": '''def factor(day):
    previous = day.daily(1)["close"].droplevel("date")
    close = today_wide(day, "close")["14:59"]
    return finish(close / previous.reindex(close.index) - 1, day)
''',
    # ----- volatility -----------------------------------------------------------------------------------------------
    "minute_volatility": '''def factor(day):
    close = today_wide(day, "close").iloc[:, -{w}:]
    return finish(np.log(close).diff(axis=1).std(axis=1), day)
''',
    "daily_volatility": '''def factor(day):
    close = day.daily({k} + 1)["close"].unstack("ticker")
    return finish(np.log(close).diff().std(), day)
''',
    "daily_range": '''def factor(day):
    daily = day.daily({k})
    ratio = (daily["high"] - daily["low"]) / daily["close"]
    return finish(ratio.groupby(level="ticker").mean(), day)
''',
    # ----- volume ratios --------------------------------------------------------------------------------------------
    "volume_to_clock": '''def factor(day):
    today = day.today()["volume"].groupby(level="ticker").sum()
    past = day.minutes({k})["volume"]
    if past.empty:
        return {{}}
    history = past.unstack("minute").loc[:, :"14:59"].sum(axis=1).groupby(level="ticker").mean()
    usual = history.reindex(today.index)
    return finish(today / usual.where(usual > 0), day)
''',
    "volume_share_last": '''def factor(day):
    volume = today_wide(day, "volume")
    total = volume.sum(axis=1)
    return finish(volume.iloc[:, -{w}:].sum(axis=1) / total.where(total > 0), day)
''',
    "volume_yesterday": '''def factor(day):
    volume = day.daily({k})["volume"].unstack("ticker")
    if len(volume) < 2:
        return {{}}
    return finish(volume.iloc[-1] / volume.mean().where(volume.mean() > 0), day)
''',
    # ----- range position -------------------------------------------------------------------------------------------
    "range_today": '''def factor(day):
    high, low, close = today_wide(day, "high"), today_wide(day, "low"), today_wide(day, "close")
    top, bottom = high.max(axis=1), low.min(axis=1)
    return finish((close["14:59"] - bottom) / (top - bottom).where(top > bottom), day)
''',
    "range_last": '''def factor(day):
    high, low, close = today_wide(day, "high"), today_wide(day, "low"), today_wide(day, "close")
    top, bottom = high.iloc[:, -{w}:].max(axis=1), low.iloc[:, -{w}:].min(axis=1)
    return finish((close["14:59"] - bottom) / (top - bottom).where(top > bottom), day)
''',
    "range_days": '''def factor(day):
    daily = day.daily({k})
    high, low = daily["high"].unstack("ticker").max(), daily["low"].unstack("ticker").min()
    close = today_wide(day, "close")["14:59"]
    high, low = high.reindex(close.index), low.reindex(close.index)
    return finish((close - low) / (high - low).where(high > low), day)
''',
    # ----- VWAP deviation -------------------------------------------------------------------------------------------
    "vwap_today": '''def factor(day):
    close, volume = today_wide(day, "close"), today_wide(day, "volume")
    vwap = (close * volume).sum(axis=1) / volume.sum(axis=1).where(volume.sum(axis=1) > 0)
    return finish(close["14:59"] / vwap - 1, day)
''',
    "vwap_last": '''def factor(day):
    close, volume = today_wide(day, "close").iloc[:, -{w}:], today_wide(day, "volume").iloc[:, -{w}:]
    traded = volume.sum(axis=1)
    vwap = (close * volume).sum(axis=1) / traded.where(traded > 0)
    return finish(close.iloc[:, -1] / vwap - 1, day)
''',
}


def grid():
    """[(name, family body key, parameters)] of the 100 raw factors, in a fixed order."""
    items = []

    def add(name, key, **parameters):
        items.append((name, key, parameters))

    for w in LAST:
        add(f"return_last_{w}m", "last_minutes", w=w)
    add("return_open_to_1459", "open_to_1459")
    for w in FIRST:
        add(f"return_first_{w}m", "first_minutes", w=w)
    for m in HALF_HOURS:
        add(f"return_half_hour_{m.replace(':', '')}", "half_hour", m=m)
    add("return_overnight", "overnight_gap")
    for k in OVERNIGHT_DAYS:
        add(f"return_overnight_{k}d", "overnight_sum", k=k)
    for k in RETURN_DAYS:
        add(f"return_{k}d", "days_return", k=k)
    add("return_previous_close_to_1459", "previous_close_to_1459")
    for w in (15, 30, 60, 120, 240, 330):
        add(f"volatility_last_{w}m", "minute_volatility", w=w)
    for k in (3, 5, 10, 20):
        add(f"volatility_{k}d", "daily_volatility", k=k)
    for k in (1, 3, 5, 10, 20):
        add(f"range_{k}d", "daily_range", k=k)
    for k in (1, 3, 5, 10):
        add(f"volume_vs_clock_{k}d", "volume_to_clock", k=k)
    for w in (15, 30, 60, 90):
        add(f"volume_share_last_{w}m", "volume_share_last", w=w)
    for k in (5, 10, 20):
        add(f"volume_yesterday_vs_{k}d", "volume_yesterday", k=k)
    add("range_position_today", "range_today")
    for w in (30, 60, 120, 240):
        add(f"range_position_last_{w}m", "range_last", w=w)
    for k in (2, 5, 10, 20):
        add(f"range_position_{k}d", "range_days", k=k)
    add("vwap_deviation_today", "vwap_today")
    for w in (15, 30, 60, 120, 240):
        add(f"vwap_deviation_last_{w}m", "vwap_last", w=w)
    return items


@lru_cache(maxsize=1)
def brute_factors():
    """{name: source} of the whole grid, raw and sector-relative, in a fixed order."""
    sources = {}
    for name, key, parameters in grid():
        body = BODY[key].format(**parameters)
        for suffix, sector in (("", "False"), ("_sector", "True")):
            sources[name + suffix] = f"SECTOR = {sector}\n" + HEAD.lstrip("\n") + body
    return sources


def grid_id():
    return digest({name: source for name, source in brute_factors().items()})
