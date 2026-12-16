"""Frozen factor definitions for the baselines, the example factor and the fake adapter.

The ten-factor baseline was chosen from the literature before looking at any score, and it
stays inside PROBLEM.md's description (returns over several windows, volatility, volume, size):

| factor | idea | reference |
|---|---|---|
| open_to_1500 | intraday momentum, open to 14:59 | Gao, Han, Li, Zhou (2018), market level; used here across stocks |
| first_30m | first half hour predicts the last | Gao, Han, Li, Zhou (2018), market level; used here across stocks |
| return_30m | last half hour before 15:00 | short-horizon continuation/reversal |
| overnight_gap | previous close to today's open | Lou, Polk, Skouras (2019) |
| prior_return_1d | previous session's close-to-close return | short-term reversal |
| seasonal_last_hour | mean 15:00-to-close return over the past 10 sessions | Heston, Korajczyk, Sadka (2010) |
| sector_relative | open_to_1500 minus its sector mean | industry-adjusted momentum |
| volatility | realized volatility of one-minute returns to 14:59 | |
| relative_volume | volume to 14:59 against the same clock time on past 10 sessions | |
| size | log market value at 14:59 | |
"""

MOMENTUM = '''
def factor(day):
    bars = day.today()
    close = bars["close"].unstack("minute")
    opened = bars["open"].unstack("minute")
    return (close["14:59"] / opened.bfill(axis=1).iloc[:, 0] - 1).to_dict()
'''.lstrip()

REVERSAL = """
def factor(day):
    bars = day.today()
    close = bars["close"].unstack("minute")
    opened = bars["open"].unstack("minute")
    return (1 - close["14:59"] / opened.bfill(axis=1).iloc[:, 0]).to_dict()
""".lstrip()

EXAMPLE = '''
"""Example factor: return from the open to 14:59. Copy it and change it.

day.today() is a DataFrame indexed by (ticker, minute) with minutes "09:30" ... "14:59" and
columns open, high, low, close, volume. Return {ticker: float}; NaN values are dropped.
"""


def factor(day):
    bars = day.today()
    close = bars["close"].unstack("minute")          # rows: tickers, columns: minutes
    first_open = bars["open"].unstack("minute").bfill(axis=1).iloc[:, 0]
    return (close["14:59"] / first_open - 1).to_dict()
'''.lstrip()

TEN_FACTORS = {
    "open_to_1500": MOMENTUM,
    "first_30m": '''
def factor(day):
    bars = day.today()
    close = bars["close"].unstack("minute")
    opened = bars["open"].unstack("minute")
    return (close["09:59"] / opened["09:30"] - 1).to_dict()
'''.lstrip(),
    "return_30m": '''
def factor(day):
    close = day.today()["close"].unstack("minute")
    return (close["14:59"] / close["14:29"] - 1).to_dict()
'''.lstrip(),
    "overnight_gap": '''
def factor(day):
    previous = day.daily(1)["close"].droplevel("date")
    opened = day.today()["open"].unstack("minute").bfill(axis=1).iloc[:, 0]
    return (opened / previous.reindex(opened.index) - 1).to_dict()
'''.lstrip(),
    "prior_return_1d": '''
def factor(day):
    close = day.daily(2)["close"].unstack("ticker")
    if len(close) < 2:
        return {}
    return (close.iloc[-1] / close.iloc[0] - 1).to_dict()
'''.lstrip(),
    "seasonal_last_hour": '''
def factor(day):
    close = day.minutes(10)["close"]
    if close.empty:
        return {}
    at_1500 = close.xs("14:59", level="minute")
    at_close = close.xs("15:59", level="minute")
    last_hour = (at_close / at_1500 - 1).groupby(level="ticker").mean()
    return last_hour.reindex(day.universe()).to_dict()
'''.lstrip(),
    "sector_relative": '''
def factor(day):
    bars = day.today()
    close = bars["close"].unstack("minute")
    opened = bars["open"].unstack("minute")
    move = close["14:59"] / opened.bfill(axis=1).iloc[:, 0] - 1
    sector = day.sector().reindex(move.index)
    return (move - move.groupby(sector).transform("mean")).to_dict()
'''.lstrip(),
    "volatility": '''
def factor(day):
    import numpy as np
    close = day.today()["close"].unstack("minute")
    return np.log(close).diff(axis=1).std(axis=1).to_dict()
'''.lstrip(),
    "relative_volume": '''
def factor(day):
    today = day.today()["volume"].groupby(level="ticker").sum()
    minutes = day.minutes(10)["volume"]
    if minutes.empty:
        return {}
    history = minutes.unstack("minute").loc[:, :"14:59"].sum(axis=1)
    usual = history.groupby(level="ticker").mean()
    usual = usual.reindex(today.index)
    return (today / usual.where(usual > 0)).to_dict()
'''.lstrip(),
    "size": '''
def factor(day):
    import numpy as np
    close = day.today()["close"].unstack("minute")["14:59"]
    cap = close * day.shares().reindex(close.index)
    return np.log(cap.where(cap > 0)).to_dict()
'''.lstrip(),
}
