"""Public factor interface. The worker receives data from a trusted date-scoped reader."""
import numpy as np
import pandas as pd

from qrbase.data import FIELDS, MINUTES


class DayView:
    def __init__(self, section, reader):
        self.date = section["date"]
        self._tickers = tuple(section["tickers"])
        self._sector = tuple(section["sector"])
        self._shares = tuple(section["shares"])
        self._reader = reader

    def universe(self):
        return self._tickers

    def sector(self):
        return pd.Series(self._sector, index=self._tickers, name="sector", dtype="object")

    def shares(self):
        return pd.Series(self._shares, index=self._tickers, name="shares", dtype=float)

    def today(self):
        """Current-session bars, indexed by (ticker, minute) in New York time."""
        return self._frame("today", 0, ["ticker", "minute"])

    def minutes(self, lookback_days):
        """Completed sessions, indexed by (date, ticker, minute), oldest first."""
        return self._frame("minutes", lookback_days, ["date", "ticker", "minute"])

    def daily(self, lookback_days):
        """Completed sessions' OHLCV, indexed by (date, ticker)."""
        return self._frame("daily", lookback_days, ["date", "ticker"])

    def _frame(self, query, lookback, names):
        frames = []
        for date, tickers, values in self._reader(query, lookback):
            levels = [tickers]
            if query != "today":
                levels.insert(0, [date])
            if query != "daily":
                levels.append(MINUTES[:values.shape[1]])
            index = pd.MultiIndex.from_product(levels, names=names)
            frames.append(pd.DataFrame(values.reshape(-1, len(FIELDS)), index=index, columns=FIELDS))
        if frames:
            return pd.concat(frames) if len(frames) > 1 else frames[0]
        index = pd.MultiIndex.from_arrays([[] for _ in names], names=names)
        return pd.DataFrame(np.empty((0, len(FIELDS))), index=index, columns=FIELDS)
