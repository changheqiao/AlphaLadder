"""Small stores in the native format with the real store's awkward cases: minutes without a trade, a stock halted
all day, an early close, a renamed ticker, a stock that joins late and a stock without a sector."""
from datetime import date, timedelta

import numpy as np

from qrbase.artifacts import file_hash, write_json
from qrbase.data import CUTOFF, FIELDS, MINUTES, NATIVE_FILES, OOS_FIRST, OOS_LAST


def weekdays(first, last):
    day, end, days = date.fromisoformat(first), date.fromisoformat(last), []
    while day <= end:
        if day.weekday() < 5:
            days.append(day.isoformat())
        day += timedelta(days=1)
    return days


def development_dates(count=80):
    """`count` sessions spread from the first to the last development day, both included."""
    days = weekdays("2025-01-02", "2026-07-31")
    return [days[i] for i in np.linspace(0, len(days) - 1, count).round().astype(int)]


def sealed_dates():
    """The 64 sealed sessions: every weekday but Labor Day."""
    days = [day for day in weekdays(OOS_FIRST, OOS_LAST) if day != "2026-09-07"]
    assert len(days) == 64
    return days


def create_native(root, *, dates=None, sids=None, kind="dev", seed=5, early=3, strength=0.8):
    """Returns (store folder, bars, daily): the raw arrays, for checks that do not go through the code under test.

    A stock's move to 14:59 carries on after it (times `strength`), so factors have something to find."""
    dates = dates or weekdays("2025-01-02", "2025-02-05")
    sids = sids or [f"T{i:04}" for i in range(24)]
    days, tickers = len(dates), len(sids)
    store = root / kind
    store.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    signal, start = rng.uniform(-0.015, 0.015, (days, tickers)), rng.uniform(40, 120, (days, tickers))
    path = np.concatenate((np.linspace(0, 1, CUTOFF), 1 + strength * np.linspace(0, 1, len(MINUTES) - CUTOFF + 1)[1:]))
    close = start[..., None] * (1 + signal[..., None] * path)
    close *= 1 + rng.normal(0, 0.0005, close.shape)
    opened = np.concatenate((start[..., None], close[:, :, :-1]), axis=2)
    bars = np.stack((opened, np.maximum(opened, close), np.minimum(opened, close), close,
                     rng.integers(50, 500, close.shape)), axis=-1).astype(np.float32)
    quiet = rng.random(bars.shape[:3]) < 0.01
    quiet[:, :, CUTOFF - 1] = False
    bars[quiet] = [np.nan] * 4 + [0]
    bars[7, 2] = [np.nan] * 4 + [0]                       # halted all day
    if early is not None:
        bars[early, :, 210:] = [np.nan] * 4 + [0]         # early close at 13:00
    member = np.ones(bars.shape[:2], dtype=bool)
    member[:10, 4] = False                                # joins on day 10
    daily = np.full((days, tickers, 5), np.nan, dtype=np.float32)
    for i in range(days):
        for j in range(tickers):
            day = bars[i, j]
            traded = np.isfinite(day[:, 3])
            if traded.any():
                daily[i, j] = [day[traded][0, 0], day[traded][:, 1].max(), day[traded][:, 2].min(),
                               day[traded][-1, 3], day[:, 4].sum()]
    price = bars[:, :, CUTOFF - 1, 3]
    extra = np.zeros((*bars.shape[:3], 2), dtype=np.float32)
    arrays = {
        "bars": np.concatenate([bars, extra], axis=-1), "daily": np.concatenate([daily, extra[:, :, 0]], axis=-1),
        "member": member, "sector": np.array([-1, *[j % 3 for j in range(1, tickers)]], dtype=np.int8),
        "shares": np.broadcast_to(np.linspace(1e6, 2e6, tickers), member.shape),
        "target": daily[:, :, 3].astype(float) / price - 1, "price_1500": price,
        "price_1500_lag": np.where(np.isfinite(price), 0, 1),
    }
    for name, values in arrays.items():
        np.save(store / f"{name}.npy", values, allow_pickle=False)
    fields = [*FIELDS, "vwap", "transactions"]
    write_json(store / "meta.json", {"store": kind, "minutes": MINUTES, "bar_fields": fields, "daily_fields": fields,
                                     "n_days": days, "n_securities": tickers, "sectors": ["A", "B", "C"]})
    (store / "days.csv").write_text("day,early_close\n" + "".join(
        f"{day},{i == early}\n" for i, day in enumerate(dates)))
    (store / "tickers.csv").write_text("col,sid\n" + "".join(f"{i},{sid}\n" for i, sid in enumerate(sids)))
    (store / "symbols.csv").write_text("col,ticker,first_day,last_day\n"
                                       f"1,OLD,{dates[0]},{dates[11]}\n1,NEW,{dates[12]},{dates[-1]}\n")
    (store / "SHA256SUMS").write_text("".join(f"{file_hash(store / name)}  {name}\n" for name in NATIVE_FILES))
    return store, bars.astype(float), daily.astype(float)
