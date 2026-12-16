"""Read-only access to the project minute stores and their scoring labels."""
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qrbase.artifacts import digest, file_hash, write_json

FIELDS = ("open", "high", "low", "close", "volume")
MINUTES = tuple(f"{minute // 60:02}:{minute % 60:02}" for minute in range(570, 960))
CUTOFF = MINUTES.index("14:59") + 1
DEV_FIRST, DEV_LAST = "2025-01-02", "2026-07-31"
OOS_FIRST, OOS_LAST, OOS_DAYS = "2026-08-03", "2026-10-30", 64
ARRAYS = ("bars", "member", "sector", "shares", "target")
NATIVE_FILES = (
    "bars.npy", "member.npy", "sector.npy", "shares.npy", "target.npy", "daily.npy",
    "price_1500.npy", "price_1500_lag.npy", "meta.json", "days.csv", "tickers.csv", "symbols.csv",
)


def seal_store(root, *, split, dates, tickers):
    root = Path(root)
    metadata = {
        "version": 1, "split": split, "dates": list(dates), "tickers": list(tickers),
        "checksums": {f"{name}.npy": file_hash(root / f"{name}.npy") for name in ARRAYS},
    }
    write_json(root / "store.json", metadata)


class Store:
    def __init__(self, root, *, verify=False, allowed_splits=None):
        self.root = Path(root).resolve()
        if not (self.root / "meta.json").exists() and (self.root / "dev" / "meta.json").exists():
            self.root = self.root / "dev"
        if (self.root / "meta.json").exists():
            self._load_native(allowed_splits)
        else:
            self._load_fixture(allowed_splits)
        if not self.dates or tuple(sorted(set(self.dates))) != self.dates:
            raise ValueError("Store dates must be nonempty, unique and sorted")
        if any(date.fromisoformat(day).isoformat() != day for day in self.dates):
            raise ValueError("Store dates must be ISO dates")
        if not self.sids or any(not sid for sid in self.sids) or len(set(self.sids)) != len(self.sids):
            raise ValueError("Store security IDs must be nonempty and unique")
        if self.split == "development" and not DEV_FIRST <= self.dates[0] <= self.dates[-1] <= DEV_LAST:
            raise ValueError("Development store dates fall outside the frozen period")
        if self.split == "oos" and (self.dates[0], self.dates[-1], len(self.dates)) != (
            OOS_FIRST, OOS_LAST, OOS_DAYS
        ):
            raise ValueError("OOS store must cover the 64 frozen sessions")
        shape = (len(self.dates), len(self.sids))
        if self.bars.shape != (*shape, len(MINUTES), len(FIELDS)) or self.bars.dtype.kind != "f":
            raise ValueError("Invalid bars axes for (date, security, minute, OHLCV)")
        for name, kind in (("member", "b"), ("sector", "U"), ("shares", "f"), ("target", "f")):
            array = getattr(self, name)
            if array.shape != shape or array.dtype.kind != kind:
                raise ValueError(f"Invalid dimensions or dtype for {name}")
        if verify:
            self.verify()

    def _array(self, name):
        return np.load(self.root / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    def _load_fixture(self, allowed):
        meta = json.loads((self.root / "store.json").read_text())
        self.split, self.dates, self.sids = meta["split"], tuple(meta["dates"]), tuple(meta["tickers"])
        if meta["version"] != 1 or self.split != "fixture" or set(meta["checksums"]) != {
            f"{name}.npy" for name in ARRAYS
        }:
            raise ValueError("Unknown fixture format")
        if allowed is not None and self.split not in allowed:
            raise ValueError("This loader does not accept the store's split")
        self.checksums = meta["checksums"]
        self.id = digest(meta)
        for name in ARRAYS:
            setattr(self, name, self._array(name))
        self.names = np.broadcast_to(self.sids, self.member.shape)
        self.early_close = np.zeros(len(self.dates), dtype=bool)
        self.price = self.bars[:, :, CUTOFF - 1, 3]
        self.daily = None

    def _load_native(self, allowed):
        meta = json.loads((self.root / "meta.json").read_text())
        self.split = {"dev": "development", "oos": "oos"}[meta["store"]]
        if allowed is not None and self.split not in allowed:
            raise ValueError("This loader does not accept the store's split")
        if tuple(meta["minutes"]) != MINUTES:
            raise ValueError("Native store minute axis does not match New York session minutes")
        days = pd.read_csv(self.root / "days.csv", dtype={"day": str})
        tickers = pd.read_csv(self.root / "tickers.csv", dtype=str, keep_default_na=False)
        tickers = tickers.assign(col=tickers["col"].astype(int)).sort_values("col")
        if tickers["col"].tolist() != list(range(len(tickers))):
            raise ValueError("Native security columns must be contiguous")
        self.dates, self.sids = tuple(days["day"]), tuple(tickers["sid"])
        if (len(self.dates), len(self.sids)) != (meta["n_days"], meta["n_securities"]):
            raise ValueError("Native store index sizes do not match meta.json")
        self.early_close = days["early_close"].to_numpy(dtype=bool)
        symbols = pd.read_csv(self.root / "symbols.csv", dtype={"ticker": str}, keep_default_na=False)
        self.names = np.broadcast_to(np.array(self.sids, dtype=object), (len(days), len(tickers))).copy()
        dates = np.asarray(self.dates)
        for item in symbols.itertuples(index=False):
            self.names[(dates >= item.first_day) & (dates <= item.last_day), item.col] = item.ticker
        all_sums = {}
        for line in (self.root / "SHA256SUMS").read_text().splitlines():
            checksum, name = line.split(maxsplit=1)
            all_sums[Path(name.lstrip("*")).name] = checksum
        self.checksums = {name: all_sums[name] for name in NATIVE_FILES}
        self.id = digest(self.checksums)
        index = [meta["bar_fields"].index(field) for field in FIELDS]
        daily_index = [meta["daily_fields"].index(field) for field in FIELDS]
        if index != list(range(len(FIELDS))) or daily_index != index:
            raise ValueError("Native OHLCV fields are expected first, in open/high/low/close/volume order")
        self.bars = self._array("bars")[..., :len(FIELDS)]
        self.daily = self._array("daily")[..., :len(FIELDS)]
        self.member = self._array("member")
        self.shares = self._array("shares")
        self.price = self._array("price_1500")
        # The source store falls back to a stale minute when 14:59 is missing. The experiment
        # scores the 14:59 bar exactly. Membership remains independent of the closing return.
        fresh = self._array("price_1500_lag") == 0
        self.target = np.where(fresh, self._array("target"), np.nan)
        codes = self._array("sector")
        names = np.array([meta["sectors"][code] if code >= 0 else "" for code in codes], dtype=str)
        self.sector = np.broadcast_to(names, self.member.shape)

    def check_clock(self):
        """The 15:00 price used by the target must be the close of the 14:59 bar. This anchors
        the cutoff in the data itself, independently of the CUTOFF constant used by DayView."""
        if not (self.root / "price_1500_lag.npy").exists():
            return {"compared": 0, "mismatches": 0}
        fresh = self._array("price_1500_lag") == 0
        bar = np.asarray(self._array("bars")[:, :, MINUTES.index("14:59"), 3], dtype=float)
        price = np.asarray(self.price, dtype=float)
        both = fresh & np.isfinite(bar) & np.isfinite(price)
        bad = both & ~np.isclose(bar, price, rtol=1e-6, atol=0)
        return {"compared": int(both.sum()), "mismatches": int(bad.sum())}

    def verify(self):
        for name, expected in self.checksums.items():
            if file_hash(self.root / name) != expected:
                raise ValueError(f"Checksum mismatch for {name}")


class Market:
    """Combine ordered stores on a stable security axis without copying the minute arrays."""
    def __init__(self, *stores):
        if not stores or any(left.dates[-1] >= right.dates[0] for left, right in zip(stores, stores[1:])):
            raise ValueError("Market stores must be non-overlapping and ordered")
        self.stores = stores
        self.id = digest([store.id for store in stores])
        self.dates = tuple(day for store in stores for day in store.dates)
        self.sids = tuple(sorted({sid for store in stores for sid in store.sids}))
        self._rows = tuple((store, i) for store in stores for i in range(len(store.dates)))
        ticker_index = {sid: i for i, sid in enumerate(self.sids)}
        self._local = {store.id: {sid: i for i, sid in enumerate(store.sids)} for store in stores}
        shape = (len(self.dates), len(self.sids))
        self.member = np.zeros(shape, dtype=bool)
        self.target = np.full(shape, np.nan)
        self.size = np.full(shape, np.nan)
        self.early_close = np.array([store.early_close[i] for store, i in self._rows])
        for row, (store, i) in enumerate(self._rows):
            columns = [ticker_index[sid] for sid in store.sids]
            self.member[row, columns] = store.member[i]
            self.target[row, columns] = store.target[i]
            self.size[row, columns] = store.shares[i] * store.price[i]
        self.target[~self.member | self.early_close[:, None]] = np.nan
        self.scoring_rows = tuple(np.flatnonzero(~self.early_close).tolist())

    def security_ids(self, row):
        store, i = self._rows[row]
        return tuple(sid for sid, active in zip(store.sids, store.member[i]) if active)

    def cross_section(self, row):
        store, i = self._rows[row]
        columns = np.flatnonzero(store.member[i])
        tickers = store.names[i, columns].tolist()
        if len(tickers) != len(set(tickers)):
            raise ValueError(f"Ambiguous point-in-time ticker on {self.dates[row]}")
        return {
            "date": self.dates[row], "tickers": tickers,
            "sector": store.sector[i, columns].tolist(),
            "shares": [float(x) if np.isfinite(x) else None for x in store.shares[i, columns]],
        }

    def _window(self, query, row, lookback):
        if query == "today":
            return range(row, row + 1), CUTOFF
        if query not in {"minutes", "daily"}:
            raise ValueError("Unknown DayView request")
        if type(lookback) is not int or lookback < 1:
            raise ValueError("Lookback must be a positive number of trading days")
        return range(max(0, row - lookback), row), len(MINUTES)

    def bars_for(self, query, row, lookback=0, *, perturb=False):
        rows, cutoff = self._window(query, row, lookback)
        security = self.security_ids(row)
        tickers = self.cross_section(row)["tickers"]
        for index in rows:
            store, i = self._rows[index]
            cut = cutoff if index == row else len(MINUTES)
            local = self._local[store.id]
            selected = [(local[sid], ticker) for sid, ticker in zip(security, tickers) if sid in local]
            if not selected:
                continue
            columns, names = zip(*selected)
            if query == "daily" and store.daily is not None and index < row:
                bars = store.daily[i, list(columns)]
            else:
                bars = store.bars[i, list(columns), :cut]
                if perturb and (index > row or (index == row and cut > CUTOFF)):
                    bars[:, CUTOFF if index == row else 0:] = -123456.0
                if query == "daily":
                    bars = daily_ohlcv(bars)
            yield self.dates[index], names, bars


def daily_ohlcv(bars):
    opened, high, low, close, volume = np.moveaxis(bars, -1, 0)
    valid_open, valid_close = np.isfinite(opened), np.isfinite(close)
    rows = np.arange(len(bars))
    last_close = close.shape[1] - 1 - valid_close[:, ::-1].argmax(axis=1)
    highs = np.max(np.where(np.isfinite(high), high, -np.inf), axis=1)
    lows = np.min(np.where(np.isfinite(low), low, np.inf), axis=1)
    return np.column_stack((
        opened[rows, valid_open.argmax(axis=1)],
        np.where(np.isfinite(highs), highs, np.nan),
        np.where(np.isfinite(lows), lows, np.nan),
        close[rows, last_close],
        np.nansum(volume, axis=1),
    ))
