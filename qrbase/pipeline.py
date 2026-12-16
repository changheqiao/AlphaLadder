"""The shared data → factors → split → train → evaluate path."""
from dataclasses import dataclass
from datetime import date
import inspect
import json
import os
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd

from qrbase.artifacts import digest
from qrbase.data import Market, Store
from qrbase.dayview import DayView
from qrbase.model import FixedModel
from qrbase.portfolio import score_day, summarize
from qrbase.runner import Runner, factor_id


@dataclass(frozen=True)
class Data:
    market: Market
    rows: tuple

    @property
    def days(self):
        return tuple(self.market.dates[row] for row in self.rows)

    @property
    def tickers(self):
        return self.market.sids

    @property
    def target(self):
        return self.market.target[list(self.rows)]

    @property
    def id(self):
        return digest([self.market.id, self.rows])

    def dayview(self, day):
        """Build the same date-scoped view for a trusted notebook preview."""
        row = self.rows[self.days.index(day)]
        return DayView(self.market.cross_section(row), lambda query, lookback:
                       self.market.bars_for(query, row, lookback))


def from_market(market, start=None, end=None):
    for value in (start, end):
        if value is not None and date.fromisoformat(value).isoformat() != value:
            raise ValueError("Data bounds must be ISO dates")
    rows = tuple(
        row for row in market.scoring_rows
        if (start is None or market.dates[row] >= start) and (end is None or market.dates[row] <= end)
    )
    if not rows:
        raise ValueError("Data selection contains no full sessions")
    return Data(market, rows)


def load_data(store, start=None, end=None, *, root=None, development=None, verify=False):
    """Load a development view, or append the scorer's sealed store with its legal history."""
    if store == "dev":
        path = root or os.environ.get("QR_DEV_STORE")
        if not path:
            raise ValueError("Set QR_DEV_STORE or pass the development root")
        market = Market(Store(path, verify=verify, allowed_splits={"development", "fixture"}))
    elif store == "oos":
        if root is None or development is None or len(development.market.stores) != 1:
            raise ValueError("Sealed scoring requires an explicit OOS root and the development history")
        dev_store = development.market.stores[0]
        if dev_store.split != "development":
            raise ValueError("Only the project development store can precede OOS")
        market = Market(dev_store, Store(root, verify=verify, allowed_splits={"oos"}))
        start = start or market.stores[-1].dates[0]
    else:
        raise ValueError("Store must be 'dev' or 'oos'")
    return from_market(market, start, end)


@dataclass(frozen=True)
class Factor:
    name: str
    source: str

    @property
    def id(self):
        return factor_id(self.source)


@dataclass(frozen=True)
class FactorSet:
    specs: tuple[Factor, ...]
    strategy: str = "regression"


def _notebook_factor(function):
    source = dedent(inspect.getsource(function))
    if function.__name__ != "factor":
        source += f"\n\ndef factor(day):\n    return {function.__name__}(day)\n"
    return Factor(function.__name__, source)


def factors(*, baseline=None, library=None, ids=None, extra=()):
    """Combine baseline, frozen library and notebook submissions as inert source text."""
    from baselines.factors import MOMENTUM, REVERSAL, TEN_FACTORS

    extra = tuple(extra)
    choices = {
        None: {}, "zero": {}, "ten_factors": TEN_FACTORS,
        "momentum": {"momentum": MOMENTUM}, "reversal": {"reversal": REVERSAL},
    }
    if baseline not in choices:
        raise ValueError("Unknown baseline")
    specs = [Factor(name, source) for name, source in choices[baseline].items()]
    if library is not None:
        library = Path(library)
        entries = json.loads((library / "library.json").read_text())
        if ids == "final_set":
            ids = json.loads((library / "final_set.json").read_text())["factor_ids"]
        if ids is None:
            ids = sorted(entries)
        if isinstance(ids, str) or set(ids) - set(entries):
            raise ValueError("Unknown library factor IDs")
        for key in ids:
            source = (library / "factors" / f"{key}.py").read_text()
            if factor_id(source) != key:
                raise ValueError(f"Factor code does not match submission {key}")
            specs.append(Factor(entries[key]["name"], source))
    elif ids is not None:
        raise ValueError("Factor IDs require a trial library")
    for item in extra:
        if isinstance(item, Factor):
            specs.append(item)
        elif isinstance(item, str):
            specs.append(Factor(factor_id(item), item))
        else:
            specs.append(_notebook_factor(item))
    unique = {}
    for item in specs:
        unique.setdefault(item.id, item)
    strategy = "direct" if baseline in {"momentum", "reversal"} and library is None and not extra else "regression"
    return FactorSet(tuple(unique[key] for key in sorted(unique)), strategy)


@dataclass(frozen=True)
class Features:
    data: Data
    values: np.ndarray
    factors: FactorSet

    @property
    def ids(self):
        return tuple(spec.id for spec in self.factors.specs)

    def table(self):
        index = pd.MultiIndex.from_product([self.data.days, self.data.tickers], names=["day", "ticker"])
        return pd.DataFrame(self.values.reshape(len(index), len(self.ids)), index=index, columns=self.ids)

    def select(self, selection):
        columns = [self.ids.index(item.id) for item in selection.specs]
        return Features(self.data, self.values[..., columns], selection)


def compute(factor_set, data, *, cache=None, timeout=10, worker_command=None, recheck_from=None):
    """Compute a date × ticker × factor cube, exposed as a (day, ticker) table."""
    location = Path(cache or os.environ.get("QR_CACHE", "runs/cache"))
    runner = Runner(data.market, location / "factors", timeout=timeout, worker_command=worker_command)
    begin = tuple(row for row in data.rows if recheck_from is None or data.market.dates[row] < recheck_from)
    holdout = tuple(row for row in data.rows if recheck_from is not None and data.market.dates[row] >= recheck_from)
    panels = []
    for spec in factor_set.specs:
        blocks = []
        if begin:
            blocks.append(runner.run(spec.source, rows=begin))
        if holdout:
            blocks.append(runner.run(spec.source, rows=holdout, cached=False))
        panels.append(np.concatenate(blocks, axis=0) if len(blocks) > 1 else blocks[0])
    values = (
        np.stack(panels, axis=-1) if panels else np.empty((len(data.rows), len(data.tickers), 0))
    )
    return Features(data, values, factor_set)


@dataclass(frozen=True)
class Split:
    train: tuple[int, ...]
    test: tuple[int, ...]


def split(days, *, train_end=None, test_start=None, folds=None, windows=None, validation_months=3):
    """Build a single holdout or ordered expanding time-series windows."""
    days = tuple(days)
    if not days or days != tuple(sorted(set(days))):
        raise ValueError("Days must be nonempty, unique and sorted")
    if sum(option is not None for option in (train_end, folds, windows)) != 1:
        raise ValueError("Provide one of train_end, folds or windows")
    if train_end is None and test_start is not None:
        raise ValueError("test_start belongs to a single holdout")

    def make(fit_end, start, end):
        if not all(date.fromisoformat(value).isoformat() == value for value in (fit_end, start, end)):
            raise ValueError("Split bounds must be ISO dates")
        if not (days[0] <= fit_end < start <= end <= days[-1]):
            raise ValueError("Train and test must be ordered and inside the data")
        fit = tuple(i for i, day in enumerate(days) if day <= fit_end)
        test = tuple(i for i, day in enumerate(days) if start <= day <= end)
        if not fit or not test:
            raise ValueError("Split needs both training and test sessions")
        return Split(fit, test)

    if train_end is not None:
        if test_start is None:
            test_start = next((day for day in days if day > train_end), days[-1])
        return make(train_end, test_start, days[-1])
    if windows is None:
        if type(folds) is not int or not 1 <= folds <= 20:
            raise ValueError("Choose between 1 and 20 expanding folds")
        if validation_months is None:
            midpoint = len(days) // 2
            if midpoint == 0 or len(days) - midpoint < folds:
                raise ValueError("Too few sessions for these folds")
            return tuple(
                Split(tuple(range(int(test[0]))), tuple(test.tolist()))
                for test in np.array_split(np.arange(midpoint, len(days)), folds)
            )
        end = pd.Timestamp(days[-1]) + pd.Timedelta(days=1)
        edges = [(end - pd.DateOffset(months=validation_months * left)).date().isoformat()
                 for left in range(folds, -1, -1)]
        windows = [
            {"train_end": (pd.Timestamp(left) - pd.Timedelta(days=1)).date().isoformat(),
             "valid_start": left, "valid_end": (pd.Timestamp(right) - pd.Timedelta(days=1)).date().isoformat()}
            for left, right in zip(edges, edges[1:])
        ]
    if not isinstance(windows, list) or not 1 <= len(windows) <= 20:
        raise ValueError("Provide 1–20 expanding windows")
    result, last = [], ""
    for item in windows:
        if not isinstance(item, dict) or set(item) != {"train_end", "valid_start", "valid_end"}:
            raise ValueError("A fold requires train_end, valid_start and valid_end")
        start, end = item["valid_start"], item["valid_end"]
        if not all(isinstance(value, str) for value in item.values()) or start <= last:
            raise ValueError("Validation windows must be ISO dates in non-overlapping order")
        result.append(make(item["train_end"], start, end))
        last = end
    return tuple(result)


@dataclass(frozen=True)
class Trained:
    factor_ids: tuple[str, ...]
    strategy: str
    fitted: object = None

    def importance(self):
        if self.fitted is None:
            return {}
        gain = self.fitted.booster_.feature_importance(importance_type="gain").tolist()
        total = sum(gain)
        return {key: value / total if total else 0 for key, value in zip(self.factor_ids, gain, strict=True)}


def train(X, y, partition, *, fixed_model=None):
    """Fit LightGBM on daily-demeaned labels, or select a fixed baseline prediction."""
    if y.shape != X.values.shape[:2] or not partition.train or not partition.test or (
        max(partition.train) >= min(partition.test)
    ):
        raise ValueError("Features and labels need aligned, chronological train/test rows")
    if X.factors.strategy == "direct":
        if len(X.ids) != 1:
            raise ValueError("A direct factor strategy needs exactly one column")
        return Trained(X.ids, "direct")
    if not X.ids:
        return Trained(X.ids, "zero")
    rows = list(partition.train)
    model = (fixed_model or FixedModel()).fit(X.values[rows], y[rows])
    return Trained(X.ids, "regression", model)


@dataclass(frozen=True)
class Report:
    daily: list

    def as_dict(self):
        return {"daily": self.daily, **summarize(self.daily)}

    def table(self):
        return pd.DataFrame(self.daily).set_index("date")

    def plot(self):
        from matplotlib import pyplot as plt

        daily = self.table()
        series = daily.set_axis(pd.to_datetime(daily.index))
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
        series[["ic", "rank_ic"]].apply(pd.to_numeric, errors="coerce").rolling(20, min_periods=5).mean().rename(
            columns={"ic": "IC", "rank_ic": "Rank IC"}
        ).plot(ax=axes[0], title="Daily information coefficient (20-day mean)")
        series["pnl_bps"].cumsum().plot(ax=axes[1], title="Cumulative PnL, before costs", ylabel="bps")
        series[["small_pnl_bps", "large_pnl_bps"]].apply(pd.to_numeric, errors="coerce").cumsum().rename(
            columns={"small_pnl_bps": "Small-cap half", "large_pnl_bps": "Large-cap half"}
        ).plot(ax=axes[2], title="Cumulative PnL by size half", ylabel="bps")
        return fig


def evaluate(model, X, data, days):
    """Score the requested days with the shared dollar-neutral portfolio, before costs."""
    if X.data.id != data.id or model.factor_ids != X.ids:
        raise ValueError("Model, features and market data are not aligned")
    positions = list(days)
    if not positions or positions != sorted(set(positions)) or positions[0] < 0 or positions[-1] >= len(data.rows):
        raise ValueError("Evaluation days must be unique, ordered rows in the data")
    rows = [data.rows[position] for position in positions]
    if model.strategy == "regression":
        predictions = FixedModel.predict(model.fitted, X.values[positions])
    elif model.strategy == "direct":
        predictions = X.values[positions, :, 0]
    else:
        predictions = np.zeros((len(rows), len(data.tickers)))
    daily = [
        {"date": data.market.dates[row], **score_day(p, data.market.target[row], data.market.size[row])}
        for row, p in zip(rows, predictions, strict=True)
    ]
    return Report(daily)
