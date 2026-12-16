"""Expanding-window CV calls the same five-step pipeline as the final scorer."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from qrbase import pipeline
from qrbase.artifacts import digest, write_json
from qrbase.portfolio import score_day, summarize
from qrbase.runner import SCHEMA


def folds_for(data, spec=None):
    if spec is not None:
        return pipeline.split(data.days, windows=spec)
    if data.market.stores[0].split == "fixture":
        return pipeline.split(data.days, folds=2, validation_months=None)
    return pipeline.split(data.days, folds=5)


def cv(X, data, model, windows):
    daily, scores = [], []
    for window in windows:
        fitted = pipeline.train(X, data.target, window, fixed_model=model)
        report = pipeline.evaluate(fitted, X, data, window.test).as_dict()
        pnl = report.pop("daily")
        daily.extend(pnl)
        scores.append({
            "train_end": data.days[window.train[-1]], "valid_start": pnl[0]["date"],
            "valid_end": pnl[-1]["date"], **report,
        })
    return {"folds": scores, "daily": daily, **summarize(daily)}


def _mean_se(values):
    values = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(values) < 2:
        return None, None, None
    mean, se = float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))
    return mean, se, (mean / se if se else None)


def quick_summary(daily, fold_of):
    """Screening statistics of one factor's own daily scores, with no model in between."""
    result = {"days": len(daily)}
    for field, label in (("ic", "ic"), ("rank_ic", "rank_ic"), ("pnl_bps", "direct_pnl_bps")):
        mean, se, t = _mean_se([day[field] for day in daily])
        result.update({label: mean, f"{label}_se": se, f"{label}_t": t})
    result["coverage"] = float(np.mean([day["coverage"] for day in daily])) if daily else 0.0
    folds = {}
    for day in daily:
        fold = fold_of.get(day["date"])
        if fold is not None:
            folds.setdefault(fold, []).append(day)
    result["folds"] = []
    for fold in sorted(folds):
        group = folds[fold]
        rank_ic, _, _ = _mean_se([day["rank_ic"] for day in group])
        pnl, _, _ = _mean_se([day["pnl_bps"] for day in group])
        result["folds"].append({"valid_start": group[0]["date"], "valid_end": group[-1]["date"],
                                "days": len(group), "rank_ic": rank_ic, "direct_pnl_bps": pnl})
    signs = [np.sign(fold["rank_ic"]) for fold in result["folds"] if fold["rank_ic"] is not None]
    overall = np.sign(result["rank_ic"] or 0)
    result["folds_agreeing_with_overall_sign"] = f"{sum(sign == overall for sign in signs)}/{len(signs)}"
    result["reading"] = ("No model is involved: direct PnL trades the factor as given. LightGBM can use a "
                         "factor with either sign, so a steady negative rank IC is as useful as a positive one. "
                         "With few days the standard errors are wide; screen, do not conclude.")
    return result


def deflated(score, attempts):
    return score["pnl_bps"] - score["se_bps"] * math.sqrt(2 * math.log(max(1, attempts)))


class Evaluator:
    def __init__(self, data, model, cache, *, timeout=10, worker_command=None):
        self.data, self.model, self.cache = data, model, Path(cache)
        self.market, self.timeout = data.market, timeout
        self.worker_command = worker_command

    def values(self, source):
        X = pipeline.compute(pipeline.factors(extra=[source]), self.data, cache=self.cache, timeout=self.timeout,
                             worker_command=self.worker_command)
        return X.values[..., 0]

    def quick(self, source, days=None):
        """Screen one factor on all development days, or on `days` evenly spaced ones.

        On all days the factor values are cached, so a later qr-submit of the same code skips
        computing them again. Returns the summary, the values and their day positions.
        """
        rows = self.data.rows
        if days is None or days >= len(rows):
            positions = tuple(range(len(rows)))
        else:
            positions = tuple(sorted(set(np.linspace(0, len(rows) - 1, days).round().astype(int).tolist())))
        data = pipeline.Data(self.market, tuple(rows[i] for i in positions))
        X = pipeline.compute(pipeline.factors(extra=[source]), data, cache=self.cache, timeout=self.timeout,
                             worker_command=self.worker_command)
        values = X.values[..., 0]
        daily = []
        for i, row in enumerate(data.rows):
            target = self.market.target[row]
            eligible = np.isfinite(target)
            day = {"date": self.market.dates[row], **score_day(values[i], target, self.market.size[row])}
            day["coverage"] = float(np.isfinite(values[i][eligible]).mean()) if eligible.any() else 0.0
            daily.append(day)
        fold_of = {}
        for number, window in enumerate(folds_for(self.data)):
            for position in window.test:
                fold_of[self.data.days[position]] = number
        return {"summary": quick_summary(daily, fold_of), "values": values, "positions": positions}

    def evaluate(self, sources, fold_spec=None):
        selection = pipeline.factors(extra=list(sources))
        if len(selection.specs) > 32:
            raise ValueError("A factor set can contain at most 32 factors")
        return self.score_factors(selection, fold_spec)

    def score_factors(self, selection, fold_spec=None):
        windows = folds_for(self.data, fold_spec)
        key = digest([
            self.data.id, self.model.id, selection.strategy,
            [item.id for item in selection.specs], [(fold.train, fold.test) for fold in windows],
            "pipeline-cv-v2-pnl-before-costs", SCHEMA, np.__version__, pd.__version__,
        ])
        path = self.cache / "cv" / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        X = pipeline.compute(selection, self.data, cache=self.cache, timeout=self.timeout,
                             worker_command=self.worker_command)
        result = cv(X, self.data, self.model, windows)
        write_json(path, result)
        return result


def factor_correlation(left, right):
    """Pooled correlation of cross-sectionally demeaned factor values."""
    valid = np.isfinite(left) & np.isfinite(right)
    count = valid.sum(axis=1, keepdims=True)
    normalized = []
    for values in (left, right):
        total = np.where(valid, values, 0).sum(axis=1, keepdims=True)
        centered = np.where(valid, values - total / np.maximum(count, 1), 0)
        normalized.append(centered.ravel())
    a, b = normalized
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / denom, -1, 1)) if denom else 0.0
