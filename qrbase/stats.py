"""Paired day resampling for the pre-registered comparisons."""
from statistics import NormalDist

import numpy as np


def mean_ci(daily, *, seed=0, samples=10_000):
    values = np.asarray(daily, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("A confidence interval requires complete daily scores")
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(samples, len(values))).mean(axis=1)
    return {"mean": float(values.mean()), "low": float(np.quantile(boot, 0.025)),
            "high": float(np.quantile(boot, 0.975))}


def paired_difference(left, right, **options):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape:
        raise ValueError("Paired scores must cover the same sessions")
    difference = left - right
    result = mean_ci(difference, **options)
    rng = np.random.default_rng(options.get("seed", 0))
    samples = options.get("samples", 10_000)
    signs = rng.choice([-1, 1], size=(samples, len(difference)))
    distances = np.abs((signs * difference).mean(axis=1))
    p = (np.count_nonzero(distances >= abs(difference.mean())) + 1) / (samples + 1)
    return {**result, "p_value": float(p)}


def two_stage_bootstrap(replicates, *, seed=0, samples=10_000):
    values = np.asarray(replicates, dtype=float)
    n, days = values.shape
    rng = np.random.default_rng(seed)
    boot = np.empty(samples)
    for index in range(samples):
        columns = rng.integers(days, size=days)
        rows = rng.integers(n, size=n)
        boot[index] = values[np.ix_(rows, columns)].mean()
    return [float(np.quantile(boot, q)) for q in (0.025, 0.975)]


def minimum_detectable_effect(differences, *, alpha=0.05, power=0.8):
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("MDE requires at least two paired sessions")
    z = NormalDist()
    return float(
        (z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)) * values.std(ddof=1) / np.sqrt(len(values))
    )
