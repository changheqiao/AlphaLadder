"""Deterministic full-session fixture, including changing membership and missing features."""
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from qrbase.data import CUTOFF, MINUTES, seal_store


def create_fixture(root, *, days=12, tickers=30, seed=17):
    root = Path(root)
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    sessions = []
    day = date(2025, 1, 2)
    while len(sessions) < days:
        if day.weekday() < 5:
            sessions.append(day.isoformat())
        day += timedelta(days=1)
    signal = rng.uniform(-0.015, 0.015, (days, tickers))
    start = rng.uniform(40, 120, (days, tickers))
    before = np.linspace(0, 1, CUTOFF)
    after = np.linspace(0, 1, len(MINUTES) - CUTOFF + 1)[1:]
    returns = np.concatenate((signal[..., None] * before,
                              signal[..., None] * (1 + 0.8 * after)), axis=2)
    close = start[..., None] * (1 + returns)
    opened = np.concatenate((start[..., None], close[:, :, :-1]), axis=2)
    bars = np.stack((opened, np.maximum(opened, close), np.minimum(opened, close),
                     close, rng.integers(50, 500, close.shape)), axis=-1).astype(np.float32)
    member = np.ones((days, tickers), dtype=bool)
    member[::2, 0] = False
    arrays = {
        "bars": bars, "member": member,
        "sector": np.broadcast_to([f"sector-{i % 3}" for i in range(tickers)], member.shape),
        "shares": np.broadcast_to(np.linspace(1e6, 2e6, tickers), member.shape),
        "target": bars[:, :, -1, 3].astype(float) / bars[:, :, CUTOFF - 1, 3] - 1,
    }
    for name, value in arrays.items():
        np.save(root / f"{name}.npy", value, allow_pickle=False)
    seal_store(root, split="fixture", dates=sessions, tickers=[f"T{i:04}" for i in range(tickers)])
    return root
