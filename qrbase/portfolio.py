"""One portfolio convention for CV, baselines and sealed scoring. Scores are before costs."""
import numpy as np


def weights(prediction):
    prediction = np.asarray(prediction, dtype=float)
    result = np.zeros_like(prediction)
    valid = np.isfinite(prediction)
    if valid.any():
        centered = prediction[valid] - prediction[valid].mean()
        gross = np.abs(centered).sum()
        if gross:
            result[valid] = centered / gross
    return result


def ic(prediction, target):
    keep = np.isfinite(prediction) & np.isfinite(target)
    p, t = prediction[keep], target[keep]
    if len(p) < 2 or np.ptp(p) == 0 or np.ptp(t) == 0:
        return None
    return float(np.corrcoef(p, t)[0, 1])


def rank_ic(prediction, target):
    keep = np.isfinite(prediction) & np.isfinite(target)
    if keep.sum() < 2:
        return None
    ranks = [np.argsort(np.argsort(values[keep], kind="stable"), kind="stable").astype(float)
             for values in (np.asarray(prediction, float), np.asarray(target, float))]
    return ic(*ranks)


def score_day(prediction, target, size=None):
    """One session of the fixed portfolio, before costs (PROBLEM.md, revision 2026-11-25)."""
    prediction, target = np.asarray(prediction, dtype=float), np.asarray(target, dtype=float)
    eligible = np.isfinite(target)
    p, r = prediction[eligible], target[eligible]
    w = weights(p)
    score = {
        "pnl_bps": float(w @ r * 10_000),
        "ic": ic(p, r),
        "rank_ic": rank_ic(p, r),
        "scored": int(eligible.sum()),
        "gross": float(np.abs(w).sum()),
    }
    if size is not None:
        cap = np.asarray(size)[eligible]
        indices = np.flatnonzero(np.isfinite(cap) & (cap > 0))
        ranked = indices[np.argsort(cap[indices], kind="stable")]
        small, large = np.array_split(ranked, 2)
        for label, group in (("small", small), ("large", large)):
            score[f"{label}_pnl_bps"] = float(weights(p[group]) @ r[group] * 10_000) if len(group) else None
    return score


def summarize(daily):
    if not daily:
        raise ValueError("A score needs at least one session")
    result = {}
    for field in ("pnl_bps", "ic", "rank_ic", "small_pnl_bps", "large_pnl_bps"):
        values = [day[field] for day in daily if day.get(field) is not None]
        result[field] = float(np.mean(values)) if values else None
    pnl = np.array([day["pnl_bps"] for day in daily])
    std = float(pnl.std(ddof=1)) if len(pnl) > 1 else 0.0
    result["se_bps"] = std / np.sqrt(len(pnl))
    result["t_stat"] = float(pnl.mean() / result["se_bps"]) if result["se_bps"] else None
    result["sharpe"] = float(pnl.mean() / std * np.sqrt(252)) if std else None
    # Opening at 15:00 and closing at the close trades twice the gross each day.
    result["breakeven_cost_bps_per_side"] = float(pnl.mean() / 2)
    result["days"] = len(daily)
    return result
