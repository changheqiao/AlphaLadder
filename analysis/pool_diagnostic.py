"""Fixed greedy forward selection using development CV. The set always holds at least one factor."""
from qrbase.cv import factor_correlation

# Protocol v3 team selection: every factor the team got accepted is a candidate, not only the
# agents' nominations. Near-copies are dropped first, and the pool is capped so that the greedy
# step stays affordable. Nominated factors always enter; the rest fill by single-factor CV.
POOL_CAP = 48
POOL_MAX_CORR = 0.9


def select_pool(evaluator, sources, *, evaluate_many=None):
    """Greedy forward selection. `evaluate_many` scores several sets at once (worker processes);
    without it, sets are scored one by one. Both give the same result."""
    if evaluate_many is None:
        def evaluate_many(sets):
            return [evaluator.evaluate(list(items)) for items in sets]
    remaining = sorted(sources)
    chosen = []
    best = float("-inf")
    while remaining and len(chosen) < 32:
        scores = evaluate_many([[sources[i] for i in [*chosen, candidate]] for candidate in remaining])
        score, winner = max(((result["pnl_bps"], candidate) for result, candidate in zip(scores, remaining)),
                            key=lambda pair: pair[0])
        if score <= best:
            break
        chosen.append(winner)
        remaining.remove(winner)
        best = score
    return chosen


def team_pool(evaluator, library, sources, nominated, *, cap=POOL_CAP, max_corr=POOL_MAX_CORR):
    """Candidates for the team's final set, drawn from all accepted factors.

    `library` maps factor ID to its entry (with the single-factor CV `pnl_bps`), `sources` maps ID
    to code, and `nominated` holds the IDs any agent nominated. Nominated factors come first, best
    first, then the others by single-factor CV. Any candidate with |corr| above `max_corr` to one
    already in is skipped, nominated or not, so that large teams' nominations do not fill the cap
    with near-copies. The record says whether the cap was binding and how much it cut.
    """
    order = sorted(library, key=lambda key: (key not in nominated, -library[key]["pnl_bps"], key))
    values, chosen, skipped, cut, nominated_cut = {}, [], 0, 0, 0

    def series(key):
        if key not in values:
            values[key] = evaluator.values(sources[key])
        return values[key]

    for key in order:
        # Only the chosen factors' values stay in memory; a skipped candidate's are dropped.
        candidate = evaluator.values(sources[key])
        if any(abs(factor_correlation(candidate, series(other))) > max_corr for other in chosen):
            skipped += 1
            continue
        if len(chosen) >= cap:
            cut += 1
            nominated_cut += key in nominated
            continue
        values[key] = candidate
        chosen.append(key)
    record = {"accepted": len(library), "nominated": len(set(nominated) & set(library)),
              "near_copies_skipped": skipped, "pool": len(chosen), "cap": cap, "max_corr": max_corr,
              "cap_binding": cut > 0, "distinct_cut_by_cap": cut, "nominated_cut_by_cap": nominated_cut,
              "factor_ids": chosen}
    return chosen, record
