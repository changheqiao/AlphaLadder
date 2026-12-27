"""Charged-token grants for ordered stages. No live session can draw on another's grant."""
from math import ceil

from orchestrator.scheduler import CONTINUE_MIN_TOKENS, MAX_TOKEN_SESSIONS

POLICIES = ("fixed", "rolling", "adaptive")
STALL_SESSIONS = 2
VERSION = "rolling-v2"


def split(total, weights):
    """Integer proportional split with a deterministic tie break."""
    if not weights:
        return {}
    denom = sum(weights.values())
    shares = {key: total * weight // denom for key, weight in weights.items()}
    order = sorted(weights, key=lambda key: (-(total * weights[key] % denom), key))
    for key in order[:total - sum(shares.values())]:
        shares[key] += 1
    return shares


class RollingPool:
    """Reserve future work, then weight the discretionary part by demand.

    A grant covers only the current stage. There is no running balance to drift out of
    sync with the meter. Every new decision starts from cumulative charged tokens.
    """
    def __init__(self, rules, priors, rounds, reserve, manager_min=50_000):
        if not rules.stages or rules.allocator or set(rules.managers) != set(rules.directors) or rules.advisors:
            raise ValueError("Rolling requires ordered worker stages and only directing managers")
        self.total = sum(priors.values())
        self.stages = {stage: rules.stage_seats(stage) for stage in rules.stages}
        self.reserve = ceil(reserve)
        self.floor = CONTINUE_MIN_TOKENS + self.reserve
        self.managers = {a: priors[a] // rounds for a in rules.managers}
        self.priors = {a: priors[a] for a in rules.workers}
        self.manager_floor = {a: max(target, manager_min + self.reserve)
                              for a, target in self.managers.items()}
        self.minimum_cycle = self.floor * len(self.priors) + sum(self.manager_floor.values())
        if self.minimum_cycle * rounds > self.total:
            raise ValueError(f"Rolling needs at least {self.minimum_cycle} charged tokens per full round")
        self.pressure = {stage: 1000 for stage in self.stages}
        self.history = {}

    def director_grants(self, remaining, future_rounds):
        """Lock response headroom separately from the working target. Never borrow worker
        floors or future cycles. A tight cycle shortens the target before the phase starts."""
        spare = remaining - (future_rounds + 1) * self.minimum_cycle
        if spare < 0:
            raise ValueError("Insufficient reserve for a full director phase")
        need = {a: target + self.reserve - self.manager_floor[a] for a, target in self.managers.items()}
        extra = split(min(spare, sum(need.values())), {a: n for a, n in need.items() if n > 0})
        hard = {a: floor + extra.get(a, 0) for a, floor in self.manager_floor.items()}
        return hard, {a: cap - self.reserve for a, cap in hard.items()}

    def grants(self, remaining, stage, inbox, future_rounds):
        """Current inbox keys are active seats only. Unknown future inboxes reserve every seat."""
        if not inbox:
            return {}
        weights = {s: self.pressure[s] * sum(self.priors[a] for a in seats)
                   for s, seats in self.stages.items()}
        downstream = list(self.stages)[list(self.stages).index(stage) + 1:]
        future_cost = (future_rounds * self.minimum_cycle +
                       self.floor * sum(len(self.stages[s]) for s in downstream))
        available = remaining - future_cost
        if available < self.floor * len(inbox):
            # A large in-flight response can eat into a later reserve. Never issue overlapping grants.
            return {}
        spare = available - self.floor * len(inbox)
        current = self.pressure[stage] * sum(self.priors[a] for a in inbox)
        later = future_rounds * sum(weights.values()) + sum(weights[s] for s in downstream)
        extra = spare * current // (current + later)
        portions = split(extra, {a: self.priors[a] * max(1, count) for a, count in inbox.items()})
        return {a: self.floor + share for a, share in portions.items()}

    def observe(self, stage, grants, charged, unfinished):
        """Only change the next round's forecast. A drained queue reduces its weight, a
        backlog at the token limit raises it. Empty steps release their entire grant."""
        granted = sum(grants.values())
        used = sum(charged.values())
        self.pressure[stage] = (1500 if unfinished else 500 + min(1000, 1000 * used // max(1, granted)))
        self.history[stage] = dict(granted=granted, charged=used, unfinished=unfinished)

    def extension_stop(self, remaining, sessions, produced):
        if not produced:
            return "no_new_scored_factor"
        if remaining < self.minimum_cycle:
            return "insufficient_for_full_round"
        if any(sessions[a] >= MAX_TOKEN_SESSIONS for a in self.priors):
            return "session_limit"
        return None
