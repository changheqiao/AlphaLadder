"""Charged-token envelopes for organizations with concurrent, non-staged workers."""
from math import ceil

from orchestrator.org.rolling import split
from orchestrator.scheduler import CONTINUE_MIN_TOKENS

VERSION = "adaptive-v1"
RUNTIME = "shared-v1"


class AdaptivePool:
    """Lock the maximum outstanding liability, bill actuals at barriers.

    Keep workers' balances separate across rounds, including the allocator's moves.
    Each unplayed management phase owns a work target and response reserve. Releasing
    an unused part credits workers by template weight, independent of scores or order.
    """
    def __init__(self, rules, priors, phases, rounds, reserve):
        if rules.stages:
            raise ValueError("Adaptive is for non-staged teams. Use rolling for ordered stages.")
        self.reserve = ceil(reserve)
        self.floor = CONTINUE_MIN_TOKENS + self.reserve
        self.weights = {a: priors[a] for a in rules.workers}
        self.targets = {a: priors[a] // n if n else 0 for a, n in phases.items()}
        self.limits = {a: n * (self.targets[a] + self.reserve) for a, n in phases.items()}
        self.total = sum(priors.values())
        workers = split(self.total - sum(self.limits.values()), self.weights)
        if min(workers.values()) < rounds * self.floor:
            raise ValueError("Adaptive budget cannot protect all manager phases and future worker rounds")
        self.limits.update(workers)

    def release(self, used, pending):
        """Release a completed (possibly skipped) set of phases exactly once."""
        returned = {}
        for a, count in pending.items():
            limit = used[a] + count * (self.targets[a] + self.reserve)
            returned[a] = self.limits[a] - limit
            if returned[a] < 0:
                raise RuntimeError(f"Manager {a} consumed protected funds")
            self.limits[a] = limit
        credits = split(sum(returned.values()), self.weights)
        for a, amount in credits.items():
            self.limits[a] += amount
        if sum(self.limits.values()) != self.total:
            raise RuntimeError("Adaptive budget drift")
        return returned, credits

    def base(self, balances, future):
        """Spend an even share where possible, while protecting every future minimum."""
        return {a: min(balance // (future + 1), balance - future * self.floor - self.reserve)
                for a, balance in balances.items()}

    def grants(self, balances, allocation, base, future):
        """Lock room for an authorized draw only against that worker's own surplus."""
        room, hard = {}, {}
        for a, target in allocation.items():
            spare = balances[a] - future * self.floor - self.reserve - target
            if spare < 0:
                raise RuntimeError(f"Worker {a} grant invades a later round")
            draw = min(base[a] - target, spare) if future else 0
            room[a] = draw if draw >= CONTINUE_MIN_TOKENS else 0
            hard[a] = target + self.reserve + room[a] if target else 0
        return room, hard
