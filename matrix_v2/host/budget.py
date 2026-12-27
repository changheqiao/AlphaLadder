"""Manager work carries forward. Only committed charges and future floors stay locked."""
from orchestrator.org.adaptive import AdaptivePool
from orchestrator.org.rolling import split
from orchestrator.org.scheduler import MANAGER_MIN_TOKENS


class ManagerPool(AdaptivePool):
    """Use the native adaptive worker grants, with a rolling balance per manager.

    Each seat may finish at most one management phase between two barriers. The
    manager can finish early to save work for later. A response may overshoot the
    current target but may never consume another phase's floor or response reserve.
    """

    def __init__(self, rules, priors, phases, rounds, reserve, *, manager_min=MANAGER_MIN_TOKENS):
        if type(manager_min) is not int or manager_min <= 0 or reserve < 0:
            raise ValueError("Invalid management floor or reserve")
        if set(phases) != set(rules.managers) or any(
            type(n) is not int or n < 0 or priors[a] < n * manager_min for a, n in phases.items()
        ):
            raise ValueError("Cannot protect every management phase")
        super().__init__(rules, priors, phases, rounds, reserve)
        self.minimum = manager_min
        self.nominal = {a: priors[a] if n else 0 for a, n in phases.items()}
        self.pending = dict(phases)
        self.charged = dict.fromkeys(phases, 0)
        # The base pool rounds per-phase grants down. Keep indivisible remainders
        # in the manager's account and recheck the original worker guarantee.
        locked = {a: self.nominal[a] + n * self.reserve for a, n in phases.items()}
        workers = split(self.total - sum(locked.values()), self.weights)
        if min(workers.values()) < rounds * self.floor:
            raise ValueError("Cannot protect future worker rounds")
        self.limits = {**locked, **workers}
        self.targets = {a: self._target(a, 0, n) for a, n in phases.items()}

    def _target(self, agent, charged, count):
        if not count:
            return 0
        # Covered overshoot can leave only the guaranteed minimum per phase.
        return max(self.minimum, self.nominal[agent] - charged - (count - 1) * self.minimum)

    def view(self, agent, used=None):
        """Return spendable amounts. Optional used is the live cumulative seat meter."""
        charged = self.charged[agent] if used is None else used
        count = self.pending[agent]
        delta = charged - self.charged[agent]
        target = self.targets[agent]
        if type(charged) is not int or not 0 <= delta <= (target + self.reserve if count else 0):
            raise ValueError("Manager meter outside the active phase grant")
        current = max(0, target - delta)
        future = max(0, count - 1)
        protected = future * self.minimum
        return dict(nominal_work=self.nominal[agent], charged_so_far=charged,
                    work_remaining=current + protected, current_work=current,
                    future_phases=future, protected_future_work=protected,
                    response_reserve_per_phase=self.reserve)

    def release(self, used, pending):
        """Settle a barrier atomically. Repeated snapshots refund zero tokens."""
        if used.keys() != self.pending.keys() or pending.keys() != self.pending.keys():
            raise ValueError("Incomplete management accounts")
        targets, returned = {}, {}
        for a, count in pending.items():
            closed = self.pending[a] - count
            if type(count) is not int or count < 0 or closed not in (0, 1):
                raise ValueError("Invalid management phase transition")
            if not closed and used[a] != self.charged[a]:
                raise ValueError("Manager charged without a completed phase")
            self.view(a, used[a])
            targets[a] = self._target(a, used[a], count)
            future = max(0, count - 1) * self.minimum
            locked = used[a] + targets[a] + future + count * self.reserve
            returned[a] = self.limits[a] - locked
            if returned[a] < 0:
                raise RuntimeError(f"Manager {a} consumed protected funds")

        credits = split(sum(returned.values()), self.weights)
        limits = {**{a: self.limits[a] - amount for a, amount in returned.items()},
                  **{a: self.limits[a] + amount for a, amount in credits.items()}}
        if sum(limits.values()) != self.total:
            raise RuntimeError("Manager budget drift")
        self.pending, self.charged = dict(pending), dict(used)
        self.targets, self.limits = targets, limits
        return returned, credits
