"""Live membership and escrow for a single team. The broker lock serializes all mutations."""
from collections import Counter, deque
from dataclasses import dataclass
from threading import Condition

from orchestrator.org.rolling import STALL_SESSIONS
from orchestrator.scheduler import CONTINUE_MIN_TOKENS, MAX_TOKEN_SESSIONS


@dataclass(frozen=True)
class Grant:
    agent: str
    grant_id: int
    target: int
    hard: int
    progress: int


class Pool:
    def __init__(self, broker, total, rounds, reserve):
        self.broker = broker
        self.changed = Condition(broker.lock)
        self.seats = tuple(broker.researchers)
        self.total, self.rounds, self.reserve = total, rounds, reserve
        self.floor = CONTINUE_MIN_TOKENS + reserve
        # A turn can end early and can be renewed. No seat owns the next turn.
        self.quantum = total // (rounds * len(self.seats))
        if self.quantum < self.floor:
            raise ValueError("Insufficient team budget for the planned research windows")
        self.members = {}
        self.running = {}
        self.ready = deque()
        self.resting = set()
        self.charged = Counter()
        self.counts = Counter()
        self.stalled = Counter()
        self.offers = Counter()
        self.targets = Counter()
        self.admitting = None
        self.failed = False
        self.serial = 0

    @property
    def settled(self):
        return self.charged.total()

    @property
    def free(self):
        return self.total - self.settled - sum(g.hard for g in self.running.values())

    def log(self, event, **fields):
        self.broker.log("swarm_" + event, round=self.broker.round, **fields)

    def begin(self):
        first = self.seats[0]
        if not self.members:
            self.members[first] = dict(parent=None, invitation=None)
            self.log("start", agent=first, capacity=len(self.seats), team_cap=self.total)
        self.ready = deque(a for a in self.members if self.counts[a] < MAX_TOKEN_SESSIONS)
        self.resting.clear()
        self.stalled.clear()
        self.offers.clear()
        self.targets.clear()
        # Share a snapshot at the midpoint. Unused credit carries forward.
        self.window = (self.total - self.settled) // (1 + self.rounds - self.broker.round)
        self.limit = self.settled + self.window
        self.log("window", limit=self.limit, opening=self.settled, quantum=self.quantum)

    def status(self):
        return dict(capacity=len(self.seats), members=list(self.members), running=list(self.running),
                    queued=list(self.ready), resting=sorted(self.resting), team_cap=self.total,
                    settled=self.settled, unreserved=self.free, round=self.broker.round,
                    window_unreserved=self.free - (self.total - self.limit))

    def spawn(self, agent, text):
        if agent not in self.running or self.failed or len(self.members) >= len(self.seats):
            raise ValueError("Recruitment closed or team already full. See qr-swarm peers.")
        child = self.seats[len(self.members)]
        self.log("spawn", agent=agent, child=child, invitation=text)
        self.members[child] = dict(parent=agent, invitation=text)
        self.ready.append(child)
        self.changed.notify_all()
        return child

    def rest(self, agent):
        if agent not in self.running:
            raise ValueError("Only a running member can rest")
        self.resting.add(agent)
        self.log("rest", agent=agent)

    def wake(self, agent):
        if agent in self.resting and self.counts[agent] < MAX_TOKEN_SESSIONS:
            self.resting.discard(agent)
            self.stalled[agent] = 0
            if agent not in self.running and agent not in self.ready:
                self.ready.append(agent)
            self.log("wake", agent=agent)
            self.changed.notify_all()

    def responded(self, grant):
        with self.changed:
            if self.admitting == grant.grant_id:
                self.admitting = None
                self.changed.notify_all()

    def next_grant(self):
        if self.failed or self.admitting is not None or not self.ready:
            return None
        # Protect one opportunity for each new seat, including peers not yet invited.
        # Recycled funds can then go to any member doing useful work.
        agent = next((a for a in self.ready if not self.offers[a]), self.ready[0])
        unopened = len(self.seats) - len(self.offers) - int(not self.offers[agent])
        spendable = self.free - (self.total - self.limit) - self.floor * unopened
        if spendable < self.floor:
            return None
        target = min(self.quantum, spendable - self.reserve)
        self.serial += 1
        grant = Grant(agent, self.serial, target, target + self.reserve, self.broker.research_progress(agent))
        self.ready.remove(agent)
        self.running[agent] = grant
        self.admitting = grant.grant_id
        self.targets[agent] += target
        self.offers[agent] += grant.hard
        self.broker.work_limits[agent] = (self.charged[agent], target)
        self.broker.round_targets[agent] = target
        self.log("grant", agent=agent, grant_id=grant.grant_id, hard=grant.hard, target=target,
                 reserve=self.reserve, unreserved=self.free)
        self.broker.log("adaptive_grant", round=self.broker.round, hard={agent: grant.hard},
                        targets={agent: target}, response_reserve=self.reserve)
        return grant

    def settle(self, grant, cost, ok):
        agent = grant.agent
        if self.running.get(agent) != grant:
            raise RuntimeError("Unmatched Swarm grant")
        del self.running[agent]
        self.counts[agent] += 1
        self.charged[agent] += cost
        if self.admitting == grant.grant_id:
            self.admitting = None
            ok = False
        self.log("settle", agent=agent, grant_id=grant.grant_id, charged=cost,
                 returned=grant.hard - cost, unreserved=self.free)
        self.broker.log("adaptive_settle", round=self.broker.round, charged={agent: cost},
                        returned={agent: grant.hard - cost}, remaining=self.total - self.settled)
        if not ok or cost < 0 or cost > grant.hard or self.free < 0:
            self.failed = True
            raise RuntimeError(f"Invalid session or budget for Swarm grant {grant.grant_id}")
        progressed = self.broker.research_progress(agent) > grant.progress
        self.stalled[agent] = 0 if progressed else self.stalled[agent] + 1
        if self.counts[agent] >= MAX_TOKEN_SESSIONS or self.stalled[agent] >= STALL_SESSIONS:
            self.resting.add(agent)
            self.log("stop", agent=agent, reason="session_limit" if self.counts[agent] >= MAX_TOKEN_SESSIONS
                     else "no_new_evaluation")
        elif agent not in self.resting:
            self.ready.append(agent)
