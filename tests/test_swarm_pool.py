"""Local, model-free checks of the shared grants and event-driven dispatch."""
from collections import Counter
from threading import RLock, Event
from types import SimpleNamespace

import pytest

from orchestrator.adapter import SessionResult
from swarm.host.pool import Pool
from swarm.host.team import SwarmScheduler


def team():
    calls, progress = [], Counter()
    broker = SimpleNamespace(lock=RLock(), round=1, research_progress=progress.__getitem__,
                             researchers=tuple(f"r{i:02}" for i in range(1, 9)),
                             log=lambda kind, **fields: calls.append((kind, fields)),
                             round_targets={}, work_limits={})
    broker.swarm = Pool(broker, 12_000_000, 2, 158_000)
    return broker, calls, progress


def test_only_invites_activate_and_a_direct_message_can_wake_a_peer_once():
    pool = team()[0].swarm
    with pool.changed:
        pool.begin()
        starter = pool.next_grant()
        assert starter.agent == 'r01' and pool.next_grant() is None
        with pytest.raises(ValueError):
            pool.spawn("r02", "self")
        child = pool.spawn('r01', 'first')
        assert pool.next_grant() is None  # wait for a successful response
        pool.responded(starter)
        grant = pool.next_grant()
        assert grant.agent == child
        pool.responded(grant)
        pool.rest(child)
        pool.settle(grant, 103_000, True)
        assert pool.next_grant() is None
        pool.wake(child)
        pool.wake(child)
        assert list(pool.ready) == [child]
        again = pool.next_grant()
        assert again.agent == child
        pool.rest(child)
        pool.wake(child)
        assert child not in pool.ready and child not in pool.resting
        pool.responded(again)
        pool.settle(again, 30_000, True)
        assert list(pool.ready) == [child]


def test_unused_credit_follows_demand_without_overbooking_the_team():
    broker, calls, progress = team()
    pool = broker.swarm
    with pool.changed:
        for n in (1, 2):
            broker.round = n
            pool.begin()
            while grant := pool.next_grant():
                a = grant.agent
                pool.responded(grant)
                if len(pool.members) < len(pool.seats):
                    for child in pool.seats[1:]:
                        assert pool.spawn(a, child) == child
                    with pytest.raises(ValueError):
                        pool.spawn(a, 'one more')
                if a != "r01":
                    pool.rest(a)
                progress[a] += 1
                cost = 12_000 if a != "r01" else grant.target + 12_000
                pool.settle(grant, cost, True)
                assert pool.free == pool.total - pool.settled >= 0
                assert pool.settled <= pool.limit
            assert set(pool.offers) == set(pool.seats)
            assert pool.limit - pool.settled < pool.floor
        assert pool.charged['r01'] > 1_500_000 and pool.charged['r07'] == 24_000
        assert pool.free + sum(pool.charged.values()) == 12_000_000
        assert [e['grant_id'] for k, e in calls if k == 'swarm_grant'] == [
            e['grant_id'] for k, e in calls if k == 'swarm_settle']


def test_round_one_carry_and_budget_exceptions_stop_admission():
    pool = team()[0].swarm
    with pool.changed:
        pool.begin()
        first = pool.next_grant()
        pool.responded(first)
        pool.rest('r01')
        pool.settle(first, 200_000, True)
        assert pool.next_grant() is None
        with pytest.raises(RuntimeError):
            pool.settle(first, 0, True)
        pool.broker.round = 2
        pool.begin()
        assert pool.window == 11_800_000
        second = pool.next_grant()
        pool.responded(second)
        with pytest.raises(RuntimeError):
            pool.settle(second, second.hard + 1, True)
        assert pool.failed and pool.next_grant() is None


def test_dispatch_starts_child_before_parent_returns_and_never_runs_siblings_twice(tmp_path):
    broker, _, _ = team()
    pool = broker.swarm
    started = Event()
    state = {a: dict(totals={}, sessions=0, cost=0.0, last=None) for a in pool.seats}

    def turn(b, endpoint, grant, entry):
        pool.responded(grant)
        with pool.changed:
            if grant.agent == "r01":
                pool.spawn("r01", "first")
            else:
                started.set()
            pool.rest(grant.agent)
        assert started.wait(5)
        return SessionResult(tmp_path, tokens={"charged_tokens": 4000, "total_tokens": 18000})

    scheduler = SimpleNamespace(jobs=2, active_limits={}, _turn=turn)
    SwarmScheduler._run_window(scheduler, broker, None, state)
    assert not pool.failed and not pool.running
    assert pool.settled == 8000 and pool.counts == {"r01": 1, "r02": 1}
