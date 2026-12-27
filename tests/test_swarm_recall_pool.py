"""No model, file I/O, or independent ledger needed to test grant boundaries."""
from collections import Counter
from threading import RLock
from types import SimpleNamespace

import pytest

from orchestrator.scheduler import MAX_TOKEN_SESSIONS
from swarm_recall.host.team import RecallPool


def team():
    events = []
    broker = SimpleNamespace(lock=RLock(), round=1, research_progress=Counter().__getitem__,
                             researchers=tuple(f"r{i:02}" for i in range(1, 9)),
                             log=lambda kind, **fields: events.append((kind, fields)),
                             round_targets={}, work_limits={})
    return RecallPool(broker, 12_000_000, 2, 158_000), events


def initial(pool, cost=50_000, extra=0, last_rests=True):
    pool.begin()
    for i, agent in enumerate(pool.seats):
        grant = pool.next_grant()
        assert grant.agent == agent and pool.recall_brief(agent) is None
        pool.responded(grant)
        if i == 0:
            for peer in pool.seats[1:]:
                assert pool.spawn(agent, peer) == peer
        if last_rests or i < 7:
            pool.rest(agent)
        if i == 7:
            assert pool.next_grant() is None  # Last rest, still a live grant.
        pool.settle(grant, cost + (extra if i == 7 else 0), True)


def finish(pool, grant):
    pool.responded(grant)
    pool.rest(grant.agent)
    pool.settle(grant, 25_000, True)


def test_initiator_only_then_direct_wake_and_recall_with_fresh_totals():
    pool, events = team()
    with pool.changed:
        initial(pool)
        pool.work.update(quick=14, submit=4, evaluate=2)
        first = pool.next_grant()
        brief = pool.recall_brief("r01")
        assert first.agent == "r01" and first.grant_id == brief["grant_id"] == 9
        assert brief["resting"] == list(pool.seats) and brief["quick"] == 14
        assert brief["team_remaining"] == 11_600_000 and brief["window_remaining"] == 5_600_000
        assert pool.free == brief["team_remaining"] - first.hard
        assert [k for k, _ in events[-4:]] == ["swarm_recall", "swarm_wake", "swarm_grant", "adaptive_grant"]
        assert not pool.ready and pool.next_grant() is None
        pool.responded(first)
        pool.wake("r03")
        pool.wake("r03")
        peer = pool.next_grant()
        assert peer.agent == "r03" and not pool.ready and pool.recall_brief("r03") is None
        finish(pool, first)
        pool.wake("r01")  # Direct reply to resting initiator is an ordinary turn.
        assert pool.next_grant() is None
        pool.responded(peer)
        reply = pool.next_grant()
        assert reply.agent == "r01" and pool.recall_brief("r01") is None
        pool.work.update(submit=1)
        finish(pool, peer)
        finish(pool, reply)
        assert pool.next_grant().agent == "r01"
        brief = pool.recall_brief("r01")
        assert brief["cycle"] == 2 and brief["submit"] == 5 and brief["settled"] == 475_000
        assert brief["idle_cycles"] == 0


@pytest.mark.parametrize("shortfall", [0, 1])
def test_protect_response_reserve_and_next_round(shortfall):
    pool, _ = team()
    with pool.changed:
        initial(pool, 699_000, extra=shortfall)
        grant = pool.next_grant()
        if shortfall:
            assert grant is None and pool.recall is None
        else:
            assert grant.target == 250_000 and grant.hard == pool.floor == 408_000
            pool.responded(grant)
            pool.rest(grant.agent)
            pool.settle(grant, grant.hard, True)
            assert pool.next_grant() is None and pool.free == 6_000_000


def test_no_empty_loop_and_new_window_discards_previous_recall():
    pool, events = team()
    with pool.changed:
        initial(pool)
        for _ in range(2):
            finish(pool, pool.next_grant())
        assert pool.next_grant() is None and pool.next_grant() is None
        assert [row["idle_cycles"] for k, row in events if k == "swarm_recall"] == [0, 1]
        pool.broker.round = 2
        pool.begin()
        assert pool.limit == pool.total and pool.recall is None and not pool.voluntary
        for _ in pool.seats:
            finish(pool, pool.next_grant())
        assert pool.next_grant().agent == "r01" and pool.recall["cycle"] == 1
        assert pool.recall["window_remaining"] == pool.recall["team_remaining"] == 11_350_000


def test_partial_membership_involuntary_stall_failure_and_session_limit():
    pool, _ = team()
    with pool.changed:
        pool.begin()
        finish(pool, pool.next_grant())
        assert pool.next_grant() is None and pool.recall is None
    pool, _ = team()
    with pool.changed:
        initial(pool, last_rests=False)
        last = pool.next_grant()
        pool.responded(last)
        pool.settle(last, 100, True)
        assert len(pool.resting) == 8 and len(pool.voluntary) == 7
        assert pool.next_grant() is None and pool.recall is None
        pool.wake(last.agent)
        finish(pool, pool.next_grant())
        pool.failed = True
        assert pool.next_grant() is None
        pool.failed = False
        pool.counts["r01"] = MAX_TOKEN_SESSIONS
        assert pool.next_grant() is None and pool.recall is None
