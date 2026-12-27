"""Synthetic cumulative meters for rolling management budgets."""
from types import SimpleNamespace

import pytest

from matrix_v2.host.budget import ManagerPool
from orchestrator.org import template
from orchestrator.org.rules import Rules


RESERVE = 158_000


def matrix():
    rules = Rules(template.load("matrix"))
    # Matrix V2 retains the roster and assigns only one directing phase per round.
    return ManagerPool(rules, rules.budgets(12_000_000), dict.fromkeys(rules.managers, 2), 2, RESERVE)


def single(work=240_000, rounds=2, worker=3_000_000):
    rules = SimpleNamespace(stages=(), managers=("lead",), workers=("r",))
    return ManagerPool(rules, {"lead": work, "r": worker}, {"lead": rounds}, rounds, RESERVE)


def settle(pool, used, pending):
    returned, credits = pool.release(used, pending)
    assert sum(pool.limits.values()) == pool.total
    assert sum(returned.values()) == sum(credits.values())
    snapshot = dict(pool.limits)
    again, new = pool.release(used, pending)
    assert not any(again.values()) and not any(new.values())
    assert pool.limits == snapshot
    return returned, credits


def test_managers_save_independent_balances_and_release_only_unneeded_reserves():
    pool = matrix()
    seat = "function_lead1"
    assert pool.total == 12_000_000
    assert pool.view(seat) == dict(nominal_work=240_000, charged_so_far=0, work_remaining=240_000,
                                  current_work=190_000, future_phases=1, protected_future_work=50_000,
                                  response_reserve_per_phase=RESERVE)
    live = pool.view(seat, used=20_725)
    assert live["current_work"] == 169_275 and live["work_remaining"] == 219_275
    assert pool.view(seat)["charged_so_far"] == 0
    used = dict(function_lead1=20_725, function_lead2=0, division_lead1=190_000, division_lead2=120_000)
    returned, credits = settle(pool, used, dict.fromkeys(used, 1))
    assert returned == dict.fromkeys(used, RESERVE)
    assert credits == dict.fromkeys(pool.weights, 79_000)
    assert pool.targets == dict(function_lead1=219_275, function_lead2=240_000,
                                division_lead1=50_000, division_lead2=120_000)
    assert all(pool.limits[a] == 240_000 + RESERVE for a in used)
    assert pool.view(seat, used=30_725)["current_work"] == 209_275
    assert pool.view(seat)["charged_so_far"] == 20_725
    assert pool.view(seat)["protected_future_work"] == 0
    final = {a: amount + 35_000 for a, amount in used.items()}
    returned, _ = settle(pool, final, dict.fromkeys(final, 0))
    assert returned[seat] == 219_275 - 35_000 + RESERVE
    assert all(pool.limits[a] == final[a] and pool.view(a)["work_remaining"] == 0 for a in final)
    assert sum(pool.limits[a] for a in pool.weights) == pool.total - sum(final.values())


@pytest.mark.parametrize("first", [0, 1, 189_999, 190_000, 190_001, 240_000, 348_000])
def test_overshoot_cannot_borrow_from_a_future_minimum_or_become_work(first):
    pool = single()
    assert pool.view("lead", used=first)["current_work"] == max(0, 190_000 - first)
    returned, _ = settle(pool, {"lead": first}, {"lead": 1})
    assert returned["lead"] == RESERVE - max(0, first - 190_000)
    assert pool.targets["lead"] == max(50_000, 240_000 - first)
    assert min(first, 190_000) + pool.targets["lead"] == 240_000
    final = first + pool.targets["lead"] + RESERVE
    returned, _ = settle(pool, {"lead": final}, {"lead": 0})
    assert returned == {"lead": 0} and pool.limits["lead"] == final


def test_odd_shares_and_overshoot_are_reconciled_over_more_than_two_phases():
    pool = single(work=320_002, rounds=3)
    assert pool.targets["lead"] == 220_002 and pool.limits["lead"] == 320_002 + 3 * RESERVE
    settle(pool, {"lead": 230_000}, {"lead": 2})
    assert pool.targets["lead"] == 50_000
    # The second phase stopped 40k below its floor. Reconcile the first phase's
    # 9,998 response overrun before making the rest available to the last phase.
    returned, _ = settle(pool, {"lead": 240_000}, {"lead": 1})
    assert pool.targets["lead"] == 80_002 and returned["lead"] == RESERVE + 9_998
    settle(pool, {"lead": 320_002}, {"lead": 0})


def test_rounding_must_not_undercut_a_worker_or_manager_floor():
    with pytest.raises(ValueError, match="management phase"):
        single(work=99_999)
    with pytest.raises(ValueError, match="worker rounds"):
        single(work=100_001, worker=1_131_999)


def test_impossible_receipts_fail_without_moving_any_money():
    pool = matrix()
    agents = pool.nominal.keys()
    before = dict(pool.limits)
    with pytest.raises(ValueError, match="grant"):
        pool.release(dict(dict.fromkeys(agents, 1000), division_lead2=348_001), dict.fromkeys(agents, 1))
    assert before == pool.limits and not any(pool.charged.values())
    settle(pool, dict.fromkeys(agents, 60_000), dict.fromkeys(agents, 1))
    before = dict(pool.limits)
    for cost, pending in [(60_001, 1), (59_999, 0), (60_000, 2), (60_000, -1), (60_000, 0.5)]:
        with pytest.raises(ValueError):
            pool.release(dict.fromkeys(agents, cost), dict.fromkeys(agents, pending))
        assert before == pool.limits and set(pool.charged.values()) == {60_000}
