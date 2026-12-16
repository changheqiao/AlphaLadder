"""Team-scaling protocol v2: division of work, seeds, prompt invariance and the settings registry."""
import csv
import json

import pytest

from orchestrator.adapter import FakeAdapter
from orchestrator.directions import POOL, assign, research_seed
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.settings import Settings, append_registry
from orchestrator.token_sweep import PROTOCOL_SEEDS, plan_cells


def test_pool_has_sixteen_distinct_directions():
    assert len(POOL) == 16 and len({key for key, _ in POOL}) == 16


@pytest.mark.parametrize("seed", PROTOCOL_SEEDS[:3])
def test_random_directions_are_nested_and_never_repeat(seed):
    teams = {n: [key for key, _ in assign("random_direction", n, seed)] for n in (1, 2, 4, 8, 16)}
    assert len(set(teams[16])) == 16
    for small, large in ((1, 2), (2, 4), (4, 8), (8, 16)):
        assert teams[large][:small] == teams[small]


def test_seeds_change_the_draw_and_open_gives_no_direction():
    draws = {tuple(key for key, _ in assign("random_direction", 4, seed)) for seed in PROTOCOL_SEEDS}
    assert len(draws) == len(PROTOCOL_SEEDS)
    assert assign("open", 3, PROTOCOL_SEEDS[0]) == [None, None, None]
    with pytest.raises(ValueError):
        assign("random_direction", 17, 1)
    assert research_seed(1, "r01") == research_seed(1, "r01") != research_seed(2, "r01")


def test_cells_cover_every_size_and_seed_in_a_fixed_shuffled_order():
    cells = plan_cells("exp", PROTOCOL_SEEDS[:3], (1, 2, 4, 8, 16))
    assert sorted(cells) == sorted((s, n) for s in PROTOCOL_SEEDS[:3] for n in (1, 2, 4, 8, 16))
    assert cells == plan_cells("exp", PROTOCOL_SEEDS[:3], (1, 2, 4, 8, 16))
    assert cells != plan_cells("exp", PROTOCOL_SEEDS[:3], (1, 2, 4, 8, 16), "as_listed")


def test_briefs_do_not_depend_on_team_size(engine, tmp_path):
    briefs = {}

    def script(session, tool):
        briefs.setdefault(n, {})[session.agent] = dict(session.brief)
        from orchestrator.adapter import scripted_agent
        scripted_agent(session, tool)

    for n in (2, 4):
        Scheduler(Trial(structure="token_team", n=n, rounds=1, seed=PROTOCOL_SEEDS[0]), engine,
                  FakeAdapter(script), tmp_path / f"n{n}", token_budget=100_000).run()
    keys = {frozenset(brief) for team in briefs.values() for brief in team.values()}
    assert keys == {frozenset({"direction", "research_seed", "token_budget", "baseline"})}
    # Nested teams: agents r01 and r02 get the same direction and seed in both sizes.
    for agent in ("r01", "r02"):
        assert briefs[2][agent] == briefs[4][agent]
    assert len({b["direction"] for b in briefs[4].values()}) == 4
    # The scheduler uses the seeded draw, not a fixed order by agent number.
    expected = [text for _, text in assign("random_direction", 4, PROTOCOL_SEEDS[0])]
    assert [briefs[4][f"r0{i}"]["direction"] for i in range(1, 5)] == expected


def test_variation_id_groups_sizes_and_seeds(tmp_path):
    base = dict(protocol="team-scaling-v2", model="m", reasoning_effort="high", transport="exec",
                budget_mode="tokens_per_agent", budget_per_agent=10, division="random_direction",
                visibility="isolated", selection="s", prompt_sha256="p")
    a, b = Settings(**base, n=2, seed=1), Settings(**base, n=8, seed=2)
    c = Settings(**{**base, "model": "other"}, n=2, seed=1)
    assert a.variation_id == b.variation_id != c.variation_id
    assert a.settings_id != b.settings_id
    path = tmp_path / "registry.csv"
    append_registry(path, "exp", "n02-s1", a, status="ok", total_tokens=5)
    append_registry(path, "exp", "n08-s2", b, status="failed")
    rows = list(csv.DictReader(path.open()))
    assert [row["trial"] for row in rows] == ["n02-s1", "n08-s2"] and rows[0]["model"] == "m"


# --- v2.1: continuation sessions, fixed-total budgets, metered Claude ---------------------------

class _PaidFake(FakeAdapter):
    """Runs the scripted agent, then reports a fixed token use, as a metered adapter would."""
    paid = True

    def __init__(self, per_session, idle_after=None):
        self.per_session, self.idle_after, self.calls = per_session, idle_after, 0
        super().__init__(self._script)

    def _script(self, session, tool):
        self.calls += 1
        if self.idle_after is None or self.calls <= self.idle_after:
            from orchestrator.adapter import scripted_agent
            scripted_agent(session, tool)

    def run(self, session, request):
        from orchestrator.adapter import SessionResult
        super().run(session, request)
        return SessionResult(session.transcript, 0.0, {"total_tokens": self.per_session}, "ok", True)


@pytest.mark.parametrize("idle_after,expected", [(None, 3), (1, 2)])
def test_token_team_continues_until_budget_or_idle(engine, tmp_path, idle_after, expected):
    from orchestrator.events import read_events
    scheduler = Scheduler(Trial(structure="token_team", n=1, rounds=1, seed=PROTOCOL_SEEDS[0]), engine,
                          FakeAdapter(), tmp_path / "t", token_budget=1_000_000)
    scheduler.adapter = _PaidFake(300_000, idle_after)
    result = scheduler.run()
    done = [e for e in read_events(scheduler.directory / "events.jsonl") if e["type"] == "agent_done"]
    assert done[0]["sessions"] == expected
    assert result["agents"]["r01"]["tokens"]["total_tokens"] == 300_000 * expected
    if expected == 3:  # 900k used, 100k left is below the continuation minimum
        briefs = sorted(scheduler.directory.glob("sessions/01-r01-research-*/brief.json"))
        later = json.loads(briefs[-1].read_text())
        assert later["continuation"]["tokens_used_before"] == 600_000 and later["token_budget"] == 400_000


def test_total_split_variation_groups_sizes():
    base = dict(protocol="p", model="m", reasoning_effort="high", transport="exec",
                budget_mode="tokens_total_split", division="random_direction", visibility="isolated",
                selection="s", prompt_sha256="h", seed=1, budget_total_tokens=28_800_000)
    one = Settings(**base, budget_per_agent=28_800_000, n=1)
    sixteen = Settings(**base, budget_per_agent=1_800_000, n=16)
    assert one.variation_id == sixteen.variation_id
