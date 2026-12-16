"""Protocol v3: weighted token counting, session caps, unlocked nominations, team-union selection,
similarity on submit, qr-quick and the research helper."""
import json

import numpy as np
import pytest

from analysis.pool_diagnostic import select_pool, team_pool
from baselines.factors import TEN_FACTORS
from orchestrator.adapter import FakeAdapter, SessionResult, scripted_agent
from orchestrator.audit import inspect
from orchestrator.codex_app import TokenMeter, charged
from orchestrator.events import read_events
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS, check_sessions

SEED = PROTOCOL_SEEDS[0]
SCALED = "\ndef factor(day):\n    return {k: 2 * v + 1 for k, v in _base(day).items()}\n"


def _scaled(name):
    """A near-copy of a baseline factor: same ranking, different numbers."""
    return TEN_FACTORS[name].replace("def factor(day):", "def _base(day):") + SCALED


def _events(directory, kind):
    return [event for event in read_events(directory / "events.jsonl") if event["type"] == kind]


# --- weighted counting --------------------------------------------------------------------------

def test_weight_one_is_the_v21_count_and_a_low_weight_discounts_cache_reads():
    usage = {"input_tokens": 1_000_000, "cached_input_tokens": 900_000, "output_tokens": 20_000}
    assert charged(usage) == 1_020_000
    assert charged(usage, 0.1) == pytest.approx(100_000 + 90_000 + 20_000)
    plain, weighted = TokenMeter(2_000_000), TokenMeter(2_000_000, 0.1)
    for meter in (plain, weighted):
        meter.update(usage, 150_000)
    assert plain.used == plain.raw == 1_020_000 and plain.headroom == 128_000 + 300_000
    assert weighted.used == 210_000 and weighted.raw == 1_020_000
    assert weighted.headroom == 128_000 + 30_000 and not weighted.should_interrupt
    with pytest.raises(ValueError):
        TokenMeter(10, 0)


def test_one_cache_miss_over_the_limit_is_tolerated_only_with_a_weight():
    usage = {"input_tokens": 300_000, "cached_input_tokens": 0, "output_tokens": 0}
    strict, weighted = TokenMeter(250_000), TokenMeter(250_000, 0.1)
    strict.update(usage, 200_000)
    weighted.update(usage, 200_000)
    assert strict.exceeded              # weight 1: any overshoot breaks the budget, as in v2.1
    assert not weighted.exceeded        # 300k <= 250k + 0.9 x 200k peak input


# --- session caps and continuation --------------------------------------------------------------

class _Capped(FakeAdapter):
    """Each session spends its whole session budget and stops as the meter would."""
    paid = True

    def __init__(self):
        super().__init__(self._script)
        self.budgets = []

    def _script(self, session, tool):
        scripted_agent(session, tool)

    def run(self, session, request):
        self.budgets.append(session.soft_budget or session.token_budget)
        super().run(session, request)
        used = session.soft_budget or session.token_budget   # spends its target, as the meter stops it
        tokens = {"total_tokens": used * 10, "charged_tokens": used}
        return SessionResult(session.transcript, 0.0, tokens, "token_budget", True)


def test_a_capped_session_continues_with_the_remaining_budget(engine, tmp_path):
    scheduler = Scheduler(Trial(structure="token_team", n=1, rounds=1, seed=SEED), engine, FakeAdapter(),
                          tmp_path / "t", token_budget=1_000_000, session_tokens=300_000)
    scheduler.adapter = adapter = _Capped()
    result = scheduler.run()
    # 300k + 300k + 300k, then 100k left is below the continuation minimum.
    assert adapter.budgets == [300_000, 300_000, 300_000]
    done = _events(scheduler.directory, "agent_done")[0]
    assert done["sessions"] == 3 and done["charged_tokens"] == 900_000 and done["total_tokens"] == 9_000_000
    assert result["charged_tokens"] == 900_000 and result["total_tokens"] == 9_000_000
    brief = json.loads(sorted(scheduler.directory.glob("sessions/01-r01-research-*/brief.json"))[-1].read_text())
    assert brief["continuation"]["previous_session_ended"] == "session_cap"
    assert brief["continuation"]["tokens_used_before"] == 600_000


def test_an_uncapped_session_that_hits_the_budget_does_not_continue(engine, tmp_path):
    scheduler = Scheduler(Trial(structure="token_team", n=1, rounds=1, seed=SEED), engine, FakeAdapter(),
                          tmp_path / "t", token_budget=1_000_000)
    scheduler.adapter = adapter = _Capped()
    scheduler.run()
    assert adapter.budgets == [1_000_000]


def test_session_cap_plans_that_cannot_be_spent_are_refused():
    check_sessions(28_800_000, 1_000_000)
    check_sessions(28_800_000, 300_000)            # 96 sessions: a capped session stops at its target
    with pytest.raises(ValueError):
        check_sessions(28_800_000, 250_000)        # 116 sessions, over the limit
    with pytest.raises(ValueError):
        check_sessions(1_000_000, 200_000)         # cap below the continuation minimum
    check_sessions(1_800_000, None, rounds=4, cached_weight=0.1)   # 450k per round, 408k needed
    with pytest.raises(ValueError, match="per round"):
        check_sessions(1_800_000, None, rounds=4)                   # at weight 1 the reserve eats the round
    with pytest.raises(ValueError, match="per round"):
        check_sessions(1_000_000, None, rounds=8)  # 125k per round: the agent would sit rounds out


# --- nominations, similarity, quick checks, team-union selection ---------------------------------

def _team_script(session, tool, results):
    work = session.workdir
    (work / "copy.py").write_text(TEN_FACTORS["overnight_gap"])
    (work / "near.py").write_text(_scaled("first_30m"))
    (work / "own.py").write_text(TEN_FACTORS["volatility"])
    (work / "own_near.py").write_text(_scaled("volatility"))
    results["quick"] = tool("quick", str(work / "near.py"))
    results["quick_sample"] = tool("quick", str(work / "near.py"), "--days", "10")
    copy = tool("submit", str(work / "copy.py"), "--name", "copy", "--why", "Baseline as is.", "--wait")
    results["copy"] = copy
    first = tool("submit", str(work / "own.py"), "--name", "own", "--why", "Volatility.", "--wait")
    tool("select", first["factor_id"])
    # A nomination no longer locks the session: keep working and nominate again.
    second = tool("submit", str(work / "own_near.py"), "--name", "own_near", "--why", "Scaled.", "--wait")
    results["own_near"] = second
    tool("select", first["factor_id"], copy["factor_id"])
    results["ids"] = {"copy": copy["factor_id"], "own": first["factor_id"], "own_near": second["factor_id"]}


@pytest.fixture(scope="module")
def team_trial(engine, tmp_path_factory):
    results = {}
    directory = tmp_path_factory.mktemp("v3") / "trial"
    scheduler = Scheduler(Trial(structure="token_team", n=1, rounds=1, seed=SEED), engine,
                          FakeAdapter(lambda session, tool: _team_script(session, tool, results)),
                          directory, token_budget=1_000_000)
    return scheduler, scheduler.run(), results


def test_nominations_can_be_replaced_and_the_latest_counts(team_trial):
    scheduler, _, results = team_trial
    nominations = _events(scheduler.directory, "nominate")
    assert len(nominations) == 2 and nominations[1]["replaced"] == [results["ids"]["own"]]
    assert scheduler.directory.joinpath("agent_ledger.json").exists()
    ledger = json.loads(scheduler.directory.joinpath("agent_ledger.json").read_text())
    assert ledger["r01"]["factor_ids"] == [results["ids"]["own"], results["ids"]["copy"]]


def test_results_name_the_closest_baseline_and_own_factors(team_trial):
    _, _, results = team_trial
    copy = results["copy"]["result"]
    assert copy["near_copy_of"] == "overnight_gap" and copy["max_abs_corr_seen"] > 0.999
    near = results["own_near"]["result"]
    closest = near["most_similar"][0]
    assert closest["kind"] in {"own", "baseline"} and closest["name"] in {"own", "volatility"}
    assert near["max_abs_corr_seen"] > 0.99
    # The cached CV result is not changed by the similarity fields.
    assert "near_copy_of" not in json.dumps([path.read_text() for path in
                                              scheduler_cache_files(team_trial[0])])


def scheduler_cache_files(scheduler):
    return list((scheduler.evaluator.cache / "cv").glob("*.json"))


def test_quick_check_screens_without_the_model(team_trial):
    scheduler, result, results = team_trial
    quick = results["quick"]["result"]
    assert quick["days"] == len(scheduler.evaluator.data.days)
    for key in ("ic", "ic_se", "rank_ic", "rank_ic_t", "direct_pnl_bps", "direct_pnl_bps_se", "coverage", "folds"):
        assert key in quick
    assert quick["near_copy_of"] == "first_30m"
    sample = results["quick_sample"]["result"]
    assert sample["days"] == 10 and sample["near_copy_of"] == "first_30m"
    assert result["quick_checks"] == 2 and len(_events(scheduler.directory, "quick")) == 2
    assert len(list((scheduler.directory / "quick").glob("*.py"))) == 1   # one source, checked twice


def test_team_union_selection_considers_unnominated_factors(team_trial):
    scheduler, result, results = team_trial
    selection = json.loads((scheduler.directory / "selection.json").read_text())
    pool = selection["team_pool"]
    assert selection["rule"] == "team_union" and pool["accepted"] == 3
    # own_near is not nominated and is a near-copy of the nominated `own`, so it is skipped.
    assert results["ids"]["own_near"] not in pool["factor_ids"] and pool["near_copies_skipped"] == 1
    assert set(result["final_set"]) <= set(pool["factor_ids"])
    assert selection["nomination_greedy"]["factor_ids"]
    assert result["selection"]["rule"] == "team_union"


def test_team_pool_keeps_distinct_unnominated_factors_and_caps(engine):
    names = ("overnight_gap", "first_30m", "volatility")
    sources = {f"f{i}": TEN_FACTORS[name] for i, name in enumerate(names)}
    sources["copy"] = _scaled("first_30m")
    library = {key: {"pnl_bps": score} for key, score in zip(sources, (1.0, 3.0, 2.0, 2.5))}
    chosen, record = team_pool(engine, library, sources, {"f0"})
    assert chosen == ["f0", "f1", "f2"] and record["near_copies_skipped"] == 1
    capped, _ = team_pool(engine, library, sources, {"f0"}, cap=2)
    assert capped == ["f0", "f1"]


def test_parallel_greedy_matches_serial(engine):
    sources = {name: TEN_FACTORS[name] for name in ("overnight_gap", "first_30m", "volatility")}
    calls = []

    def many(sets):
        calls.append(len(sets))
        return [engine.evaluate(list(items)) for items in sets]

    assert select_pool(engine, sources, evaluate_many=many) == select_pool(engine, sources)
    assert calls[0] == 3


# --- research helper and audit ------------------------------------------------------------------

def test_research_helper_matches_quick_on_the_same_days(engine, monkeypatch):
    from qrbase import research
    monkeypatch.setenv("QR_DEV_STORE", str(engine.market.stores[0].root))
    monkeypatch.setattr(research, "_DATA", None)
    days = research.sample_days(8)
    panel = research.panel(lambda day: {t: float(i) for i, t in enumerate(day.universe())}, days)
    assert set(panel.columns) == {"value", "target", "size", "sector"}
    assert panel.index.get_level_values("date").unique().tolist() == days
    source = "def factor(day):\n    return {t: float(i) for i, t in enumerate(day.universe())}\n"
    quick = engine.quick(source, 8)["summary"]
    mine = research.score(panel)
    for key in ("days", "ic", "rank_ic", "direct_pnl_bps", "direct_pnl_bps_se"):
        assert mine[key] == pytest.approx(quick[key]), key
    seeded = research.sample_days(8, seed=7)
    assert seeded == research.sample_days(8, seed=7) != days


def test_audit_counts_qr_python_runs(tmp_path):
    transcript = tmp_path / "t.jsonl"
    commands = ["qr-python explore.py", "cat notes.md", "qr-python -c 'print(1)'"]
    transcript.write_text("\n".join(json.dumps({"type": "item.completed", "item": {
        "type": "command_execution", "command": command}}) for command in commands))
    assert inspect(transcript, tmp_path, tmp_path)["scratch_analyses"] == 2


def test_v3_defaults_keep_v21_counting():
    from orchestrator.settings import Settings
    base = dict(protocol="p", model="m", reasoning_effort="high", transport="exec", budget_mode="tokens_per_agent",
                budget_per_agent=1, division="random_direction", visibility="isolated", selection="s",
                prompt_sha256="h", n=1, seed=1)
    settings = Settings(**base)
    assert settings.cached_input_weight == 1.0 and settings.session_token_cap == 0
    assert Settings(**base, cached_input_weight=0.1).variation_id != settings.variation_id
    assert np.isclose(charged({"input_tokens": 5, "cached_input_tokens": 5, "output_tokens": 1}), 6)


def test_under_a_session_cap_the_agent_sees_its_whole_budget(engine, tmp_path):
    seen = []

    class Recorder(_Capped):
        def _script(self, session, tool):
            seen.append((dict(session.brief), tool("budget")))
            scripted_agent(session, tool)

    scheduler = Scheduler(Trial(structure="token_team", n=1, rounds=1, seed=SEED), engine, FakeAdapter(),
                          tmp_path / "t", token_budget=1_000_000, session_tokens=300_000)
    scheduler.adapter = Recorder()
    scheduler.run()
    (first, budget), (second, _) = seen[0], seen[1]
    assert first["token_budget"] == 1_000_000 and first["session_token_budget"] == 300_000
    assert second["token_budget"] == 700_000
    assert budget["agent_token_budget"] == 1_000_000 and budget["remaining_tokens"] == 300_000


class _TimesOut(_Capped):
    def run(self, session, request):
        result = super().run(session, request)
        status = "timeout" if len(self.budgets) == 1 else "ok"
        return SessionResult(result.transcript, 0.0, {"charged_tokens": 200_000}, status, True)


def test_a_timed_out_session_continues(engine, tmp_path):
    scheduler = Scheduler(Trial(structure="token_team", n=1, rounds=1, seed=SEED), engine, FakeAdapter(),
                          tmp_path / "t", token_budget=1_000_000)
    scheduler.adapter = adapter = _TimesOut()
    scheduler.run()
    assert len(adapter.budgets) >= 2 and adapter.budgets[1] == 800_000
    brief = json.loads(sorted(scheduler.directory.glob("sessions/01-r01-research-*/brief.json"))[1].read_text())
    assert brief["continuation"]["previous_session_ended"] == "timeout"


def test_nominated_near_copies_do_not_fill_the_cap(engine):
    sources = {"a": TEN_FACTORS["first_30m"], "b": _scaled("first_30m"), "c": TEN_FACTORS["volatility"]}
    library = {"a": {"pnl_bps": 3.0}, "b": {"pnl_bps": 2.0}, "c": {"pnl_bps": 1.0}}
    chosen, record = team_pool(engine, library, sources, {"a", "b"}, cap=2)
    assert chosen == ["a", "c"] and record["near_copies_skipped"] == 1 and not record["cap_binding"]
    chosen, record = team_pool(engine, library, sources, {"a", "b"}, cap=1)
    assert chosen == ["a"] and record["cap_binding"] and record["distinct_cut_by_cap"] == 1


class _IdleTimeouts(_Capped):
    """Sessions that do no tool work and always hit the wall clock."""
    def _script(self, session, tool):
        pass

    def run(self, session, request):
        self.budgets.append(session.soft_budget or session.token_budget)
        FakeAdapter.run(self, session, request)
        return SessionResult(session.transcript, 0.0, {"charged_tokens": 1_000}, "timeout", True)


def test_an_idle_timed_out_session_does_not_continue(engine, tmp_path):
    scheduler = Scheduler(Trial(structure="token_team", n=1, rounds=1, seed=SEED), engine, FakeAdapter(),
                          tmp_path / "t", token_budget=1_000_000)
    scheduler.adapter = adapter = _IdleTimeouts()
    with pytest.raises(Exception):
        scheduler.run()               # the cell fails as before, after one session, not a hundred
    assert len(adapter.budgets) == 1


def test_workdir_archive_lists_large_files_instead_of_copying_them(tmp_path):
    from orchestrator.scheduler import archive_workdir

    work = tmp_path / "work"
    (work / "panels" / "__pycache__").mkdir(parents=True)
    (work / "NOTES.md").write_text("tried gap fill\n")
    (work / "factor.py").write_text("def factor(day):\n    return {}\n")
    (work / "panels" / "big.parquet").write_bytes(b"x" * 2_000_000)
    (work / "panels" / "__pycache__" / "m.pyc").write_bytes(b"x")
    (work / "link").symlink_to(work / "panels" / "big.parquet")
    skipped = archive_workdir(work, tmp_path / "copy", max_bytes=1_000_000)
    copy = tmp_path / "copy"
    assert (copy / "NOTES.md").read_text() == "tried gap fill\n" and (copy / "factor.py").exists()
    assert not (copy / "panels" / "big.parquet").exists() and not (copy / "panels" / "__pycache__").exists()
    assert (copy / "link").is_symlink()
    assert skipped == [{"path": "panels/big.parquet", "bytes": 2_000_000}]
    assert json.loads((copy / "skipped_files.json").read_text())["files"] == skipped
