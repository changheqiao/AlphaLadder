"""L5 v2 lead_team_v2: research programmes of ranked tests, with the work counted by code. Six cards
a round, two per engineer, five tests a card; a test takes three submissions and opens only when
the one before is closed; two extensions a card, after its tests; every test gets a category from
the ledger; the lead's reflection must not contradict the categories; the lead's phase is capped,
ends on valid output and hands the rest to the engineers; the team-union set is final and the
lead's pick is kept beside it. L5 v1 and the earlier designs keep their identities."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from orchestrator import lead_team_v2 as v2
from orchestrator import token_sweep as ts
from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.events import read_events
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS
from tests.test_ledger import LedgerTeam, noise

SEED = PROTOCOL_SEEDS[0]
BUDGET, ROUNDS = 2_000_000, 2          # per seat; the lead's cap is BUDGET / ROUNDS a phase
CAP = BUDGET // ROUNDS


def programme(index, learns=(), source="derived", family="volatility", tests=5):
    return {"hypothesis": f"Hypothesis {index}", "mechanism": "Forced selling near the close",
            "expectation_gap": "The market expects mean reversion; flows say continuation",
            "prediction": "Positive, strongest in small caps", "source": source,
            "claim": "Closing flows are predictable", "scope": "Signals built from closing flows",
            "family": family, "learns_from": list(learns),
            "tests": [{"description": f"Test {k + 1} of {index}", "observable": "Last-hour return and volume",
                       "p_holds": 0.5, "p_adds": 0.2} for k in range(tests)]}


def right_cause(result):
    tests = result["tests"]
    if all(test["category"] == "unrun" for test in tests) and not result["extensions"]["submissions"]:
        return "untested"
    return "redundant" if any(test["holds"] for test in tests) else "implementation"


class Programmes(FakeAdapter):
    """A lead that reflects (with the cause the results allow), proposes six programmes and picks a
    secondary set; engineers who work their first card to the end and start their second. Probes
    record what the harness refused. `lead_spend` is what a lead session charges."""
    paid = True

    def __init__(self, *, lead_works=True, pick=True, lead_spend=400_000, again=False):
        super().__init__(self._script)
        self.records, self.lead_works, self.pick, self.lead_spend, self.again = {}, lead_works, pick, lead_spend, again
        self.soft = []

    def _write(self, session, name, payload):
        path = session.workdir / name
        path.write_text(json.dumps(payload))
        return str(path)

    def _try(self, tool, *argv):
        try:
            tool(*argv)
            return "allowed"
        except ValueError as exc:
            return str(exc)

    def _lead(self, session, tool):
        brief = session.brief
        self.soft.append((brief["phase"], session.soft_budget))
        if brief["phase"] == "select":
            ids = [row["id"] for row in brief["library"]["factors"][:2]]
            if self.pick and ids:
                tool("select", *ids)
            self.records[("lead", "select")] = {"picked": ids if self.pick else None}
            return
        number = brief["round"]["number"]
        if "continuation" in brief and not self.again:
            self.records[("lead", number, "continued")] = True
        record = {"brief": brief}
        if not self.lead_works:
            self.records[("lead", number)] = record
            return
        count = brief["cards_per_round"]
        past = [entry["id"] for entry in brief["cards"]]
        cards = [programme(i, learns=past[:1], source="reading/paper.md" if i == 0 else "derived") for i in range(count)]
        if number == 1:
            record["five_cards"] = self._try(tool, "propose", self._write(session, "a.json", {"cards": cards[:-1]}))
            record["four_tests"] = self._try(tool, "propose", self._write(
                session, "b.json", {"cards": [programme(i, tests=4) for i in range(count)]}))
            bad = [programme(i) for i in range(count)]
            bad[0]["tests"][2]["p_adds"] = 1.5
            record["bad_forecast"] = self._try(tool, "propose", self._write(session, "c.json", {"cards": bad}))
        else:
            record["before_reflection"] = self._try(tool, "propose", self._write(session, "d.json", {"cards": cards}))
            results = {entry["id"]: entry["result"] for entry in brief["cards"] if entry["round"] == number - 1}
            failed = brief["must_reflect_on"]
            notes = {key: {"verdict": "revise", "cause": right_cause(results[key]), "lesson": f"why {key} failed"}
                     for key in failed}
            record["partial"] = self._try(tool, "reflect", self._write(session, "e.json", {"summary": "s", "cards": {}}))
            run = [key for key in failed if right_cause(results[key]) != "untested"]
            held = [key for key in failed if right_cause(results[key]) == "redundant"]
            if run:
                wrong = {**notes, run[0]: {**notes[run[0]], "cause": "untested"}}
                record["untested_refused"] = self._try(tool, "reflect", self._write(
                    session, "f.json", {"summary": "s", "cards": wrong}))
                wrong = {**notes, run[0]: {"verdict": "drop", "lesson": "x"}}
                record["no_cause"] = self._try(tool, "reflect", self._write(session, "g.json", {"summary": "s", "cards": wrong}))
            if held:
                wrong = {**notes, held[0]: {**notes[held[0]], "cause": "hypothesis"}}
                record["hypothesis_refused"] = self._try(tool, "reflect", self._write(
                    session, "h.json", {"summary": "s", "cards": wrong}))
            tool("reflect", self._write(session, "r.json", {"summary": f"round {number - 1}", "cards": notes}))
        tool("propose", self._write(session, "cards.json", {"cards": cards}))
        self.records[("lead", number)] = record

    def _factor(self, session, key, test, attempt):
        salt = (int(key[1:3]) * 1000 + int(key[-2:]) * 100 + (9 if test == "extension" else int(test)) * 10 + attempt
                ) * 10 + int(session.agent[1:])
        path = session.workdir / f"{key}-{test}-{attempt}.py"
        path.write_text(noise(salt))
        return str(path)

    def _submit(self, session, tool, key, test, attempt=0):
        return self._try(tool, "submit", self._factor(session, key, test, attempt), "--name", f"{key}-{test}-{attempt}",
                         "--why", "Runs the test.", "--card", key, "--test", str(test), "--wait")

    def _engineer(self, session, tool):
        number = session.brief["round"]["number"]
        mine = [entry["id"] for entry in session.brief["cards"]]
        first, second = mine
        record = {"cards": mine, "brief_cards": session.brief["cards"], "target": session.brief["round"]["token_budget"]}
        probe = self._factor(session, first, 1, 99)
        record["no_test"] = self._try(tool, "submit", probe, "--name", "p", "--why", "p", "--card", first)
        record["other_card"] = self._try(tool, "submit", probe, "--name", "p", "--why", "p", "--card", "c99-01", "--test", "1")
        record["test_out_of_order"] = self._submit(session, tool, first, 2)
        record["early_extension"] = self._submit(session, tool, first, "extension")
        record["close_out_of_order"] = self._try(tool, "close", first, "--test", "3", "--outcome", "fails", "--reason", "x")
        record["test_1"] = [self._submit(session, tool, first, 1, attempt) for attempt in range(4)]
        tool("close", first, "--test", "1", "--outcome", "fails", "--reason", "Built three ways.")
        record["closed_test"] = self._submit(session, tool, first, 1, 5)
        for test in (2, 3, 4, 5):
            self._submit(session, tool, first, test)
            tool("close", first, "--test", str(test), "--outcome", "works", "--reason", "Built as stated.")
        record["extensions"] = [self._submit(session, tool, first, "extension", attempt) for attempt in range(3)]
        record["second_card"] = self._submit(session, tool, second, 1)      # left open: tests 2 to 5 are not reached
        record["progress"] = [entry["progress"] for entry in tool("cards")["cards"]]
        self.records[(session.agent, number)] = record

    def _script(self, session, tool):
        session.report_tokens({"total_tokens": 1})
        (self._lead if session.agent == "lead" else self._engineer)(session, tool)

    def run(self, session, request):
        super().run(session, request)
        target = session.soft_budget or session.token_budget
        used = min(self.lead_spend, target) if session.agent == "lead" else target
        status = "token_budget" if used >= target else "ok"
        return SessionResult(session.transcript, 0.0, {"total_tokens": used, "charged_tokens": used}, status, True)


@pytest.fixture
def reading(tmp_path_factory):
    root = tmp_path_factory.mktemp("reading")
    (root / "paper.md").write_text("A paper on closing auctions.")
    return root


def run_team(engine, tmp_path, reading, *, rounds=ROUNDS, jobs=1, adapter=None, name="t"):
    scheduler = Scheduler(Trial(structure="token_team", n=4, rounds=rounds, seed=SEED), engine, FakeAdapter(),
                          tmp_path / name, jobs=jobs, token_budget=BUDGET, visibility="lead_team_v2", reading=reading)
    scheduler.adapter = adapter or Programmes()
    return scheduler, scheduler.run()


def events(scheduler, kind):
    return [event for event in read_events(Path(scheduler.directory) / "events.jsonl") if event["type"] == kind]


def test_the_work_is_counted_by_code(engine, tmp_path, reading):
    adapter = Programmes()
    scheduler, result = run_team(engine, tmp_path, reading, adapter=adapter)
    # Six cards a round, two per engineer, five tests each.
    lead1 = adapter.records[("lead", 1)]
    assert "exactly 6 cards" in lead1["five_cards"] and "exactly 5 tests" in lead1["four_tests"]
    assert "p_adds" in lead1["bad_forecast"]
    assigned = events(scheduler, "cards_assigned")
    assert [sorted(len(keys) for keys in event["assignment"].values()) for event in assigned] == [[2, 2, 2]] * ROUNDS
    assert all(len(card["tests"]) == 5 for event in assigned for card in event["cards"])
    engineer = adapter.records[("r01", 1)]
    # A submission names one of the engineer's cards and its open test.
    assert "--test" in engineer["no_test"] and "assigned to you" in engineer["other_card"]
    assert "open test is 1" in engineer["test_out_of_order"]
    assert "only once all its tests are closed" in engineer["early_extension"]
    assert "open test of" in engineer["close_out_of_order"]
    # Three submissions a test, then it must be closed; a closed test takes no more.
    assert engineer["test_1"][:3] == ["allowed"] * 3 and "has had its 3 submissions" in engineer["test_1"][3]
    assert "open test is 2" in engineer["closed_test"]
    # Two extensions a card, once its tests are closed.
    assert engineer["extensions"][:2] == ["allowed"] * 2 and "has had its 2 extensions" in engineer["extensions"][2]
    progress = engineer["progress"]
    assert progress[0]["open_test"] is None and progress[0]["extensions_left"] == 0
    assert progress[1]["open_test"] == 1 and progress[1]["submissions"]["1"] == 1
    # Every ledger record carries its card and test; nothing else reached the ledger.
    records = [r for event in events(scheduler, "ledger_records") for r in event["records"]]
    per_engineer_round = 3 + 4 + 2 + 1
    assert len(records) == 3 * ROUNDS * per_engineer_round
    assert all(r["card"].startswith("c0") and r["test"] in (1, 2, 3, 4, 5, "extension") for r in records)


def test_every_test_gets_a_category_from_the_ledger(engine, tmp_path, reading):
    adapter = Programmes()
    scheduler, result = run_team(engine, tmp_path, reading, adapter=adapter)
    closed = [r for event in events(scheduler, "cards_closed") for r in event["results"]]
    records = [r for event in events(scheduler, "ledger_records") for r in event["records"]]
    assert len(closed) == 6 * ROUNDS
    for card in closed:
        for test in card["tests"]:
            mine = [r for r in records if r["card"] == card["card"] and r.get("test") == test["test"]]
            assert test == {**test, **v2.judge_test(mine)}                       # recomputed from the ledger
            assert test["category"] in v2.CATEGORIES and {"p_holds", "p_adds"} <= set(test)
        categories = [test["category"] for test in card["tests"]]
        assert card["status"] == ("supported" if "adds" in categories or card["extensions"]["adds"] else "failed")
    # The engineers' second cards: test 1 submitted and left open, tests 2 to 5 not reached.
    second = [card for card in closed if card["extensions"]["submissions"] == 0]
    assert len(second) == 3 * ROUNDS
    assert all([t["category"] for t in card["tests"]][1:] == ["unrun"] * 4 for card in second)
    assert all(card["tests"][0]["engineer_outcome"] == "unclosed" for card in second)
    # The engineer's note does not set the category: tests closed as "works" are judged by the ledger.
    first = [card for card in closed if card["extensions"]["submissions"]]
    noted = [test for card in first for test in card["tests"] if test["engineer_outcome"] == "works"]
    assert noted and any(test["category"] != "adds" for test in noted)
    stats = result["collaboration"]["lead_team"]
    assert stats["cards"] == 6 * ROUNDS and stats["tests"] == 30 * ROUNDS
    assert sum(stats["tests_by_category"].values()) == 30 * ROUNDS and stats["tests_by_category"]["unrun"] == 12 * ROUNDS
    assert stats["forecast_adds"]["n"] == 18 * ROUNDS and stats["forecast_holds"]["n"] <= 18 * ROUNDS
    assert stats["forecast_adds_round_1"]["n"] + stats["forecast_adds_later_rounds"]["n"] == stats["forecast_adds"]["n"]
    assert stats["forecast_adds_round_1"]["n"] == 18
    assert stats["extensions"]["submissions"] == 6 * ROUNDS and stats["sources"]["derived"] == 5 * ROUNDS


def test_the_reflection_must_agree_with_the_categories(engine, tmp_path, reading):
    adapter = Programmes()
    scheduler, result = run_team(engine, tmp_path, reading, rounds=3, adapter=adapter)
    lead2 = adapter.records[("lead", 2)]
    assert "Reflect on the last round" in lead2["before_reflection"]
    assert "every failed card" in lead2["partial"]
    assert "'untested' exactly when no test of the card was run" in lead2["untested_refused"]
    assert "cause must be one of" in lead2["no_cause"]
    reflections = events(scheduler, "reflection")
    assert [event["round"] for event in reflections] == [1, 2]
    failed = [r["card"] for r in events(scheduler, "cards_closed")[0]["results"] if r["status"] == "failed"]
    assert failed and set(failed) <= set(reflections[0]["cards"])
    assert all(reflections[0]["cards"][key]["cause"] in v2.CAUSES for key in failed)
    # The brief gives the lead every test's category and both t-statistics, and the tables by family.
    brief = adapter.records[("lead", 2)]["brief"]
    test = brief["cards"][0]["result"]["tests"][0]
    assert {"category", "best_alone_t", "best_marginal_t", "holds", "adds"} <= set(test)
    assert brief["tests_by_family"]["volatility"]["unrun"] == 12 and "best_set_by_family" in brief
    assert all("engineer" not in entry for entry in brief["cards"]) and '"r0' not in json.dumps(brief)


def test_reflection_causes_directly():
    book = v2.ProgrammeBook(("r01",), SEED)
    book.propose(1, {"cards": [programme(0), programme(1)]})
    book.open_round(1)

    def record(card, test, status="accepted", verdict="failed", t=0.5):
        return {"card": card, "test": test, "status": status, "verdict": verdict, "pnl_bps": t, "se_bps": 1.0,
                "marginal_bps": 0.0, "marginal_se_bps": 1.0}
    book.close_round(1, [record("c01-01", 1, t=2.5), record("c01-01", 2, t=0.1)])
    held, unrun = book.results["c01-01"], book.results["c01-02"]
    assert [t["category"] for t in held["tests"]] == ["holds_redundant", "does_not_hold", "unrun", "unrun", "unrun"]
    assert held["status"] == unrun["status"] == "failed"

    def reflect(first, second):
        return book.reflect(2, {"summary": "s", "cards": {
            "c01-01": {"verdict": "drop", "cause": first, "lesson": "l"},
            "c01-02": {"verdict": "keep", "cause": second, "lesson": "l"}}})
    with pytest.raises(ValueError, match="cannot be 'hypothesis': test 1 held alone"):
        reflect("hypothesis", "untested")
    with pytest.raises(ValueError, match="'untested' exactly when"):
        reflect("untested", "untested")
    with pytest.raises(ValueError, match="'untested' exactly when"):
        reflect("redundant", "hypothesis")                              # nothing was run: only "untested" fits
    assert reflect("redundant", "untested")["cards"]["c01-01"]["cause"] == "redundant"
    assert reflect("implementation", "untested")


def test_categories_and_forecast_scores_on_fixed_records():
    def record(status="accepted", verdict="failed", pnl=0.0, marginal=None):
        return {"status": status, "verdict": verdict, "pnl_bps": pnl, "se_bps": 1.0,
                "marginal_bps": marginal, "marginal_se_bps": None if marginal is None else 1.0}
    judge = lambda *records: v2.judge_test(list(records))
    assert judge()["category"] == "unrun" and judge()["holds"] is None and judge()["adds"] is None
    assert judge(record("refused"))["category"] == "unrun"                # a code error is not a test
    gated = judge(record("refused_near_copy"), record("refused"))
    assert (gated["category"], gated["holds"], gated["adds"]) == ("near_copy", None, False)
    weak = judge(record(pnl=1.9, marginal=0.9))
    assert (weak["category"], weak["holds"], weak["adds"]) == ("does_not_hold", False, False)
    held = judge(record(pnl=2.0, marginal=-1.0), record("refused_near_copy"))
    assert (held["category"], held["holds"], held["adds"]) == ("holds_redundant", True, False)
    assert (held["best_alone_t"], held["best_marginal_t"]) == (2.0, -1.0)
    adds = judge(record(verdict="supported", pnl=1.2, marginal=1.5), record(pnl=0.1, marginal=0.0))
    assert (adds["category"], adds["holds"], adds["adds"]) == ("adds", False, True)
    # A same-round duplicate that holds alone has its verdict set to failed by the ledger: redundant.
    assert judge(record(verdict="failed", pnl=3.0))["category"] == "holds_redundant"
    score = v2.brier([(0.8, 1.0), (0.4, 0.0), (0.4, 0.0), (0.4, 0.0)])
    assert score["n"] == 4 and score["rate"] == 0.25
    assert score["brier"] == pytest.approx((0.04 + 3 * 0.16) / 4) and score["brier_constant_rate"] == pytest.approx(0.1875)
    assert v2.brier([])["brier"] is None


def test_a_near_copy_of_the_same_test_is_judged_by_its_own_scores():
    """The ledger fails the later of two same-round near-copies. Variants of one test are expected to
    be near-copies, so the later variant's own scores decide; a near-copy of another test's factor
    stays failed."""
    def record(key, verdict, marginal, duplicate_of=None, pnl=1.0):
        entry = {"id": key, "status": "accepted", "verdict": verdict, "pnl_bps": pnl, "se_bps": 1.0,
                 "marginal_bps": marginal, "marginal_se_bps": 1.0}
        if duplicate_of:
            entry["same_round_duplicate_of"] = duplicate_of
        return entry
    weak_first = record("a", "failed", 0.2)
    strong_later = record("b", "failed", 1.5, duplicate_of="a")          # failed only by the duplicate mark
    assert v2.judge_test([weak_first, strong_later])["category"] == "adds"
    elsewhere = record("c", "failed", 1.5, duplicate_of="z")              # a near-copy of another test's factor
    assert v2.judge_test([weak_first, elsewhere])["category"] == "does_not_hold"
    assert v2.score_verdict(record("d", "failed", 0.9)) == "failed"
    assert v2.score_verdict(record("e", "failed", None, pnl=2.0)) == "supported"    # no team set: alone, t >= 2
    assert v2.score_verdict(record("f", "failed", None, pnl=1.9)) == "failed"


class CloseThenStop(Programmes):
    """An engineer whose first session submits test 1 and stops early, whose second only closes
    test 1 and stops early, and whose third records that it ran."""

    def __init__(self):
        super().__init__()
        self.sessions = {}

    def _engineer(self, session, tool):
        number = session.brief["round"]["number"]
        key = (session.agent, number)
        self.sessions[key] = self.sessions.get(key, 0) + 1
        first = session.brief["cards"][0]["id"]
        if self.sessions[key] == 1:
            self._submit(session, tool, first, 1)
        elif self.sessions[key] == 2:
            tool("close", first, "--test", "1", "--outcome", "infeasible", "--reason", "Cannot be built.")

    def run(self, session, request):
        result = super().run(session, request)
        if session.agent == "lead":
            return result
        used = 300_000                                                  # an agent that stops on its own
        return SessionResult(session.transcript, 0.0, {"total_tokens": used, "charged_tokens": used}, "ok", True)


def test_closing_a_test_keeps_the_engineers_round_going(engine, tmp_path, reading):
    adapter = CloseThenStop()
    run_team(engine, tmp_path, reading, rounds=2, adapter=adapter)
    # Session 2 only closed a test; it counts as work, so a third session follows (and does nothing).
    assert all(adapter.sessions[(agent, number)] == 3 for agent in ("r01", "r02", "r03") for number in (1, 2))


def test_the_engineer_prompt_asks_for_nominations():
    from importlib.resources import files
    text = (files("orchestrator") / "prompts" / "lead_team_v2_engineer.md").read_text()
    assert "qr-select" in text and "nominate" in text


def test_the_lead_is_capped_stops_on_valid_output_and_hands_over_the_rest(engine, tmp_path, reading):
    adapter = Programmes(lead_spend=400_000)
    scheduler, result = run_team(engine, tmp_path, reading, adapter=adapter)
    share = v2.SELECT_TOKENS // 3
    budgets = events(scheduler, "seat_budgets")[0]
    assert budgets["lead_phase_cap"] == CAP and budgets["bonus"] == {"r01": -share, "r02": -share, "r03": -share,
                                                                    "lead": 3 * share}
    # One session a propose phase: the cards were on record when it ended, so no second session.
    phases = events(scheduler, "lead_phase")
    assert [(p["phase"], p["sessions"], p["target"]) for p in phases] == [
        ("propose", 1, CAP), ("propose", 1, CAP), ("select", 1, 3 * share)]
    assert not [key for key in adapter.records if key[-1] == "continued"]
    # No lead session may spend past the cap, or past the fixed select share.
    assert all(soft <= (CAP if phase == "propose" else v2.SELECT_TOKENS) for phase, soft in adapter.soft)
    # What each phase left (600k) went equally to the engineers of the round it opened.
    handovers = events(scheduler, "lead_handover")
    assert [(h["round"], h["charged"], h["per_engineer"]) for h in handovers] == [(1, 400_000, 200_000)] * 0 + [
        (1, 400_000, 200_000), (2, 400_000, 200_000)]
    base = BUDGET - share
    targets = [event["targets"] for event in events(scheduler, "round_budgets")]
    assert targets[0] == {agent: base // 2 + 200_000 for agent in ("r01", "r02", "r03")}
    assert adapter.records[("r01", 1)]["target"] == base // 2 + 200_000
    # The whole cell is spent: the engineers used their base and both hand-overs.
    agents = result["agents"]
    for agent in ("r01", "r02", "r03"):
        assert agents[agent]["tokens"]["charged_tokens"] == pytest.approx(base + 400_000, abs=4)
        assert agents[agent]["unspent_charged_tokens"] <= 4
    lead = agents["lead"]["tokens"]["charged_tokens"]
    assert lead == 400_000 * 2 + 400_000                                  # two propose phases and the select phase
    assert result["charged_tokens"] <= 4 * BUDGET
    assert result["charged_tokens"] == lead + sum(agents[a]["tokens"]["charged_tokens"] for a in ("r01", "r02", "r03"))


def test_a_lead_that_uses_its_whole_cap_hands_over_nothing(engine, tmp_path, reading):
    adapter = Programmes(lead_spend=5_000_000)
    scheduler, result = run_team(engine, tmp_path, reading, adapter=adapter)
    assert [h["per_engineer"] for h in events(scheduler, "lead_handover")] == [0, 0]
    assert [p["charged"] for p in events(scheduler, "lead_phase")][:2] == [CAP, CAP]
    assert result["charged_tokens"] <= 4 * BUDGET


def test_without_valid_cards_the_cell_fails_inside_the_cap(engine, tmp_path, reading):
    with pytest.raises(Exception, match="Incomplete token team sessions"):
        run_team(engine, tmp_path, reading, adapter=Programmes(lead_works=False, lead_spend=300_000), name="nolead")
    found = list(read_events(tmp_path / "nolead" / "events.jsonl"))
    assert [event["round"] for event in found if event["type"] == "lead_failure"] == [1]
    phase = next(event for event in found if event["type"] == "lead_phase")
    assert phase["sessions"] == 3 and phase["charged"] == 900_000 <= CAP      # fresh sessions while the cap lasts
    assert not [event for event in found if event["type"] == "session_started" and event["phase"] == "research"]
    assert not [event for event in found if event["type"] == "lead_handover"]


def test_the_team_union_is_final_and_the_lead_pick_is_kept_beside_it(engine, tmp_path, reading):
    adapter = Programmes()
    scheduler, result = run_team(engine, tmp_path, reading, adapter=adapter)
    selection = json.loads((scheduler.directory / "selection.json").read_text())
    picked = adapter.records[("lead", "select")]["picked"]
    assert selection["rule"] == "team_union" and "team_pool" in selection
    assert selection["lead_pick"]["factor_ids"] == picked and selection["lead_pick"]["cv_pnl_bps"] is not None
    assert result["final_set"] == selection["final_set"] and not result["select_failure"]
    assert not events(scheduler, "select_failure")
    assert [event["source"] for event in events(scheduler, "select")] == ["deterministic_cv"]
    # The lead's pick is the second set the sealed scoring reads.
    assert json.loads((scheduler.directory / "pool_diagnostic.json").read_text())["factor_ids"] == picked
    # Without a pick the cell still completes, and the second set is the final set.
    scheduler, result = run_team(engine, tmp_path, reading, adapter=Programmes(pick=False), name="nopick")
    selection = json.loads((scheduler.directory / "selection.json").read_text())
    assert selection["lead_pick"] is None and not events(scheduler, "select_failure")
    assert json.loads((scheduler.directory / "pool_diagnostic.json").read_text())["factor_ids"] == result["final_set"]


def test_results_do_not_depend_on_order_or_concurrency(engine, tmp_path, reading):
    runs = {}
    for jobs in (1, 3):
        adapter = Programmes()
        scheduler, result = run_team(engine, tmp_path, reading, jobs=jobs, adapter=adapter, name=f"j{jobs}")
        closed = [r for event in events(scheduler, "cards_closed") for r in event["results"]]
        runs[jobs] = json.loads(json.dumps({
            "records": {f"{a}:{n}": v for (a, n, *_), v in adapter.records.items()}, "closed": closed,
            "final": result["final_set"]}, sort_keys=True, default=str))
    assert runs[1] == runs[3]


def test_card_rules_directly():
    book = v2.ProgrammeBook(("r01", "r02"), SEED, reading={"reading/paper.md"})
    four = [programme(i) for i in range(4)]
    for broken, message in (({"claim": ""}, "claim"), ({"scope": "x" * 601}, "scope"), ({"family": "astrology"}, "family"),
                            ({"source": "reading/missing.md"}, "reading list"), ({"learns_from": ["c00-01"]}, "not on record")):
        with pytest.raises(ValueError, match=message):
            book.propose(1, {"cards": [{**four[0], **broken}, *four[1:]]})
    with pytest.raises(ValueError, match="exactly 4 cards"):
        book.propose(1, {"cards": four[:3]})
    with pytest.raises(ValueError, match="exactly 5 tests"):
        book.propose(1, {"cards": [programme(0, tests=6), *four[1:]]})
    missing = programme(0)
    del missing["tests"][0]["p_holds"]
    with pytest.raises(ValueError, match="p_holds"):
        book.propose(1, {"cards": [missing, *four[1:]]})
    book.propose(1, {"cards": four})
    assignment = book.open_round(1)
    assert sorted(len(keys) for keys in assignment.values()) == [2, 2]
    again = v2.ProgrammeBook(("r01", "r02"), SEED, reading={"reading/paper.md"})
    again.propose(1, {"cards": four})
    assert again.open_round(1) == assignment                              # seeded: the same every run
    mine, other = assignment["r01"][0], assignment["r02"][0]
    with pytest.raises(ValueError, match="assigned to you"):
        book.check_submission("r01", other, 1)
    for value in (0, 6, "six", True, None):
        with pytest.raises(ValueError, match="--test K"):
            book.check_submission("r01", mine, value)
    assert book.check_submission("r01", mine, "1")[1] == 1                # the command line gives text
    with pytest.raises(ValueError, match="outcome"):
        book.close("r01", {"card": mine, "test": 1, "outcome": "great", "reason": "x"})
    with pytest.raises(ValueError, match="assigned to you"):
        book.close("r01", {"card": other, "test": 1, "outcome": "fails", "reason": "x"})
    # A refused submission is not counted: only count_submission, called after admission, counts.
    for _ in range(5):
        book.check_submission("r01", mine, 1)
    assert book.counts == {}


class LauncherProgrammes(Programmes):
    """The v2 lead team behind the sweep launcher. Unpaid, like the launcher's other fakes, since the
    fixture is not the frozen development store."""
    paid = False

    def __init__(self, **kwargs):
        super().__init__()

    def check_ready(self, models):
        return {"fake": True}

    def probe(self, model):
        return True

    def run(self, session, request):
        result = super().run(session, request)
        session.transcript.with_name("token-usage.jsonl").write_text(
            json.dumps({"total_tokens": result.tokens["total_tokens"], "charged_tokens": result.tokens["charged_tokens"]})
            + "\n")
        return result


class LauncherReaders(LedgerTeam):
    """L3 researchers behind the sweep launcher; each records what it was given to read."""
    paid = False
    seen = {}

    def __init__(self, **kwargs):
        super().__init__()

    def check_ready(self, models):
        return {"fake": True}

    def probe(self, model):
        return True

    def _script(self, session, tool):
        LauncherReaders.seen[session.agent] = (session.brief.get("reading"),
                                               sorted(p.name for p in (session.workdir / "reading").glob("*")),
                                               session.prompt)
        super()._script(session, tool)

    def run(self, session, request):
        result = super().run(session, request)
        session.transcript.with_name("token-usage.jsonl").write_text(
            json.dumps({"total_tokens": result.tokens["total_tokens"], "charged_tokens": result.tokens["charged_tokens"]})
            + "\n")
        return result


def launcher(monkeypatch, engine, adapter):
    monkeypatch.setattr(ts, "load_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(ts, "check_development", lambda evaluator: {"compared": 1, "mismatches": 0})
    monkeypatch.setattr(ts, "MeteredCodexExecAdapter", adapter)


def test_the_sweep_launcher_runs_and_records_lead_team_v2(engine, monkeypatch, tmp_path, reading, capsys):
    launcher(monkeypatch, engine, LauncherProgrammes)
    base = ["--data", "fixture", "--output", str(tmp_path), "--model", "fake", "--seeds", str(SEED),
            "--order", "as_listed", "--token-budget", "2000000", "--cached-weight", "0.1", "--rounds", "2",
            "--visibility", "lead_team_v2", "--breaker-wait", "0.01", "--min-free-gib", "0"]
    assert ts.main([*base, "--name", "noreading", "--arms", "4"]) == 2 and "qr-reading-v2" in capsys.readouterr().err
    assert ts.main([*base, "--name", "one", "--arms", "1", "--reading", str(reading)]) == 2
    assert "two seats" in capsys.readouterr().err
    assert ts.main([*base, "--name", "nominations", "--arms", "4", "--reading", str(reading),
                    "--selection", "nominations"]) == 2 and "team_union" in capsys.readouterr().err
    monkeypatch.setattr(ts, "default_reading", lambda data, name=None: reading)
    # Every reading pack next to the data is hidden, not only the one this design reads.
    other = tmp_path / "qr-reading-v9"
    other.mkdir()
    monkeypatch.setattr(ts, "reading_packs", lambda data: (reading.absolute(), other.absolute()))
    assert ts.main([*base, "--name", "lead", "--arms", "4"]) == 0
    root = tmp_path / "token-experiments" / "lead"
    plan = json.loads((root / "plan.json").read_text())
    assert plan["reading"] == {"lead_copy_from": str(reading.absolute()),
                               "hidden_from_sessions": [str(reading.absolute()), str(other.absolute())]}
    row = next(csv.DictReader((root / "registry.csv").open()))
    assert (row["visibility"], row["division"], row["selection"], row["n"]) == (
        "lead_team_v2", "lead_programmes", "team_union_final_lead_pick_secondary", "4")
    constants = json.loads(row["design_constants"])
    assert constants["lead_team_v2"]["reading_sha256"] == ts.reading_sha256(reading) and "ledger" in constants
    assert constants["lead_team_v2"]["tests_per_card"] == 5 and "lead_team" not in constants
    assert row["prompt_sha256"] == ts.prompt_sha256("lead_team_v2") != ts.prompt_sha256("lead_team")
    # The sealed-scoring manifest was written: the final set and the lead's pick are both in it.
    manifest = json.loads((root / "oos-manifest.json").read_text())
    run = next(iter(manifest["runs"].values()))
    assert run["final_set"] and run["pool"] and set(run["pool"]) <= set(run["accepted"])


def test_the_reading_control_gives_every_researcher_the_pack(engine, monkeypatch, tmp_path, reading, capsys):
    launcher(monkeypatch, engine, LauncherReaders)
    base = ["--data", "fixture", "--output", str(tmp_path), "--model", "fake", "--seeds", str(SEED),
            "--order", "as_listed", "--token-budget", "1800000", "--cached-weight", "0.1", "--rounds", "2",
            "--breaker-wait", "0.01", "--min-free-gib", "0", "--arms", "2"]
    assert ts.main([*base, "--name", "noreading", "--visibility", "shared_ledger_reading"]) == 2
    assert "qr-reading-v2" in capsys.readouterr().err
    assert ts.main([*base, "--name", "l3", "--visibility", "shared_ledger", "--reading", str(reading)]) == 2
    assert "--reading is only for" in capsys.readouterr().err
    LauncherReaders.seen = {}
    assert ts.main([*base, "--name", "l3r", "--visibility", "shared_ledger_reading", "--reading", str(reading)]) == 0
    root = tmp_path / "token-experiments" / "l3r"
    plan = json.loads((root / "plan.json").read_text())
    assert plan["reading"] == {"lead_copy_from": None, "hidden_from_sessions": [str(reading.absolute())],
                               "researcher_copy_from": str(reading.absolute())}
    assert set(LauncherReaders.seen) == {"r01", "r02"}
    for listed, copied, prompt in LauncherReaders.seen.values():
        assert listed == ["reading/paper.md"] and copied == ["paper.md"] and "**Reading.**" in prompt
    row = next(csv.DictReader((root / "registry.csv").open()))
    constants = json.loads(row["design_constants"])
    assert constants["reading"]["reading_sha256"] == ts.reading_sha256(reading) and "ledger" in constants
    assert (row["visibility"], row["division"]) == ("shared_ledger_reading", "random_direction")
    assert row["prompt_sha256"] == ts.prompt_sha256("shared_ledger_reading") != ts.prompt_sha256("shared_ledger")
    # Plain L3 gives no researcher anything to read.
    LauncherReaders.seen = {}
    assert ts.main([*base, "--name", "plain", "--visibility", "shared_ledger"]) == 0
    assert all(listed is None and copied == [] for listed, copied, _ in LauncherReaders.seen.values())


# The L3, L4 and L5 cells in docs/experiments/registry.csv and E3's ran under these.
PINNED_PROMPTS = {
    "isolated": "711e7469", "shared_library": "711e7469", "shared_board": "711e7469",
    "shared_ledger": "0fba43ba", "review_team": "1ed8a14e", "lead_team": "82b642b9"}
PINNED_CONSTANTS = {"isolated": "211a7d4b2a3b", "shared_ledger": "f9793322e90c", "review_team": "eba83fdcf50e",
                    "lead_team": "32461645b021"}


def test_earlier_designs_keep_their_identities():
    for visibility, prefix in PINNED_PROMPTS.items():
        assert ts.prompt_sha256(visibility).startswith(prefix), visibility
    for visibility, prefix in PINNED_CONSTANTS.items():
        digest = hashlib.sha256(ts.design_constants(visibility).encode()).hexdigest()
        assert digest.startswith(prefix), visibility
    # The registry's rows carry the same prompt hashes.
    archive = Path(ts.__file__).resolve().parents[1] / "docs/experiments/registry.csv"
    rows = [row for row in csv.DictReader(archive.open()) if row["experiment"].startswith(("e4-l3-", "e4-l4-", "e4-l5-"))]
    assert len(rows) == 9 and {row["visibility"] for row in rows} == {"shared_ledger", "review_team", "lead_team"}
    for row in rows:
        assert row["prompt_sha256"] == ts.prompt_sha256(row["visibility"]), row["visibility"]
    assert len({ts.prompt_sha256(v) for v in ("lead_team", "lead_team_v2", "shared_ledger", "shared_ledger_reading")}) == 4


def test_reading_designs_read_their_own_pack_by_default(tmp_path):
    """v1's L5 keeps qr-reading; L5 v2 and its control read qr-reading-v2."""
    for name in ("qr-reading", "qr-reading-v2"):
        (tmp_path / name).mkdir()
    assert ts.default_reading(str(tmp_path), ts.READING_PACKS["lead_team"]) == (tmp_path / "qr-reading").absolute()
    for visibility in ("lead_team_v2", "shared_ledger_reading"):
        assert ts.default_reading(str(tmp_path), ts.READING_PACKS[visibility]) == (tmp_path / "qr-reading-v2").absolute()

