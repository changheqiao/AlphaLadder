"""L5 lead_team: the division of labour is enforced by code. The lead only proposes cards and
reflects; engineers only implement cards assigned to them; the lead must reflect on every failed
card before the next proposal; card results come from the harness's ledger; the lead picks the
final set and the program's set is logged beside it."""
import json

import pytest

from orchestrator import lead_team
from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.events import read_events
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS
from tests.test_ledger import noise

SEED = PROTOCOL_SEEDS[0]


def card(index, learns=(), source="derived", family="volatility"):
    return {"hypothesis": f"Hypothesis {index}", "mechanism": "Forced selling near the close",
            "expectation_gap": "The market expects mean reversion; flows say continuation",
            "observable": "Last-hour return and volume", "prediction": "Positive, strongest in small caps",
            "success_probability": 0.4, "family": family, "source": source, "learns_from": list(learns)}


class LeadTeam(FakeAdapter):
    """A lead that reflects and proposes three cards a round and picks the final set; engineers who
    implement each card with a fresh factor and close only their first card. Probes record what the
    harness refused."""
    paid = True

    def __init__(self, *, lead_works=True, pick=True, status="token_budget"):
        super().__init__(self._script)
        self.records, self.lead_works, self.pick, self.status = {}, lead_works, pick, status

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
        if brief["phase"] == "select":
            ids = [row["id"] for row in brief["library"]["factors"][:2]]
            record = {"brief": brief}
            if self.pick and ids:
                tool("select", *ids)
                record["picked"] = ids
            self.records[("lead", "select")] = record
            return
        number = brief["round"]["number"]
        record = {"brief": brief, "submit": self._try(tool, "submit", self._write(session, "f.py", {}), "--name", "x",
                                                     "--why", "x", "--card", "c01-01")}
        if not self.lead_works:
            self.records[("lead", number)] = record
            return
        past = [entry["id"] for entry in brief["cards"]]
        cards = [card(i, learns=past[:1], source="reading/paper.md" if i == 0 else "derived") for i in range(3)]
        if number > 1:
            record["before_reflection"] = self._try(tool, "propose", self._write(session, "c.json", {"cards": cards}))
            record["no_learns"] = None
            partial = {"summary": "s", "cards": {}}
            record["partial_reflection"] = self._try(tool, "reflect", self._write(session, "r0.json", partial))
            notes = {key: {"verdict": "revise", "lesson": f"why {key} failed"} for key in brief["must_reflect_on"]}
            tool("reflect", self._write(session, "r.json", {"summary": f"round {number - 1}", "cards": notes}))
            record["no_learns"] = self._try(tool, "propose", self._write(
                session, "c1.json", {"cards": [card(i) for i in range(3)]}))
            record["bad_source"] = self._try(tool, "propose", self._write(
                session, "c2.json", {"cards": [card(i, past[:1], source="reading/missing.md") for i in range(3)]}))
        tool("propose", self._write(session, "c.json", {"cards": cards}))
        if past:
            record["ledger_for_card"] = tool("ledger", "--card", past[0])["records"]
        self.records[("lead", number)] = record

    def _engineer(self, session, tool):
        number = session.brief["round"]["number"]
        mine = [entry["id"] for entry in session.brief["cards"]]
        record = {"cards": mine, "submits": [], "brief_cards": session.brief["cards"],
                  "best_set": session.brief["team"]["best_set"]}
        path = session.workdir / "probe.py"
        path.write_text(noise(9000 + number))
        record["no_card"] = self._try(tool, "submit", str(path), "--name", "p", "--why", "p")
        record["other_card"] = self._try(tool, "submit", str(path), "--name", "p", "--why", "p", "--card", "c99-01")
        record["propose"] = self._try(tool, "propose", self._write(session, "c.json", {"cards": [card(0)] * 3}))
        for position, key in enumerate(mine):
            path = session.workdir / f"{key}.py"
            path.write_text(noise(int(key[1:3]) * 100 + int(key[-2:]) * 7 + int(session.agent[1:])))
            result = tool("submit", str(path), "--name", key, "--why", "Implements the card.", "--card", key, "--wait")
            record["submits"].append(result["factor_id"])
            if position == 0:
                tool("close", key, "--outcome", "works", "--reason", "Built as stated.")
        self.records[(session.agent, number)] = record

    def _script(self, session, tool):
        session.report_tokens({"total_tokens": 1})
        (self._lead if session.agent == "lead" else self._engineer)(session, tool)

    def run(self, session, request):
        super().run(session, request)
        used = session.soft_budget or session.token_budget
        return SessionResult(session.transcript, 0.0, {"total_tokens": used, "charged_tokens": used}, self.status, True)


@pytest.fixture
def reading(tmp_path_factory):
    root = tmp_path_factory.mktemp("reading")
    (root / "paper.md").write_text("A paper on closing auctions.")
    return root


def run_team(engine, tmp_path, reading, *, n=4, rounds=3, jobs=1, adapter=None, name="t"):
    scheduler = Scheduler(Trial(structure="token_team", n=n, rounds=rounds, seed=SEED), engine, FakeAdapter(),
                          tmp_path / name, jobs=jobs, token_budget=(rounds + 1) * 300_000, visibility="lead_team",
                          reading=reading)
    scheduler.adapter = adapter or LeadTeam()
    return scheduler, scheduler.run()


def events(scheduler, kind):
    return [event for event in read_events(scheduler.directory / "events.jsonl") if event["type"] == kind]


def test_the_loop_runs_lead_engineers_lead_with_every_rule_in_code(engine, tmp_path, reading):
    adapter = LeadTeam()
    scheduler, result = run_team(engine, tmp_path, reading, adapter=adapter)
    # Three engineers, one card each a round, assigned by the seeded rule.
    assigned = events(scheduler, "cards_assigned")
    assert [sorted(len(keys) for keys in event["assignment"].values()) for event in assigned] == [[1, 1, 1]] * 3
    # The lead cannot submit; engineers cannot submit without their own card or propose cards.
    assert "Only researchers can submit" in adapter.records[("lead", 1)]["submit"]
    engineer = adapter.records[("r01", 2)]
    assert "--card" in engineer["no_card"] and "assigned to you" in engineer["other_card"]
    assert "Only the lead" in engineer["propose"]
    # Reflection before proposal, covering every failed card; learns_from and source are checked.
    lead2 = adapter.records[("lead", 2)]
    assert "Reflect on the last round" in lead2["before_reflection"]
    assert "every failed card" in lead2["partial_reflection"]
    assert "learns_from" in lead2["no_learns"] and "reading list" in lead2["bad_source"]
    reflections = events(scheduler, "reflection")
    assert [event["round"] for event in reflections] == [1, 2]
    failed_round1 = [r["card"] for r in events(scheduler, "cards_closed")[0]["results"] if r["status"] == "failed"]
    assert set(failed_round1) <= set(reflections[0]["cards"])
    # Card results come from the ledger; unclosed cards are marked as such.
    results = [r for event in events(scheduler, "cards_closed") for r in event["results"]]
    assert len(results) == 9 and {r["status"] for r in results} <= {"supported", "failed"}
    assert all(r["submissions"] == 1 for r in results)
    records = [r for event in events(scheduler, "ledger_records") for r in event["records"]]
    assert {r["card"] for r in records} == {r["card"] for r in results}
    # The lead's pick is the final set; the program's set is logged beside it.
    selection = json.loads((scheduler.directory / "selection.json").read_text())
    assert result["final_set"] == adapter.records[("lead", "select")]["picked"] == selection["lead_pick"]
    assert selection["rule"] == "lead_pick" and selection["team_union"]["factor_ids"]
    # Four seats, the lead's tokens counted in the cell's total.
    assert set(result["agents"]) == {"lead", "r01", "r02", "r03"} and result["agents"]["lead"]["role"] == "lead"
    assert result["charged_tokens"] == sum(a["tokens"]["charged_tokens"] for a in result["agents"].values())
    stats = result["collaboration"]["lead_team"]
    assert stats["cards"] == 9 and stats["reflections"] == 2
    assert {r["card"] for r in adapter.records[("lead", 2)]["ledger_for_card"]} == {"c01-01"}
    assert stats["unclosed"] == 0                                       # one card each, closed first


def test_the_lead_sees_only_closed_rounds_and_anonymous_authors(engine, tmp_path, reading):
    adapter = LeadTeam()
    run_team(engine, tmp_path, reading, adapter=adapter)
    brief = adapter.records[("lead", 2)]["brief"]
    assert {entry["round"] for entry in brief["cards"]} == {1} and all("result" in e for e in brief["cards"])
    assert all("engineer" not in entry for entry in brief["cards"]) and '"r0' not in json.dumps(brief)
    assert brief["reading"] == ["reading/paper.md"]
    # The lead and the engineers of a round see the same team best set.
    for number in (2, 3):
        assert adapter.records[("lead", number)]["brief"]["library"]["best_set"] == adapter.records[
            ("r01", number)]["best_set"]
    assert adapter.records[("lead", 3)]["brief"]["library"]["best_set"]["factor_ids"]
    engineer = adapter.records[("r01", 2)]["brief_cards"]
    assert engineer and all("engineer" not in entry for entry in engineer) and '"r0' not in json.dumps(engineer)


def test_without_valid_cards_the_cell_fails_before_engineers_spend(engine, tmp_path, reading):
    with pytest.raises(Exception, match="Incomplete token team sessions"):
        run_team(engine, tmp_path, reading, rounds=2, adapter=LeadTeam(lead_works=False), name="nolead")
    directory = tmp_path / "nolead"
    found = [event for event in read_events(directory / "events.jsonl")]
    assert [event["round"] for event in found if event["type"] == "lead_failure"] == [1]
    assert not [event for event in found if event["type"] == "session_started" and event["phase"] == "research"]
    agents = json.loads((directory / "agent_ledger.json").read_text())
    assert "no valid cards" in agents["lead"]["error"]


def test_without_a_pick_the_program_set_is_final_and_flagged(engine, tmp_path, reading):
    scheduler, result = run_team(engine, tmp_path, reading, rounds=2, adapter=LeadTeam(pick=False))
    assert events(scheduler, "select_failure")
    selection = json.loads((scheduler.directory / "selection.json").read_text())
    assert selection["lead_pick"] is None and result["final_set"] == selection["team_union"]["factor_ids"]


def test_lead_team_results_do_not_depend_on_order_or_concurrency(engine, tmp_path, reading):
    runs = {}
    for jobs in (1, 3):
        adapter = LeadTeam()
        run_team(engine, tmp_path, reading, jobs=jobs, adapter=adapter, name=f"j{jobs}")
        runs[jobs] = json.loads(json.dumps({f"{a}:{n}": v for (a, n), v in adapter.records.items()}, sort_keys=True,
                                           default=str))
    assert runs[1] == runs[3]


def test_card_rules_directly():
    book = lead_team.CardBook(("r01", "r02"), SEED, reading={"reading/paper.md"})
    with pytest.raises(ValueError, match="3 to 6"):
        book.propose(1, {"cards": [card(0)]})
    with pytest.raises(ValueError, match="success_probability"):
        book.propose(1, {"cards": [{**card(0), "success_probability": 1.5}] * 3})
    with pytest.raises(ValueError, match="family"):
        book.propose(1, {"cards": [card(0, family="astrology")] * 3})
    with pytest.raises(ValueError, match="mechanism"):
        book.propose(1, {"cards": [{**card(0), "mechanism": ""}] * 3})
    with pytest.raises(ValueError, match="not on record"):
        book.propose(1, {"cards": [card(0, learns=["c00-01"])] * 3})
    with pytest.raises(ValueError, match="nothing to reflect"):
        book.reflect(1, {"summary": "s", "cards": {}})
    book.propose(1, {"cards": [card(i) for i in range(3)]})
    assignment = book.open_round(1)
    assert sorted(len(keys) for keys in assignment.values()) == [1, 2]
    again = lead_team.CardBook(("r01", "r02"), SEED, reading={"reading/paper.md"})
    again.propose(1, {"cards": [card(i) for i in range(3)]})
    assert again.open_round(1) == assignment                      # seeded: the same every run
    with pytest.raises(ValueError, match="assigned to you"):
        book.check_card("r01", next(k for k in assignment["r02"]))
    with pytest.raises(ValueError, match="outcome"):
        book.close("r01", {"card": assignment["r01"][0], "outcome": "great", "reason": "x"})


class LauncherLeadTeam(LeadTeam):
    """The lead team behind the sweep launcher, writing a usage log like a metered session. Unpaid,
    like the launcher's other fakes, since the fixture is not the frozen development store."""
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


def test_the_sweep_launcher_runs_and_records_a_lead_team(engine, monkeypatch, tmp_path, reading, capsys):
    import csv
    from orchestrator import token_sweep as ts
    monkeypatch.setattr(ts, "load_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(ts, "check_development", lambda evaluator: {"compared": 1, "mismatches": 0})
    monkeypatch.setattr(ts, "MeteredCodexExecAdapter", LauncherLeadTeam)
    base = ["--data", "fixture", "--output", str(tmp_path), "--model", "fake", "--seeds", str(SEED),
            "--order", "as_listed", "--token-budget", "1800000", "--cached-weight", "0.1", "--rounds", "2",
            "--visibility", "lead_team", "--breaker-wait", "0.01", "--min-free-gib", "0"]
    assert ts.main([*base, "--name", "noreading", "--arms", "4"]) == 2 and "qr-reading" in capsys.readouterr().err
    assert ts.main([*base, "--name", "one", "--arms", "1", "--reading", str(reading)]) == 2
    assert "two seats" in capsys.readouterr().err
    # Without --reading, the lead reads <data>/qr-reading, and every session is denied that folder.
    monkeypatch.setattr(ts, "default_reading", lambda data, name=None: reading)
    assert ts.main([*base, "--name", "lead", "--arms", "4"]) == 0
    root = tmp_path / "token-experiments" / "lead"
    plan = json.loads((root / "plan.json").read_text())
    assert plan["reading"] == {"lead_copy_from": str(reading.absolute()), "hidden_from_sessions": [str(reading.absolute())]}
    row = next(csv.DictReader((root / "registry.csv").open()))
    assert (row["visibility"], row["division"], row["selection"], row["n"]) == ("lead_team", "lead_cards", "lead_pick", "4")
    constants = json.loads(row["design_constants"])
    assert constants["lead_team"]["reading_sha256"] == ts.reading_sha256(reading) and "ledger" in constants
    assert row["prompt_sha256"] == ts.prompt_sha256("lead_team") != ts.prompt_sha256("shared_ledger")


def test_a_seat_timeout_after_its_output_is_a_valid_end(engine, tmp_path, reading):
    """Every session times out after doing its work: the lead's cards, reflections and pick, and the
    engineers' submissions, all exist, so the cell completes."""
    scheduler, result = run_team(engine, tmp_path, reading, rounds=2, adapter=LeadTeam(status="timeout"))
    assert result["agents"]["lead"]["status"] == "timeout_with_work" and result["final_set"]


class Spender(LeadTeam):
    """Each session spends `per_session` tokens. `keep_working`: continuation sessions improve the
    output (propose again, pick again); otherwise they do nothing."""

    def __init__(self, keep_working, per_session=300_000):
        super().__init__()
        self.keep_working, self.per_session = keep_working, per_session

    def _lead(self, session, tool):
        if "continuation" in session.brief:
            if not self.keep_working:
                return
            if session.brief["phase"] == "select":
                ids = [row["id"] for row in session.brief["library"]["factors"][:3]]
                tool("select", *ids)
            else:
                past = [entry["id"] for entry in session.brief["cards"]]
                cards = [card(i + 10, learns=past[:1]) for i in range(3)]
                tool("propose", self._write(session, "c2.json", {"cards": cards}))
            return
        super()._lead(session, tool)

    def run(self, session, request):
        FakeAdapter.run(self, session, request)
        target = session.soft_budget or session.token_budget
        used = min(self.per_session, target)
        # A real session that stops below its target ends "ok" (the agent stopped), not "token_budget".
        status = "token_budget" if used >= target else "ok"
        return SessionResult(session.transcript, 0.0, {"total_tokens": used, "charged_tokens": used}, status, True)


def test_the_lead_spends_its_share_while_it_keeps_working(engine, tmp_path, reading):
    sessions = {}
    for working in (True, False):
        scheduler = Scheduler(Trial(structure="token_team", n=4, rounds=2, seed=SEED), engine, FakeAdapter(),
                              tmp_path / f"w{working}", jobs=1, token_budget=3_000_000, visibility="lead_team",
                              reading=reading)
        scheduler.adapter = Spender(working)
        result = scheduler.run()
        phases = [event for event in read_events(scheduler.directory / "events.jsonl") if event["type"] == "lead_phase"]
        sessions[working] = [event["sessions"] for event in phases]
        lead = result["agents"]["lead"]
        if working:
            # 1M per phase, 300k a session: three sessions, then less than the continuation minimum;
            # the last phase also gets what earlier phases left (1.2M), so four.
            assert sessions[True] == [3, 3, 4] and lead["unspent_charged_tokens"] < 250_000
            selection = json.loads((scheduler.directory / "selection.json").read_text())
            assert len(selection["lead_pick"]) == 3                    # the later pick replaced the first
        else:
            assert sessions[False] == [2, 2, 2]                        # the idle continuation ends the phase
