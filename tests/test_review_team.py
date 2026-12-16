"""L4 review_team: a reviewer seat reviews every factor in each closed round's queue and may veto;
vetoed factors leave the team's best set and the final selection, and the set without vetoes is
kept beside it as the OOS-scored pool set. All rules are code."""
import csv
import json

import pytest

from orchestrator import review_team
from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.events import read_events
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS
from tests.test_ledger import LedgerTeam, strip

SEED = PROTOCOL_SEEDS[0]
REVIEWER = review_team.REVIEWER


class ReviewTeam(LedgerTeam):
    """Researchers as in the L3 tests; a reviewer that probes the rules, then reviews its queue,
    calling the best factor an overfit risk and vetoing it."""

    def __init__(self, reviews=True):
        super().__init__()
        self.reviews = reviews

    def _try(self, tool, *argv):
        try:
            tool(*argv)
            return "allowed"
        except ValueError as exc:
            return str(exc)

    def _write(self, session, name, payload):
        path = session.workdir / name
        path.write_text(json.dumps(payload))
        return str(path)

    def _script(self, session, tool):
        if session.agent != REVIEWER:
            super()._script(session, tool)
            record = self.records[(session.agent, session.brief["round"]["number"])]
            record["review"] = self._try(tool, "review", self._write(session, "r.json", {"reviews": {}}))
            return
        session.report_tokens({"total_tokens": 1})
        brief = session.brief
        number = brief["round_reviewed"]
        queue = [item["id"] for item in brief["queue"]]
        record = {"brief": brief, "submit": self._try(tool, "submit", self._write(session, "f.py", {}), "--name", "x",
                                                     "--why", "x", "--hypothesis", "x", "--family", "other")}
        if not self.reviews:
            self.records[(REVIEWER, number)] = record
            return
        notes = {key: {"verdict": "overfit_risk" if i == 0 else "ok", "reason": f"reason {key[:6]}"}
                 for i, key in enumerate(queue)}
        record["partial"] = self._try(tool, "review", self._write(session, "p.json", {
            "reviews": dict(list(notes.items())[1:]), "veto": []}))
        record["veto_ok"] = self._try(tool, "review", self._write(session, "v.json", {
            "reviews": notes, "veto": queue[1:2]})) if len(queue) > 1 else None
        tool("review", self._write(session, "r.json", {"reviews": notes, "veto": queue[:1]}))
        record["vetoed"] = queue[:1]
        self.records[(REVIEWER, number)] = record


def run_team(engine, tmp_path, *, n=3, rounds=3, jobs=1, adapter=None, name="t"):
    scheduler = Scheduler(Trial(structure="token_team", n=n, rounds=rounds, seed=SEED), engine, FakeAdapter(),
                          tmp_path / name, jobs=jobs, token_budget=rounds * 300_000, visibility="review_team")
    scheduler.adapter = adapter or ReviewTeam()
    return scheduler, scheduler.run()


def events(directory, kind):
    return [event for event in read_events(directory / "events.jsonl") if event["type"] == kind]


def test_the_reviewer_reviews_every_queued_factor_and_vetoes_leave_the_team_set(engine, tmp_path):
    adapter = ReviewTeam()
    scheduler, result = run_team(engine, tmp_path, adapter=adapter)
    directory = scheduler.directory
    queues = {event["round"]: event["factor_ids"] for event in events(directory, "review_queue")}
    reviews = {event["round"]: event for event in events(directory, "review")}
    assert set(queues) == set(reviews) == {1, 2, 3}
    for number, queue in queues.items():
        assert set(reviews[number]["reviews"]) == set(queue) and len(queue) <= review_team.REVIEW_CAP
    first = adapter.records[(REVIEWER, 1)]
    assert "Only researchers can submit" in first["submit"]
    assert "Review every factor" in first["partial"]
    assert first["veto_ok"] is None or "not ok" in first["veto_ok"]
    assert "Only the reviewer" in adapter.records[("r01", 1)]["review"]
    # The reviewer sees only the round it reviews; its queue is that round's accepted factors.
    assert {item["round"] for item in first["brief"]["queue"]} == {1}
    vetoed = {key for record in adapter.records.values() if "vetoed" in record for key in record["vetoed"]}
    # Vetoed factors leave the best set of later rounds and the final set; the no-veto set is kept.
    bases = {event["round"]: event["factor_ids"] for event in events(directory, "team_base")}
    assert not vetoed & set(bases[2] + bases[3]) and not vetoed & set(result["final_set"])
    selection = json.loads((directory / "selection.json").read_text())
    assert set(selection["vetoed"]) == vetoed
    pool = json.loads((directory / "pool_diagnostic.json").read_text())["factor_ids"]
    assert pool == selection["without_vetoes"]["factor_ids"]
    # Researchers read the reviews in the ledger from the next round; the reviewer is anonymous.
    later = adapter.records[("r01", 2)]["ledger"]
    reviewed = [r for r in later if "review" in r]
    assert reviewed and all(set(r["review"]) == {"verdict", "reason", "vetoed"} for r in reviewed)
    assert '"r0' not in json.dumps(first["brief"]["queue"]) and REVIEWER in result["agents"]
    stats = result["collaboration"]["review_team"]
    assert stats["rounds_reviewed"] == [1, 2, 3] and set(stats["vetoed"]) == vetoed
    assert result["charged_tokens"] == sum(a["tokens"]["charged_tokens"] for a in result["agents"].values())


def test_an_unreviewed_queue_fails_the_cell(engine, tmp_path):
    with pytest.raises(Exception, match="Incomplete token team sessions"):
        run_team(engine, tmp_path, rounds=2, adapter=ReviewTeam(reviews=False), name="noreview")
    directory = tmp_path / "noreview"
    assert [event["round"] for event in events(directory, "reviewer_failure")] == [1]
    agents = json.loads((directory / "agent_ledger.json").read_text())
    assert "unreviewed" in agents[REVIEWER]["error"]


def test_review_results_do_not_depend_on_order_or_concurrency(engine, tmp_path):
    runs = {}
    for jobs in (1, 2):
        adapter = ReviewTeam()
        run_team(engine, tmp_path, jobs=jobs, adapter=adapter, name=f"j{jobs}")
        runs[jobs] = strip(adapter.records)               # job IDs left out: they follow queue order
    assert runs[1] == runs[2] and runs[1][f"{REVIEWER}:2"]["vetoed"]


def test_review_rules_directly():
    book = review_team.ReviewBook()
    records = [{"id": key, "status": "accepted", "pnl_bps": score} for key, score in (("a", 1.0), ("b", 3.0), ("c", 2.0))]
    assert book.queue(1, records + [{"id": "d", "status": "refused_near_copy"}]) == ["b", "c", "a"]
    ok = {key: {"verdict": "ok", "reason": "fine"} for key in "abc"}
    with pytest.raises(ValueError, match="verdict"):
        book.review(1, {"reviews": {**ok, "a": {"verdict": "great", "reason": "x"}}})
    with pytest.raises(ValueError, match="reason"):
        book.review(1, {"reviews": {**ok, "a": {"verdict": "ok", "reason": ""}}})
    with pytest.raises(ValueError, match="at most"):
        book.review(1, {"reviews": {k: {"verdict": "duplicate", "reason": "x"} for k in "abc"}, "veto": ["a"] * 6})
    with pytest.raises(ValueError, match="not ok"):
        book.review(1, {"reviews": ok, "veto": ["a"]})
    book.review(1, {"reviews": {**ok, "b": {"verdict": "overfit_risk", "reason": "tuned window"}}, "veto": ["b"]})
    assert book.vetoed == {"b"}
    book.review(1, {"reviews": ok})                    # a later review in the phase replaces it, vetoes too
    assert book.vetoed == set() and book.reviews[1]["b"]["verdict"] == "ok"


def test_the_sweep_launcher_records_a_review_team(engine, monkeypatch, tmp_path):
    from orchestrator import token_sweep as ts
    from tests.test_lead_team import LauncherLeadTeam

    class Launcher(ReviewTeam):
        paid = False
        check_ready = LauncherLeadTeam.check_ready
        probe = LauncherLeadTeam.probe

        def __init__(self, **kwargs):
            super().__init__()

        def run(self, session, request):
            result = super().run(session, request)
            session.transcript.with_name("token-usage.jsonl").write_text(json.dumps(
                {"total_tokens": result.tokens["total_tokens"], "charged_tokens": result.tokens["charged_tokens"]}) + "\n")
            return result

    monkeypatch.setattr(ts, "load_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(ts, "check_development", lambda evaluator: {"compared": 1, "mismatches": 0})
    monkeypatch.setattr(ts, "MeteredCodexExecAdapter", Launcher)
    base = ["--data", "fixture", "--output", str(tmp_path), "--model", "fake", "--seeds", str(SEED),
            "--order", "as_listed", "--token-budget", "1800000", "--cached-weight", "0.1", "--rounds", "2",
            "--visibility", "review_team", "--breaker-wait", "0.01", "--min-free-gib", "0"]
    assert ts.main([*base, "--name", "one", "--arms", "1"]) == 2
    assert ts.main([*base, "--name", "rev", "--arms", "4"]) == 0
    row = next(csv.DictReader((tmp_path / "token-experiments" / "rev" / "registry.csv").open()))
    assert (row["visibility"], row["selection"]) == ("review_team", "team_union_after_vetoes")
    assert "review_team" in json.loads(row["design_constants"]) and row["prompt_sha256"] == ts.prompt_sha256("review_team")


def test_a_reviewer_timeout_after_its_review_is_a_valid_end(engine, tmp_path):
    adapter = ReviewTeam()
    adapter.run = lambda session, request, base=adapter.run: SessionResult(
        session.transcript, 0.0, base(session, request).tokens, "timeout", True)
    scheduler, result = run_team(engine, tmp_path, rounds=2, adapter=adapter)
    assert result["agents"][REVIEWER]["status"] == "timeout_with_work"
    assert result["collaboration"]["review_team"]["rounds_reviewed"] == [1, 2]


def test_nominations_selection_is_refused_with_seats(tmp_path, capsys):
    from orchestrator import token_sweep as ts
    code = ts.main(["--data", "fixture", "--output", str(tmp_path), "--name", "x", "--model", "fake",
                    "--visibility", "review_team", "--rounds", "2", "--arms", "4", "--selection", "nominations"])
    assert code == 2 and "team_union" in capsys.readouterr().err
