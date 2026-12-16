"""L3 shared_ledger: every submission recorded by the harness, accepted or refused, with a verdict
by fixed rule; the novelty gate refuses near-copies of the round-open library and the baseline;
records follow the snapshot rule and are anonymous. Earlier designs are unchanged."""
import hashlib
import json

import pytest

from baselines.factors import TEN_FACTORS
from orchestrator import ledger
from orchestrator import token_sweep as ts
from orchestrator.adapter import FakeAdapter, SessionResult
from orchestrator.scheduler import Scheduler, Trial
from orchestrator.token_sweep import PROTOCOL_SEEDS

SEED = PROTOCOL_SEEDS[0]


def noise(salt, scale=1.0):
    """A deterministic pseudo-random factor, nearly uncorrelated with the baseline and other salts."""
    return (f"def factor(day):\n    out = {{}}\n    for t in day.universe():\n        h = {salt}\n"
            f"        for c in day.date + t:\n            h = (h * h + ord(c) * 7919 + {salt}) % 1000003\n"
            f"        out[t] = {scale} * float(h % 1000)\n    return out\n")


class LedgerTeam(FakeAdapter):
    """Each session submits a fresh factor, then a near-copy of the team's library (from round 2)
    and one of the baseline, and reads the ledger."""
    paid = True

    def __init__(self, hypothesis=True):
        super().__init__(self._script)
        self.records, self.hypothesis = {}, hypothesis

    def _submit(self, session, tool, name, source, family="other"):
        path = session.workdir / f"{name}.py"
        path.write_text(source)
        extra = ["--hypothesis", f"{name} should rank stocks", "--family", family] if self.hypothesis else []
        return tool("submit", str(path), "--name", name, "--why", "Fixture.", *extra, "--wait")

    def _script(self, session, tool):
        session.report_tokens({"total_tokens": 1})
        number = session.brief["round"]["number"]
        salt = int(session.agent[1:]) * 100 + number
        record = {"brief_ledger": session.brief["team"].get("ledger"),
                  "fresh": self._submit(session, tool, f"n{salt}", noise(salt), "volatility")}
        record["baseline_copy"] = self._submit(session, tool, f"b{salt}", TEN_FACTORS["size"] + f"\n# {salt}\n")
        team = [row for row in session.brief["team"]["factors"] if "source" in row]
        if team:
            record["team_copy"] = self._submit(session, tool, f"c{salt}", team[0]["source"].replace(
                "float(h % 1000)", "2.0 * float(h % 1000)"))
        record["ledger"] = tool("ledger")["records"]
        record["failed"] = tool("ledger", "--verdict", "failed")["records"]
        self.records[(session.agent, number)] = record
        tool("select", record["fresh"]["factor_id"])

    def run(self, session, request):
        super().run(session, request)
        used = session.soft_budget or session.token_budget
        return SessionResult(session.transcript, 0.0, {"total_tokens": used, "charged_tokens": used}, "token_budget", True)


def run_team(engine, tmp_path, *, n=2, rounds=3, jobs=1, adapter=None, name="t", visibility="shared_ledger"):
    scheduler = Scheduler(Trial(structure="token_team", n=n, rounds=rounds, seed=SEED), engine, FakeAdapter(),
                          tmp_path / name, jobs=jobs, token_budget=rounds * 300_000, visibility=visibility)
    scheduler.adapter = adapter or LedgerTeam()
    return scheduler, scheduler.run()


def strip(records):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k != "job"}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    return json.loads(json.dumps({f"{a}:{n}": clean(v) for (a, n), v in records.items()}, sort_keys=True))


def test_every_submission_is_recorded_with_a_rule_verdict_and_near_copies_are_refused(engine, tmp_path):
    adapter = LedgerTeam()
    scheduler, result = run_team(engine, tmp_path, adapter=adapter)
    first = adapter.records[("r01", 1)]
    assert first["fresh"]["status"] == "done"
    assert first["baseline_copy"]["status"] == "failed" and "novelty gate" in first["baseline_copy"]["error"]
    later = adapter.records[("r02", 2)]
    assert "novelty gate" in later["team_copy"]["error"] and "team factor" in later["team_copy"]["error"]
    stats = result["collaboration"]["ledger"]
    # Two rounds of 2 agents x (fresh, baseline copy) plus team copies from round 2: all recorded.
    assert stats["records"] == sum(2 + ("team_copy" in r) for r in adapter.records.values())
    assert stats["refused_near_copy"] == sum(1 + ("team_copy" in r) for r in adapter.records.values())
    statuses = {r["status"] for r in later["ledger"]}
    assert {"accepted", "refused_near_copy"} <= statuses
    assert all(r["verdict"] == "failed" for r in later["ledger"] if r["status"] != "accepted")
    for r in later["ledger"]:
        if r["status"] == "accepted":
            assert r["verdict"] == ledger.verdict({"pnl_bps": r["pnl_bps"], "se_bps": r["se_bps"],
                                                   **({"marginal": {"marginal_bps": r["marginal_bps"],
                                                                    "t": r["marginal_bps"] / r["marginal_se_bps"]}}
                                                      if r.get("marginal_bps") is not None else {})})


def test_records_follow_the_snapshot_rule_and_are_anonymous(engine, tmp_path):
    adapter = LedgerTeam()
    run_team(engine, tmp_path, adapter=adapter)
    assert adapter.records[("r02", 1)]["ledger"] == [] and adapter.records[("r02", 1)]["brief_ledger"]["records"] == 0
    second = adapter.records[("r02", 2)]
    assert {r["round"] for r in second["ledger"]} == {1}             # nothing from the current round
    assert {r["by"] for r in second["ledger"]} == {"you", "teammate"}
    assert '"r0' not in json.dumps(second["ledger"]) and '"agent"' not in json.dumps(second["brief_ledger"])
    assert second["failed"] and all(r["verdict"] == "failed" for r in second["failed"])


def test_ledger_results_do_not_depend_on_order_or_concurrency(engine, tmp_path):
    runs = {}
    for jobs in (1, 2):
        adapter = LedgerTeam()
        run_team(engine, tmp_path, jobs=jobs, adapter=adapter, name=f"j{jobs}")
        runs[jobs] = strip(adapter.records)
    assert runs[1] == runs[2] and runs[1]["r02:3"]["ledger"]


def test_the_ledger_digest_has_a_fixed_size_whatever_the_team(engine, tmp_path):
    keys = {}
    for n in (2, 3):
        adapter = LedgerTeam()
        run_team(engine, tmp_path, n=n, adapter=adapter, name=f"n{n}")
        digest = adapter.records[("r01", 3)]["brief_ledger"]
        assert len(digest["recent_failed"]) <= ledger.DIGEST_FAILED
        keys[n] = (set(digest), {family: set(v) for family, v in digest["counts"].items()})
    assert keys[2] == keys[3] and set(keys[2][1]) == set(ledger.FAMILIES)


def failure(engine, tmp_path, name, **kwargs):
    """Run a team expected to fail; return each agent's recorded error."""
    with pytest.raises(Exception, match="Incomplete token team sessions"):
        run_team(engine, tmp_path, rounds=2, name=name, **kwargs)
    return {agent: entry.get("error", "") for agent, entry in
            json.loads((tmp_path / name / "agent_ledger.json").read_text()).items()}


def test_a_submission_without_hypothesis_or_family_is_refused(engine, tmp_path):
    errors = failure(engine, tmp_path, "nohyp", adapter=LedgerTeam(hypothesis=False))
    assert "--hypothesis" in errors["r01"]


def test_earlier_designs_keep_their_prompt_and_constants(engine, tmp_path):
    """Pinned at f565d82: L0 to L2 prompts and constants, so existing cells keep their ids."""
    assert ts.prompt_sha256() == ts.prompt_sha256("shared_board") == (
        "711e7469ddfb3b19c43d385361f1e60a62590e75f8984454019acc15efbecb02")
    for visibility in ("isolated", "shared_library", "shared_board"):
        assert hashlib.sha256(ts.design_constants(visibility).encode()).hexdigest()[:12] == "211a7d4b2a3b"
    assert ts.prompt_sha256("shared_ledger") != ts.prompt_sha256()
    assert "ledger" in json.loads(ts.design_constants("shared_ledger"))
    # L2 has no ledger tool, and its submissions need no hypothesis (no gate either).
    errors = failure(engine, tmp_path, "l2", adapter=LedgerTeam(hypothesis=False), visibility="shared_board")
    assert "not part of this design" in errors["r01"]


def test_the_verdict_rule_on_fixed_numbers():
    assert ledger.verdict({"pnl_bps": 1.0, "se_bps": 1.0, "marginal": {"marginal_bps": 0.5, "t": 0.5}}) == "failed"
    assert ledger.verdict({"pnl_bps": 0.1, "se_bps": 1.0, "marginal": {"marginal_bps": 1.5, "t": 1.5}}) == "supported"
    assert ledger.verdict({"pnl_bps": 3.0, "se_bps": 1.0}) == "supported"          # no team set yet
    assert ledger.verdict({"pnl_bps": 1.0, "se_bps": 1.0}) == "failed"
    assert ledger.verdict({"pnl_bps": 3.0, "se_bps": 1.0, "marginal": {"note": "already in the team's best set"}}) == "supported"
    assert ledger.verdict(None) == "failed"


class Duplicates(LedgerTeam):
    """Round 1: r01 submits a factor and a rescaled copy of it; r02 submits the same factor again."""

    def _script(self, session, tool):
        session.report_tokens({"total_tokens": 1})
        number = session.brief["round"]["number"]
        if number == 1:
            self._submit(session, tool, f"a-{session.agent}", noise(4242))
            if session.agent == "r01":
                self._submit(session, tool, "a-scaled", noise(4242, scale=3.0))
        record = {"ledger": tool("ledger")["records"]}
        self.records[(session.agent, number)] = record


def test_same_round_near_copies_are_marked_at_round_close(engine, tmp_path):
    adapter = Duplicates()
    _, result = run_team(engine, tmp_path, rounds=2, adapter=adapter)
    records = adapter.records[("r01", 2)]["ledger"]
    marked = [r for r in records if "same_round_duplicate_of" in r]
    assert len(records) == 3 and len(marked) == 2 and all(r["verdict"] == "failed" for r in marked)
    assert result["collaboration"]["ledger"]["same_round_duplicates"] == 2
