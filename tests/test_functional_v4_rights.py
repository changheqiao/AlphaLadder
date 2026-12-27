"""Functional V4: the positive and second-look queues share the same real gate."""
from contextlib import contextmanager
import json

import pytest

from functional_v3.host.broker import FocusBroker
from functional_v4.host.rights import ReviewPipeline, ReviewRights, review_queue
from orchestrator.events import read_events
from orchestrator.org import template
from orchestrator.org.rules import Rules
from orchestrator.org.scripted import noise
from tests.test_rolling_broker import idea, session, team


class Broker(ReviewRights, FocusBroker):
    pass


def report(result="fail", *, integrity="clear", marginal="positive", statistics="weak"):
    return dict(result=result, integrity=integrity, hypothesis="contradicted", statistics=statistics,
                marginal=marginal, note="The original hypothesis failed on all folds. Check timing.")


@contextmanager
def scored_team(tmp_path, engine, size):
    """Pass real implementation jobs through the broker on synthetic development data."""
    with team(tmp_path, engine, broker_type=Broker, budget_policy="rolling", shared_runtime=True) as broker:
        with session(broker, "r01", label="proposer") as token:
            broker.call(token, "handover", {"ideas": [idea(i) for i in range(size)]})
        broker.close_step("idea", 1)
        salt = 0
        for agent in broker.open_step("code", 1):
            with session(broker, agent, label=f"coder-{agent}") as token:
                for row in broker.seat_brief(agent)["inbox"]:
                    salt += 1
                    job = broker.call(token, "submit", dict(source=noise(salt), name="test", item=row["item"],
                                                             why="seeded fixture"))["job"]
                    broker.jobs[job][1].result(timeout=30)
        broker.close_step("code", 1)
        broker.open_step("test", 1)
        assert sum(len(broker.pipeline.factors(a)) for a in ("r05", "r06")) == size
        yield broker


def vote(key, decision):
    return {"votes": {key: {"vote": decision, "reason": "Confirmed the independent check on the fixture."}}}


def test_ranking_limits_and_missing_are_deterministic():
    scores = {str(n): n for n in range(16)}
    reports = {k: report(marginal="nonpositive") for k in scores if k != "15"}
    reports.update({"0": report(), "1": report(marginal="unknown"), "2": report(statistics="strong"),
                    "3": report("pass"), "4": report(integrity="defect")})
    expected = dict(passed=["3"], reconsider=["2", "0", "1", "14", "13", "12", "11", "10"],
                    excluded=["4"], deferred=["9", "8", "7", "6", "5"], missing=["15"])
    assert review_queue(scores, reports) == review_queue(scores, dict(reversed(reports.items()))) == expected
    with pytest.raises(ValueError, match="without a score"):
        review_queue({}, reports)
    with pytest.raises(ValueError, match="defect"):
        review_queue(scores, {"4": report(result="pass", integrity="defect")})


def test_bounded_second_looks_at_every_workload():
    rules = Rules(template.load("functional"))
    # Solo scores separate the failures from the passes. Neither group may
    # crowd out the other or skew the second-look burden toward one judge.
    for n in range(81):
        scores = {str(i): i for i in range(n)}
        for failed in range(n + 1):
            pipeline = ReviewPipeline(rules, rolling=True)
            reports = {k: report("fail" if v < failed else "pass") for k, v in scores.items()}
            plan = review_queue(scores, reports)
            keys = plan["reconsider"] + plan["passed"]
            assert len(plan["reconsider"]) == min(8, failed)
            assert len(plan["passed"]) == n - failed
            pipeline.review_priority = {k: -i for i, k in enumerate(keys)}
            pipeline.arrivals["validation"] = [{"kind": "factor", "id": k, "from": "r05"} for k in sorted(keys)]
            assert not pipeline.open_step("validation", scores.__getitem__)
            for i, agent in enumerate(("r07", "r08")):
                box = pipeline.factors(agent)
                assert box == keys[i::2]
                assert len(set(box) & set(plan["reconsider"])) <= 4


@pytest.mark.parametrize("fault", [dict(integrity="maybe"), dict(hypothesis=False), dict(marginal=None),
                                   dict(statistics=""), dict(result="pass", integrity="defect"),
                                   dict(note=" "), dict(override=True)])
def test_malformed_batch_is_atomic(tmp_path, engine, fault):
    with scored_team(tmp_path, engine, 3) as b, session(b, "r05", label="t") as token:
        a, c = b.pipeline.factors("r05")
        with pytest.raises(ValueError):
            b.call(token, "handover", {"results": {a: report("pass"), c: report() | fault}})
        assert not b.pipeline.filed and not b.pipeline.arrivals["validation"] and not b._v4_reports
        assert not any(e["type"] == "v4_test_evidence" for e in read_events(b.directory / "events.jsonl"))


def test_defect_requires_source_and_missing_does_not_join(tmp_path, engine):
    with scored_team(tmp_path, engine, 2) as b:
        a, c = (b.pipeline.factors(agent)[0] for agent in ("r05", "r06"))
        with session(b, "r05", label="t") as token:
            payload = {"results": {a: report(integrity="defect")}}
            with pytest.raises(ValueError, match="source"):
                b.call(token, "handover", payload)
            b.call(token, "context", {"key": a, "source": True})
            b.call(token, "handover", {"results": {a: report("pass")}})
            b.call(token, "handover", payload)
        b.close_step("test", 1)
        assert not b.open_step("validation", 1)
        assert not b.gate.queues[1]
        events = list(read_events(b.directory / "events.jsonl"))
        queue, = (e for e in events if e["type"] == "v4_review_queue")
        assert queue["excluded"] == [a] and queue["missing"] == [c]
        assert all(e["results"][a]["source_session"] == "t" for e in events if e["type"] == "v4_test_evidence")


def test_independent_override_requires_returned_job_and_preserves_feedback(tmp_path, engine):
    with scored_team(tmp_path, engine, 4) as b:
        for seat in ("r05", "r06"):
            with session(b, seat, label=seat) as token:
                a, c = b.pipeline.factors(seat)
                b.call(token, "handover", {"results": {a: report(), c: report("pass", integrity="unknown")}})
        b.close_step("test", 1)
        assert b.open_step("validation", 1) == ("r07", "r08")
        other = b.pipeline.factors("r08")[0]
        contested, regular = b.seat_brief("r07")["inbox"]
        assert contested["contested"] and not regular["contested"] and "source" not in contested
        assert contested["stages"][0]["result"] == "fail" and contested["evidence"]["marginal"] == "positive"
        key = contested["id"]
        with session(b, "r07", label="review") as token:
            with pytest.raises(ValueError, match="assigned"):
                b.call(token, "context", {"key": other, "source": True})
            with pytest.raises(ValueError, match="queue"):
                b.call(token, "vote", vote(other, "approve"))
            with pytest.raises(ValueError, match="source"):
                b.call(token, "vote", vote(regular["id"], "approve"))
            with pytest.raises(ValueError, match="source"):
                b.call(token, "vote", vote(key, "reject"))
            row = b.call(token, "context", {"key": key, "source": True})
            assert row["source"] and row["contested"] and row["evidence"] == contested["evidence"]
            job = b.call(token, "evaluate", {"ids": [key]})["job"]
            b.jobs[job][1].result(timeout=30)
            with pytest.raises(ValueError, match="qr-evaluate"):
                b.call(token, "vote", vote(key, "approve"))
            assert b.call(token, "job", {"job": job})["status"] == "done"
        # A later turn of the same validator may cite that evidence.
        with session(b, "r07", label="resume") as token:
            first = b.seat_brief("r07")["inbox"][0]
            assert first["review_job"] == job and first["source_session"] == "review"
            b.call(token, "vote", vote(key, "approve"))
            b.call(token, "vote", vote(regular["id"], "reject"))
        with session(b, "r08", label="peer") as token:
            with pytest.raises(PermissionError):
                b.call(token, "job", {"job": job})
            b.call(token, "context", {"key": other, "source": True})
            with pytest.raises(ValueError, match="qr-evaluate"):
                b.call(token, "vote", vote(other, "approve"))
            b.call(token, "vote", vote(other, "reject"))
        b.close_step("validation", 1)
        b.finish_round()
        b.close_gate(1)
        assert set(b.eligible()) == {key}
        assert b.gate.results[1][other]["result"] == "rejected"
        assert not b.gate.results[1][b.pipeline.factors("r08")[1]]["reviewed"]
        feedback = json.loads((b.directory / "feedback/round-01/r01.json").read_text())
        factor, = (f for item in feedback.values() for f in item["factors"] if f["factor_id"] == key)
        assert factor["stages"][0]["result"] == "fail" and factor["test_evidence"] == contested["evidence"]
        assert factor["gate"] == "joined" and factor["validation"]["vote"] == "approve"
        events = list(read_events(b.directory / "events.jsonl"))
        reconsidered = [e for e in events if e["type"] == "v4_reconsideration"]
        assert [(e["agent"], e["factor_id"], e["job"]) for e in reconsidered] == [
            ("r07", key, job), ("r08", other, None)]
        b.open_round(2)
        assert b._my_ideas("r01") and b._my_ideas("r02") == []
