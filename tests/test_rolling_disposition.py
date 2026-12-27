"""Close a rolling code item only on two verified, item-bound duplicate screens."""
import json
from threading import Event

import pytest

from baselines.factors import TEN_FACTORS
from orchestrator import tools, trajectory
from orchestrator.adapter import SessionResult
from orchestrator.events import read_events
from orchestrator.org.scripted import ScriptedOrg, noise
from tests.test_rolling import run_team
from tests.test_rolling_broker import idea, session, team


def open_code(broker, count=4):
    with session(broker, "r01") as token:
        ideas = [idea(f"{broker.round}-{i}") for i in range(count)]
        items = broker.call(token, "handover", {"ideas": ideas})["items"]
    broker.close_step("idea", broker.round)
    broker.open_step("code", broker.round)
    return items


@pytest.fixture
def coding(tmp_path, engine, monkeypatch):
    with team(tmp_path, engine, budget_policy="rolling") as broker:
        open_code(broker)
        # Keep the broker's job queue and result retrieval. No model or data store is needed.
        def screen(source, days):
            return {"summary": {"days": 392}, "values": None, "positions": None}

        def similarity(source, *args):
            if source == noise(0):
                return {}
            corr = {noise(1): .70, noise(2): .700485, noise(3): .717, noise(4): .60,
                    noise(5): float("nan")}.get(source, .87)
            return {"max_abs_corr_seen": corr}

        monkeypatch.setattr(broker.compute, "quick", screen)
        monkeypatch.setattr(broker, "_similar", similarity)
        yield broker


def quick(broker, token, item, salt):
    payload = {"source": noise(salt)}
    if item:
        payload["item"] = item
    job = broker.call(token, "quick", payload)["job"]
    broker.jobs[job][1].result(timeout=5)
    return job


def stop(item, *jobs, reason="Both constructions reproduce an existing signal."):
    return {"stopped": {item: {"jobs": list(jobs), "reason": reason}}}


def test_real_tools_close_the_step_across_sessions_without_submitting(coding, tmp_path):
    broker, a, b = coding, "i1-r01-2", "i1-r01-4"
    with session(broker, "r04") as token:
        checks = []
        for salt in (2, 3):
            file = tmp_path / f"v{salt}.py"
            file.write_text(noise(salt))
            receipt = tools.run_tool(["quick", str(file), "--item", a, "--no-wait"],
                                     lambda action, data: broker.call(token, action, data))
            assert receipt["item"] == a
            checks.append(receipt["job"])
        for job in checks:
            broker.jobs[job][1].result(timeout=5)
        assert broker.step_progress("r04") == 0
    with session(broker, "r04") as token:
        # The broker can authenticate an earlier screen. General job reads remain session-only.
        with pytest.raises(PermissionError):
            broker.call(token, "job", {"job": checks[0]})
        path = tmp_path / "stopped.json"
        path.write_text(json.dumps(stop(a, *checks)))
        result = tools.run_tool(["handover", str(path)], lambda action, data: broker.call(token, action, data))
        assert [r["max_abs_corr_seen"] for r in result["stopped"][a]["evidence"]] == [.700485, .717]
        assert broker.step_progress("r04") == 1 and broker.step_work_left("r04")
        brief = broker.seat_brief("r04")
        assert brief["items_taken_this_round"] == [a] and brief["stopped_this_round"] == result["stopped"]
        assert broker.seat_brief("r03")["stopped_this_round"] == {}
        jobs = [quick(broker, token, b, i) for i in (6, 7)]
        broker.call(token, "handover", stop(b, *jobs))
        assert broker.step_progress("r04") == 2 and not broker.step_work_left("r04")
        assert not broker.step_at_capacity("r04")
        assert broker.seat_brief("r04")["factor_slots_remaining"] == brief["factor_slots_remaining"]
        for action, data in (("handover", stop(a, *checks)), ("handover", {"back": {a: "why"}}),
                             ("quick", {"item": a, "source": noise(8)}), ("submit", {"item": a})):
            with pytest.raises(ValueError, match="unhandled|stopped"):
                broker.call(token, action, data)
        assert broker.step_progress("r04") == 2
    assert not broker.step_jobs and not broker.submits
    broker.close_step("code", 1)
    for stage in ("test", "validation"):
        assert broker.open_step(stage, 1) == ()
        broker.close_step(stage, 1)
    broker.finish_round()
    broker.close_gate(1)
    stats = broker.org_stats()["pipeline"]
    assert stats["ideas_stopped"] == 2 and stats["ideas_taken_up"] == stats["factors_scored"] == 0
    assert broker.manager_brief("lead1", "direct")["pipeline"]["1"]["ideas_stopped"] == 2
    events = list(read_events(broker.directory / "events.jsonl"))
    stops = [e for e in events if e["type"] == "handover" and e["kind"] == "stopped"]
    assert len(stops) == 2 and stops[0]["stopped"] == result["stopped"]
    assert trajectory.HANDOVERS[stops[0]["kind"]] == "reallocate_pivot"
    assert [e["job"] for e in events if e["type"] == "quick_item" and e["item"] == a] == checks
    broker.open_round(2)
    broker.open_step("idea", 2)
    new = open_code(broker)[1]
    with session(broker, "r04") as token:
        assert broker.step_progress("r04") == 0 and broker.seat_brief("r04")["stopped_this_round"] == {}
        with pytest.raises(ValueError, match="this round"):
            broker.call(token, "handover", stop(new, *checks))


@pytest.mark.parametrize("salt", [0, 1, 4, 5])
def test_verified_threshold_and_atomic_batch_refusal(coding, salt):
    broker, a, b = coding, "i1-r01-1", "i1-r01-3"
    with session(broker, "r03") as token:
        good = stop(a, quick(broker, token, a, 6), quick(broker, token, a, 7))
        bad = stop(b, quick(broker, token, b, 8), quick(broker, token, b, salt))
        with pytest.raises(ValueError, match="max_abs_corr_seen > 0.7"):
            broker.call(token, "handover", {"stopped": {**good["stopped"], **bad["stopped"]}})
        bad["stopped"][b]["max_abs_corr_seen"] = .99
        with pytest.raises(ValueError, match="jobs and reason only"):
            broker.call(token, "handover", bad)
        assert not broker.seat_brief("r03")["stopped_this_round"] and broker.step_progress("r03") == 0
        assert broker.call(token, "handover", good)["accepted"]
    errors = [r["reason"] for r in read_events(broker.directory / "events.jsonl") if r["type"] == "rejected"]
    assert len(errors) == 2 and b in errors[0]


def test_jobs_must_be_bound_to_this_seat_and_item_and_factors_cannot_be_recycled(coding):
    broker, a, b = coding, "i1-r01-1", "i1-r01-3"
    with session(broker, "r04") as other:
        foreign = quick(broker, other, "i1-r01-2", 11)
        with pytest.raises(ValueError, match="handed to you"):
            quick(broker, other, a, 10)
    with session(broker, "r05") as wrong_role:
        with pytest.raises(ValueError, match="step is not open"):
            broker.call(wrong_role, "handover", stop(a, "one", "two"))
    with session(broker, "r03") as token:
        first = quick(broker, token, a, 6)
        second = quick(broker, token, a, 7)
        for bad in (foreign, quick(broker, token, None, 10), quick(broker, token, b, 6), "missing"):
            with pytest.raises(ValueError, match="your own qr-quick"):
                broker.call(token, "handover", stop(a, first, bad))
        for payload in (stop(a, first), stop(a, first, first), stop(a, first, second, reason=" "),
                        stop(a, first, second, reason="x" * 1001), stop(a, first, second) | {"back": {a: "why"}}):
            with pytest.raises(ValueError):
                broker.call(token, "handover", payload)
        with pytest.raises(ValueError, match="distinct implementations"):
            broker.call(token, "handover", stop(a, first, quick(broker, token, a, 6)))
        good = stop(a, first, second)
        recycled = stop(b, quick(broker, token, b, 7), quick(broker, token, b, 8))
        with pytest.raises(ValueError, match="distinct implementations"):
            broker.call(token, "handover", {"stopped": {**good["stopped"], **recycled["stopped"]}})
        broker.call(token, "handover", good)
        with pytest.raises(ValueError, match="reuse"):
            broker.call(token, "handover", recycled)
        assert broker.step_progress("r03") == 1


def test_pending_or_failed_jobs_do_not_count(coding, monkeypatch):
    broker, item, release = coding, "i1-r01-1", Event()
    with session(broker, "r03") as token:
        first = quick(broker, token, item, 6)

        def fail(*args):
            release.wait(5)
            raise ValueError("test failure")

        monkeypatch.setattr(broker.compute, "quick", fail)
        second = broker.call(token, "quick", {"source": noise(8), "item": item})["job"]
        try:
            with pytest.raises(ValueError, match="pending"):
                broker.call(token, "handover", stop(item, first, second))
        finally:
            release.set()
        assert broker.jobs[second][1].exception(timeout=5)
        with pytest.raises(ValueError, match="did not succeed"):
            broker.call(token, "handover", stop(item, first, second))
        assert broker.step_progress("r03") == 0 and broker.step_work_left("r03")


def test_fixed_code_seats_do_not_gain_a_stop_action(tmp_path, engine):
    with team(tmp_path, engine) as broker:
        item = open_code(broker)[0]
        with session(broker, "r03") as token:
            with pytest.raises(ValueError, match="rolling code seats"):
                broker.call(token, "handover", stop(item, "a", "b"))
            with pytest.raises(ValueError, match="rolling code seats"):
                quick(broker, token, item, 1)
        assert broker.step_work_left("r03")
        assert "ideas_stopped" not in broker.org_stats()["pipeline"]


def test_scripted_code_seat_stops_with_tokens_left_and_no_empty_continuation(tmp_path, engine):
    """Use real quick scores on the synthetic fixture and exercise the scheduler and replay."""
    class Screened(ScriptedOrg):
        def _stage_worker(self, session, tool, number, first, salt):
            if session.agent != "r04":
                return super()._stage_worker(session, tool, number, first, salt)
            assert first
            a, b = (row["item"] for row in session.brief["org"]["inbox"])
            written = self._submit(session, tool, "candidate", salt, "--item", a, fields=False)
            assert "result" in written
            jobs = []
            for name in ("overnight_gap", "return_30m"):
                path = self._write(session, f"{name}.py", TEN_FACTORS[name])
                jobs.append(tool("quick", path, "--item", b, "--no-wait")["job"])
            assert tool("wait", *jobs)["status"] == "done"
            return tool("handover", self._write(session, "stop.json", stop(b, *jobs)))

        def run(self, session, request):
            result = super().run(session, request)
            if session.agent == "r04":
                return SessionResult(session.transcript, 0, {"total_tokens": 75_000}, "ok", True)
            return result

    seats = Screened(ideas=2, votes=lambda _, ids: {k: {"vote": "approve", "reason": "test"} for k in ids})
    path = tmp_path / "screened"
    result, events = run_team(engine, path, seats, False)
    assert result["agents"]["r04"]["tokens"]["sessions"] == 2
    stops = [e for e in events if e["type"] == "rolling_stop" and e["agent"] == "r04"]
    assert len(stops) == 2
    for row in stops:
        assert row["reason"] == "work_complete" and row["completed"] == 2 and row["remaining"] > 250_000
    decisions = [r for _, r in trajectory.read_jsonl(path / trajectory.FILE)
                 if r["kind"] == "decision" and r["event"] == "handover" and r["payload"]["kind"] == "stopped"]
    assert len(decisions) == 2 and all(d["decider"] == "r04" for d in decisions)
