"""Synthetic Lab receipts, including a round with no seminar and an inconclusive report."""
import json

import pytest

from lab_v2.host.audit import WORKERS, report
from lab_v2.host.meeting import Meeting
from orchestrator.events import Events
from qrbase.artifacts import write_json


@pytest.fixture
def receipts(tmp_path):
    root = tmp_path / "trial"
    root.mkdir()
    log = Events(root).log
    meta = dict(rounds=2, adapter="LabScripted")
    write_json(root / "trial.json", meta)
    log("trial_started", **meta)
    m = Meeting(WORKERS)
    count = 0
    advice = {a: f"Study {a}" for a in WORKERS}

    def session(agent, phase, payload=None):
        nonlocal count
        count += 1
        actor = dict(agent=agent, phase=phase, round=m.round - int(phase == "direct"))
        label = f"session-{count}"
        log("session_started", session=label, **actor)
        folder = root / "sessions" / label
        proof = None
        if phase == "direct":
            brief = dict(previous_feedback=m.feedback, reference_folds=folds)
            log("directions", agent=agent, round=m.round, phase=phase, binds=False, given=advice)
        else:
            view = m.brief(agent)
            view["opening_scopes"] = advice
            brief = dict(meeting=view)
            if phase in ("midpoint", "closing"):
                view["verified_jobs"] = proofs
            if phase == "research":
                view["reference"] = dict(**base, folds=folds)
                brief["org"] = dict(advice=[{"from": "pi", "round": m.round, "text": advice[agent]}])
            log("lab_brief", agent=agent, round=m.round, stage=m.stage, feedback_stage=view.get("feedback_stage"),
                feedback_round=view.get("feedback_round"), speaker=m.speaker, has_talk=bool(m.talk), folds=len(folds))
        write_json(folder / "brief.json", brief)
        (folder / "prompt.txt").write_text("instructions\n\n" + json.dumps(brief))
        if phase == "research":
            key, fid = f"job-{count:06d}", f"{count:064x}"
            for event in ("job_queued", "job_started", "job_finished"):
                log(event, **actor, job=key, action="submit")
            log("submit", **actor, job=key, factor_id=fid)
            if agent != "r08":
                proof = dict(job=key, action="submit", metrics=dict(ic=.1))
            proofs[agent] = proof
            payload = dict(hypothesis="Test", evidence="Weak", next="Retry", response="Investigated",
                           ref=(fid if agent == "r01" else key) if proof else None)
        if payload is not None:
            message = m.accept(agent, phase, dict(round=m.round, stage=m.stage, **payload))
            log("lab_message", session=label, **actor, payload=message, proof=proof)
        log("session_ended", session=label, **actor, tokens=dict(total_tokens=200, charged_tokens=100))

    for number in (1, 2):
        m.reset(number)
        base = dict(factor_ids=["a" * 64] if number == 2 else [], cv_pnl_bps=None, cv_se_bps=None)
        folds = [{"days": 30}] if number == 2 else []
        log("team_base", round=number - 1, **base)
        session("pi", "direct")
        for stage, phase in (("first", "midpoint"), ("second", "closing")):
            if stage == "second":
                m.stage = stage
            proofs = {}
            log("lab_window", round=number, stage=stage, work=dict.fromkeys(WORKERS, 1))
            for worker in WORKERS:
                session(worker, "research")
            m.stage = phase
            feedback = {a: dict(assessment="negative" if proofs[a] else "insufficient",
                                comment=f"Learn from {a}", direction=f"Separate topic {a}") for a in WORKERS}
            invitation = (dict(speaker="r01" if number == 1 else None, reason="Availability of evidence")
                          if stage == "first" else {})
            session("pi", phase, dict(feedback=feedback, **invitation))
            if invitation.get("speaker"):
                m.stage = "seminar"
                session("r01", "seminar", dict(ref=m.reports["r01"]["ref"], method="Pair",
                                               evidence="Uncertain", limits="One sample", avoid="Duplication"))
    log("trial_finished")
    write_json(root / "summary.json", dict(total_tokens=count * 200, charged_tokens=count * 100))
    return root, tmp_path / "out"


def test_full_replay(receipts):
    root, out = receipts
    result = report(root, out)
    assert result == json.loads((out / "summary.json").read_text())
    assert result["simulated"] and result["verified"]
    assert result["assessments"] == result["reports"] == 32
    assert result["deliveries"] == 16 and result["speakers"] == ["r01", None]
    assert result["seminars"] == result["declined"] == 1
    assert result["sessions"] == 39 and result["charged_tokens"] == 3900 and result["raw_tokens"] == 7800
    assert result["by_stage"]["midpoint"]["charged_tokens"] == 200
    assert result["by_stage"]["seminar"]["charged_tokens"] == 100
    assert json.loads((out / "reviews.json").read_text())["2"]["closing"]["feedback"]["r08"][
        "assessment"] == "insufficient"


@pytest.mark.parametrize("problem", ["wrong_agent", "other_window", "failed_job", "invalid_factor", "missing_report",
                                     "hidden_feedback", "missing_talk", "previous_round", "prompt", "cost", "receipt"])
def test_incomplete_meeting_never_accepted(receipts, problem):
    root, out = receipts
    events = root / "events.jsonl"
    data = list(map(json.loads, events.read_text().splitlines()))
    def by(kind):
        return [r for r in data if r["type"] == kind]

    if problem == "wrong_agent":
        by("job_finished")[0]["agent"] = "r02"
    elif problem == "other_window":
        first, second = by("lab_message")[0], by("lab_message")[10]
        second["proof"] = first["proof"]
        second["payload"]["ref"] = first["payload"]["ref"]
    elif problem == "failed_job":
        by("job_finished")[0]["type"] = "job_failed"
    elif problem == "invalid_factor":
        by("lab_message")[0]["payload"]["ref"] = "a" * 64
    elif problem == "missing_report":
        by("lab_message")[7]["type"] = "ignored"
    elif problem == "receipt":
        by("lab_brief")[0]["type"] = "ignored"
    elif problem == "cost":
        by("session_ended")[2]["tokens"]["charged_tokens"] += 1
    else:
        label = "session-21" if problem == "previous_round" else "session-12"
        folder = root / "sessions" / label
        brief = json.loads((folder / "brief.json").read_bytes())
        if problem == "previous_round":
            brief["previous_feedback"] = {}
        elif problem == "hidden_feedback":
            brief["meeting"]["feedback"] = {}
        else:
            brief["meeting"].pop("talk")
        write_json(folder / "brief.json", brief)
        if problem != "prompt":
            (folder / "prompt.txt").write_text("instructions\n\n" + json.dumps(brief))
    events.write_text("".join(json.dumps(row) + "\n" for row in data))
    with pytest.raises((ValueError, KeyError)):
        report(root, out)
    assert not (out / "summary.json").exists()
