"""Local protocol tests. No seat, model or market data needed."""
import io
import json

import pytest

from lab_v2 import client
from lab_v2.host.meeting import Meeting
from orchestrator.local_broker import channel


SEATS = tuple(f"r{i:02}" for i in range(1, 9))


def report(number=1, stage="first", **changes):
    return dict(round=number, stage=stage, hypothesis="Overnight reversal", evidence="Fails on three folds",
                ref="job-000001", next="Check peer exposure", response="Used the shared reference") | changes


def review(number=1, stage="midpoint", speaker="r01"):
    feedback = {seat: dict(assessment="negative" if seat == "r01" else "insufficient",
                           direction=f"Study mechanism {i}", comment=f"Private feedback to {seat}")
                for i, seat in enumerate(SEATS)}
    result = dict(round=number, stage=stage, feedback=feedback)
    if stage == "midpoint":
        result.update(speaker=speaker, reason="Demonstrate the failed check" if speaker else "Need more evidence")
    return result


def talk(number=1):
    return dict(round=number, stage="seminar", ref="job-000001", method="Use paired folds",
                evidence="Sign changed", limits="Few days", avoid="Do not repeat the overnight feature")


@pytest.fixture
def meeting():
    m = Meeting(SEATS)
    m.reset(1)
    return m


def test_review_and_seminar_delivery_across_rounds(meeting):
    m = meeting
    for number in (1, 2):
        if number == 2:
            m.reset(number)
            prior = m.brief("r02")
            assert prior["feedback_round"] == 1 and prior["feedback_stage"] == "closing"
            assert prior["feedback"]["comment"] == "Final comment"
            assert not prior["own_report"] and not prior["talk"] and not m.reports
        for seat in SEATS:
            message = report(number, evidence=f"Private results for {seat}")
            m.accept(seat, "research", message)
            message["evidence"] = "altered"
        m.stage = "midpoint"
        assert not m.reviewed and len(m.brief("pi")["reports"]) == 8
        assert m.brief("pi")["reports"]["r01"]["evidence"] == "Private results for r01"
        payload = review(number)
        logged = m.accept("pi", "midpoint", payload)
        assert m.reviewed and logged == payload
        logged["feedback"]["r01"]["comment"] = payload["feedback"]["r01"]["comment"] = "altered"
        assert m.brief("r01")["feedback"]["comment"] == "Private feedback to r01"
        m.stage = "seminar"
        speaker = m.brief("r01")
        assert speaker["reason"] == payload["reason"]
        assert speaker["own_report"]["ref"] == talk(number)["ref"]
        assert m.accept("r01", "seminar", talk(number)) == talk(number)
        m.stage = "second"
        assert not m.reports and not m.reviewed
        for seat in SEATS:
            delivered = m.brief(seat)
            assert delivered["talk"] == talk(number)
            assert delivered["own_report"]["stage"] == "first"
            assert not delivered["reported"] and set(delivered["directions"]) == set(SEATS)
            assert "reports" not in delivered
            assert all("Private results for " + other not in str(delivered) and
                       "Private feedback to " + other not in str(delivered) for other in SEATS if other != seat)
            delivered["talk"]["method"] = "mutated"
            assert m.talk["method"] != "mutated"
        m.accept("r01", "research", report(number, "second", ref="a" * 64))
        assert m.brief("r01")["reported"]
        m.stage = "closing"
        assert set(m.brief("pi")["reports"]) == {"r01"}
        final = review(number, "closing")
        final["feedback"]["r02"]["comment"] = "Final comment"
        m.accept("pi", "closing", final)
        assert m.reviewed


def test_decline_invite_and_close_without_fabricating_evidence(meeting):
    meeting.accept("r01", "research", report(ref=None))
    meeting.stage = "midpoint"
    msg = review(speaker=None)
    with pytest.raises(ValueError, match="insufficient"):
        meeting.accept("pi", "midpoint", msg)
    msg["feedback"]["r01"]["assessment"] = "insufficient"
    meeting.accept("pi", "midpoint", msg)
    assert meeting.reviewed and meeting.speaker is None
    with pytest.raises(ValueError):
        meeting.stage = "seminar"
    meeting.stage = "second"
    assert meeting.brief("r01")["talk"] is None and "reason" not in meeting.brief("r02")
    meeting.stage = "closing"
    with pytest.raises(ValueError, match="insufficient"):
        meeting.accept("pi", "closing", review(stage="closing"))
    with pytest.raises(ValueError, match="keys"):
        meeting.accept("pi", "closing", review(stage="closing") | dict(speaker="r01"))
    assert not meeting.reviewed


def test_valid_evidence_does_not_force_a_seminar(meeting):
    meeting.accept("r01", "research", report())
    meeting.stage = "midpoint"
    msg = review(speaker=None)
    meeting.accept("pi", "midpoint", msg)
    assert meeting.reason == msg["reason"]
    meeting.stage = "second"
    with pytest.raises(ValueError):
        meeting.accept("r01", "research", report())
    meeting.stage = "closing"
    with pytest.raises(ValueError, match="insufficient"):
        meeting.accept("pi", "closing", review(stage="closing"))


@pytest.mark.parametrize("change", [
    {"round": True}, {"round": 2}, {"stage": "second"}, {"stage": []}, {"agent": "r02"},
    {"next": " "}, {"evidence": "x" * 261}, {"hypothesis": "bad\nline"}, {"response": {"fake": True}},
    {"ref": "job-1"}, {"ref": 1}, {"ref": "a" * 63}, {"ref": "g" * 64}, {"ref": "job-000001\n"},
])
def test_invalid_message_does_not_consume_a_slot(meeting, change):
    with pytest.raises(ValueError):
        meeting.accept("r01", "research", report() | change)
    assert not meeting.reports
    meeting.accept("r01", "research", report())
    with pytest.raises(ValueError, match="already"):
        meeting.accept("r01", "research", report())


@pytest.mark.parametrize("change", [
    "missing_seat", "extra_seat", "missing_field", "wrong_grade", "no_report", "duplicate_focus",
    "extra_field", "bad_speaker", "unsuitable_speaker", "no_reason", "missing_direction", "too_long",
])
def test_midpoint_validation_is_atomic(meeting, change):
    meeting.accept("r01", "research", report())
    meeting.stage = "midpoint"
    payload = review()
    batch = payload["feedback"]
    if change == "missing_seat":
        del batch["r08"]
    elif change == "extra_seat":
        batch["pi"] = batch["r01"]
    elif change == "missing_field":
        del batch["r05"]["comment"]
    elif change == "wrong_grade":
        batch["r01"]["assessment"] = "failed"
    elif change == "no_report":
        batch["r07"]["assessment"] = "inconclusive"
    elif change == "duplicate_focus":
        batch["r08"]["direction"] = " STUDY MECHANISM ０! "
    elif change == "extra_field":
        batch["r05"]["code"] = "unrequested"
    elif change == "bad_speaker":
        payload["speaker"] = "pi"
    elif change == "unsuitable_speaker":
        batch["r01"]["assessment"] = "inconclusive"
    elif change == "no_reason":
        payload["reason"] = ""
    elif change == "missing_direction":
        batch["r04"]["direction"] = "!!!"
    elif change == "too_long":
        batch["r08"]["comment"] = "x" * 201
    with pytest.raises(ValueError):
        meeting.accept("pi", "midpoint", payload)
    assert not meeting.reviewed and not meeting.feedback and meeting.speaker is None
    meeting.accept("pi", "midpoint", review())
    with pytest.raises(ValueError, match="already"):
        meeting.accept("pi", "midpoint", review())


def test_role_and_stage_guards(meeting):
    with pytest.raises(ValueError):
        meeting.brief("unknown")
    for seat, phase in [("pi", "research"), ("r01", "direct"), ("unknown", "research")]:
        with pytest.raises(ValueError):
            meeting.accept(seat, phase, report())
    meeting.accept("r01", "research", report())
    with pytest.raises(ValueError):
        meeting.stage = "closing"
    meeting.stage = "midpoint"
    with pytest.raises(ValueError):
        meeting.stage = "second"
    for seat, phase in [("r01", "midpoint"), ("pi", "direct")]:
        with pytest.raises(ValueError):
            meeting.accept(seat, phase, review())
    meeting.accept("pi", "midpoint", review())
    with pytest.raises(ValueError):
        meeting.stage = "second"
    meeting.stage = "seminar"
    for seat, phase in [("r02", "seminar"), ("r01", "research"), ("pi", "seminar")]:
        with pytest.raises(ValueError):
            meeting.accept(seat, phase, talk())
    for change in (dict(ref="job-000002"), dict(avoid=" "), dict(method="x" * 261)):
        with pytest.raises(ValueError):
            meeting.accept("r01", "seminar", talk() | change)
    with pytest.raises(ValueError):
        meeting.stage = "second"
    meeting.accept("r01", "seminar", talk())
    with pytest.raises(ValueError):
        meeting.accept("r01", "seminar", talk())
    with pytest.raises(ValueError):
        meeting.reset(2)


def test_client_and_broker_use_the_calling_seat(tmp_path, meeting, monkeypatch, capsys):
    def dispatch(action, data):
        assert action == "lab_meeting"
        return meeting.accept("r01", "research", data)

    path = tmp_path / "report.json"
    path.write_text(json.dumps(report()))
    with channel(tmp_path, dispatch, "token") as url:
        monkeypatch.setenv("QR_BROKER_URL", url)
        monkeypatch.setenv("QR_TOKEN", "token")
        assert client.main([str(path)]) == 0
        assert json.loads(capsys.readouterr().out) == report()
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(report())))
        assert client.main(["-"]) == 2
        assert "already received" in capsys.readouterr().err


@pytest.mark.parametrize("data", ["[]", '{"round":1,"round":2}', "not JSON", " " * 65537])
def test_client_rejects_bad_input_before_calling_broker(monkeypatch, data):
    monkeypatch.setattr("sys.stdin", io.StringIO(data))
    monkeypatch.setattr(client, "post", lambda *_: pytest.fail("Unvalidated client request"))
    monkeypatch.setenv("QR_BROKER_URL", "unused")
    monkeypatch.setenv("QR_TOKEN", "unused")
    assert client.main(["-"]) == 2
