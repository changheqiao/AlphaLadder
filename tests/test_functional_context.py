import csv
import json

import pytest

from analysis import functional_context as audit
from tests.test_functional_behavior import organization_trial


def make_trial(trial, version=3, adapter="OfflineCodex"):
    trial.mkdir()
    organization_trial(trial, adapter)
    events = []
    for line in (trial / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event.get("kind") == "ideas":
            event["round"] = int(event["items"][0][1:])
        events.append(event)
        if event["type"] != "session_started":
            continue
        number = event["round"]
        org = dict(seat="idea", my_ideas=[], inbox=[])
        if number > 1:
            org["my_ideas"].append(dict(item=f"i{number - 1}", round=number - 1,
                                        taken_up=False, factors=[], title="秘密"))
        brief = dict(org=org, round=dict(number=number))
        encoded = json.dumps(brief, ensure_ascii=False)
        prompt = "private instructions\n\n" + encoded
        root = trial / "sessions" / event["session"]
        (root / "brief.json").write_text(json.dumps(brief, sort_keys=True))
        (root / "prompt.txt").write_text(prompt)
        if version == 3:
            events.append(dict(event, type="context_dispatch", role="idea",
                               prompt_chars=len(prompt), brief_chars=len(encoded)))
            if number == 2:
                events.append(dict(event, type="context_read", key="private key", source=False, chars=437))
    (trial / "events.jsonl").write_text("".join(json.dumps(dict(e, seq=i)) + "\n"
                                                 for i, e in enumerate(events, start=1)))


def test_matched_audit_meters_fields_and_redaction(tmp_path):
    trial, baseline, out = tmp_path / "trial", tmp_path / "ref", tmp_path / "out"
    make_trial(trial)
    make_trial(baseline, 2)
    before = {p: p.read_bytes() for p in trial.rglob("*") if p.is_file()}
    audit.main(["--trial", str(trial), "--baseline", str(baseline), "--out", str(out)])
    result = json.loads((out / "summary.json").read_text())
    assert result["unspent"] + result["charged_tokens"] == result["team_token_budget"] == 300
    assert result["delta"]["charged_tokens"] == 0
    assert result["charged_per_selected"] is result["charged_per_scored"] is None
    assert result["feedback_verified"]["items_shown"] == result["feedback_verified"]["items_eligible"] == 2
    role, = result["roles"]
    assert role["sessions"] == role["verified_prompts"] == role["unclassified_requests"] == 3
    assert role["unclassified_charged"] == 150 and role["first_input_tokens"] == 180
    assert role["context_reads"] == 1 and role["read_chars"] == 437 and role["source_reads"] == 0
    assert result["baseline"]["roles"][0]["context_reads"] is None
    sessions = list(csv.DictReader((out / "sessions.csv").read_text().splitlines()))
    fields = list(csv.DictReader((out / "brief_fields.csv").read_text().splitlines()))
    assert len((out / "seat_rounds.csv").read_text().splitlines()) == 4
    for session in sessions:
        prompt = (trial / "sessions" / session["session"] / "prompt.txt").read_text()
        assert len(prompt) == int(session["prompt_chars"])
        assert int(session["brief_chars"]) == sum(int(r["chars"]) for r in fields if r["session"] == session["session"])
    assert any(r["field"] == "org.my_ideas" for r in fields)
    assert {p: p.read_bytes() for p in trial.rglob("*") if p.is_file()} == before
    assert all(not any(word in p.read_text() for word in ("private instructions", "private key", "秘密", "secret marker"))
               for p in out.rglob("*") if p.is_file())


@pytest.mark.parametrize("defect", ["missing", "mismatch", "foreign", "dispatch"])
def test_evidence_requires_original_seat_brief_and_prompt(tmp_path, defect):
    trial = tmp_path / "trial"
    make_trial(trial)
    root = trial / "sessions" / "s2"
    if defect == "missing":
        (root / "prompt.txt").unlink()
    if defect == "mismatch":
        (root / "prompt.txt").write_text("instructions\n\n{}")
    if defect == "foreign":
        for name in ("prompt.txt", "brief.json"):
            path = root / name
            path.write_text(path.read_text().replace('"i1"', '"i0"'))
    if defect == "dispatch":
        path = root / "prompt.txt"
        path.write_text("extra" + path.read_text())
    summary = audit.report(trial, tmp_path / "out")
    assert summary["feedback_unverified"]["items_eligible"] == 1
    assert summary["feedback_verified"]["items_shown"] == 1
    if defect != "foreign":
        assert summary["roles"][0]["prompt_chars"] is None


def test_comparison_exposes_different_trial_caps_and_uses_actual_charges(tmp_path):
    trial, ref = tmp_path / "trial", tmp_path / "ref"
    make_trial(trial)
    make_trial(ref, 2)
    config = json.loads((ref / "trial.json").read_text())
    config["org"]["team_token_budget"] -= 5
    config["org"]["seats"]["b"]["token_budget"] -= 5
    (ref / "trial.json").write_text(json.dumps(config))
    events = [json.loads(line) for line in (ref / "events.jsonl").read_text().splitlines()]
    events[0].update(config)
    for e in events:
        if "remaining" in e:
            e["remaining"] -= 5
    (ref / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    result = audit.report(trial, tmp_path / "out", baseline=ref)
    assert "295" in result["comparison_warnings"][0]
    assert result["delta"]["team_token_budget"] == 5 and result["delta"]["charged_tokens"] == 0
    assert result["delta"]["budget_share"] == pytest.approx(150 / 300 - 150 / 295)
    assert result["delta"]["roles"][0]["mean_prompt_chars"] == 0
    assert result["delta"]["feedback_rates"]["test"] is None
    assert result["delta"]["feedback_rates"]["items"] == 0


def test_missing_meters_and_different_reference_modes(tmp_path):
    trial, ref = tmp_path / "trial", tmp_path / "ref"
    make_trial(trial, adapter="Scripted")
    make_trial(ref)
    result = audit.report(trial, tmp_path / "out")
    assert result["roles"][0]["primary_charged"] is None
    assert result["roles"][0]["helper_signal_requests"] is None
    with pytest.raises(ValueError, match="simulated"):
        audit.report(trial, tmp_path / "wrong", baseline=ref)
    assert not (tmp_path / "wrong").exists()
    (trial / "events.jsonl").write_text("")
    with pytest.raises(ValueError, match="finished trial"):
        audit.report(trial, tmp_path / "wrong")


@pytest.mark.parametrize("role,command,bucket", [
    ("idea", "qr-toolbox get rank", "unclassified"),
    ("idea", "qr-python study.py", "unclassified"),
    ("idea", "qr-handover ideas.json", "primary"),
    ("idea", "cat > i.py <<'PY'\ndef rank(x): pass\nPY", "helper_signal"),
    ("idea", "cat > i.py <<'PY'\ndef wavg(x): pass\nR.sample_days(10)\nPY", "mixed"),
    ("lead", "qr-direct directions.json", "primary"),
    ("support", "cat > tool.py <<'PY'\ndef rank(x): pass\nPY", "primary"),
    ("validation", "qr-vote vote.json", "primary"),
    ("test", "qr-evaluate f1", "primary"),
    ("code", "qr-submit f.py", "primary"),
])
def test_conservative_action_signals(role, command, bucket):
    request = dict(script_edits=0, quick=0, submit=0, evaluate=0)
    assert audit._classify(role, [("qr_foreground.run", command)], request) == bucket


@pytest.mark.parametrize("reason,matched", [("private reason", 1), ("wrong", 0)])
def test_feedback_separates_labels_notes_reasons_and_no_next_round(tmp_path, reason, matched):
    events = []

    def emit(event_type, **kwargs):
        events.append(dict(seq=len(events) + 1, type=event_type, round=1, **kwargs))

    emit("handover", kind="ideas", agent="a", items=["tested", "stopped", "failed", "returned"])
    emit("handover", kind="ideas", agent="b", items=["other"])
    emit("handover", kind="stopped", agent="c", stopped={"stopped": {"reason": "private reason"}})
    emit("handover", kind="back", agent="c", back={"returned": "a"})
    for item in ("tested", "failed"):
        emit("org_action", agent="c", action="submit", target={"item": item}, factor_id=item)
        emit("submission_scored", agent="c", factor_id=item, status="scored")
    emit("handover", agent="t", kind="results", results={"tested": "pass", "failed": "fail"})
    emit("gate_vote", agent="v", votes={"tested": "reject"}, reasons={"tested": "private reason"})
    emit("gate_result", results={"tested": {"result": "rejected"}})
    session = dict(agent="a", role="idea", research_round=2, phase="research", session="next", start_seq=len(events) + 1)
    events.append(dict(type="handover", seq=len(events) + 2, kind="ideas", agent="a", round=2, items=["final"],
                       feedback_refs={"final": ["tested"]}))
    entries = [dict(item="stopped", round=1, taken_up=False, factors=[], stopped={"reason": reason})]
    for item in ("tested", "failed"):
        factor = dict(factor_id=item, pnl_bps=None, se_bps=None, gate="rejected" if item == "tested" else None,
                      stages=[dict(stage="test", result="pass" if item == "tested" else "fail", note="private note")])
        if item == "tested":
            factor["validation"] = dict(vote="reject", reason=reason)
        entries.append(dict(item=item, round=1, taken_up=True, factors=[factor]))
    org = dict(seat="idea", my_ideas=entries, inbox=[dict(item="returned", sent_back_by="code", note="private")])
    folder = tmp_path / "sessions" / "next"
    folder.mkdir(parents=True)
    for name in ("prompt.txt", "brief.json"):
        (folder / name).write_text(json.dumps(dict(org=org, round=dict(number=2))))
    tables = dict(sessions=[dict(session, session="late", start_seq=99), session],
                  factors=audit.behavior.factor_paths(events, {"final_set": []}))
    row, missing, final = audit._feedback(tmp_path, events, tables, {"next": org}, 2)
    assert row["items_eligible"] == 4 and row["items_shown"] == 3 and row["items_cited"] == 1
    assert row["test_with_note"] == 2 and row["test_fail_with_note"] == 1
    assert row["reject_shown"] == row["validation_shown"] == 1
    assert row["reject_with_reason"] == row["validation_with_reason"] == row["stopped_with_reason"] == matched
    assert row["back_with_note"] == 1
    assert missing["status"] == "no_next_session"
    assert final["status"] == "final_round" and final["items_shown"] is None
    assert "private" not in json.dumps(row)


def test_role_split_and_director_round_use_distinct_clocks(tmp_path):
    events, sessions = [], []
    for name, agent, role, phase, number in (("support", "c", "code", "support", 1),
                                            ("code", "c", "code", "research", 1),
                                            ("lead", "l", "lead", "direct", 0)):
        session = dict(agent=agent, phase=phase, round=number, session=name, role=role)
        base = tmp_path / "sessions" / name
        base.mkdir(parents=True)
        encoded = json.dumps(dict(org=dict(seat=role), round=dict(number=1)))
        prompt = "Instructions\n\n" + encoded
        (base / "prompt.txt").write_text(prompt)
        (base / "brief.json").write_text(encoded)
        events.append(dict(session, type="context_dispatch", prompt_chars=len(prompt), brief_chars=len(encoded),
                           role="support" if phase == "support" else role))
        events.append(dict(session, type="session_ended"))
        sessions.append(dict(session, research_round=1, charged_tokens=75))
    events.append(dict(type="trial_finished"))
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    rows, _, _ = audit._session_rows(tmp_path, events, dict(sessions=sessions, requests=[]))
    assert {r["role"] for r in rows} == {"support", "code", "lead"}
    assert all(r["prompt_status"] == "verified" and r["research_round"] == 1 for r in rows)
    assert sum(r["charged_tokens"] for r in rows) == 225
    events[0]["agent"] = "wrong"
    with pytest.raises(ValueError, match="wrong session"):
        audit._session_rows(tmp_path, events, dict(sessions=sessions, requests=[]))
