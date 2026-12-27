import json

import pytest

from analysis.behavior_feedback import COUNTS, feedback, verified_entries
from analysis.functional_behavior import factor_paths


def _sample(trial):
    events = []

    def record(event_type, rnd, **fields):
        events.append(dict(type=event_type, round=rnd, seq=len(events) + 1, **fields))

    record("handover", 1, agent="r01", kind="ideas", items=["first"])
    record("handover", 1, agent="r02", kind="ideas", items=["foreign"])
    record("org_action", 1, action="submit", agent="r03", target={"item": "first"}, factor_id="f1")
    record("submission_scored", 1, agent="r03", factor_id="f1", status="scored")
    record("handover", 1, agent="r05", kind="results", results={"f1": "pass"})
    record("gate_result", 1, results={"f1": {"result": "approved"}})
    record("handover", 2, agent="r01", kind="ideas", items=["new", "hidden", "untested", "not-implemented"])
    for key, item in (("f2", "new"), ("f3", "new"), ("f4", "hidden"), ("f5", "untested")):
        record("org_action", 2, action="submit", agent="r03", target={"item": item}, factor_id=key)
        record("submission_scored", 2, agent="r03", factor_id=key, status="scored",
               score=dict(pnl_bps=2.5, se_bps=.25))
    record("handover", 2, agent="r05", kind="results", results={"f2": "pass", "f3": "fail", "f4": "pass"})
    record("gate_result", 2, results={"f2": {"result": "approved"}, "f4": {"result": "rejected"}})
    s = dict(agent="r01", research_round=3, role="idea", phase="research",
             session="03-r01-research-1", start_seq=len(events) + 1)
    record("session_started", 3, agent="r01", session=s["session"])
    record("handover", 3, agent="r01", kind="ideas", items=["current"])
    entries = [dict(item="new", title="private text", round=2, taken_up=True,
                    factors=[dict(factor_id=k, pnl_bps=2.5, se_bps=.25, gate=g,
                                  stages=[dict(stage="test", result=v, note="private outcome")])
                             for k, v, g in (("f2", "pass", "joined"), ("f3", "fail", None))]),
               dict(item="not-implemented", round=2, taken_up=False, factors=[])]
    base = trial / "sessions" / s["session"]
    base.mkdir(parents=True)
    brief = dict(org=dict(seat="idea", my_ideas=entries), round={"number": 3})
    _save(base, brief)
    return events, s, factor_paths(events, {"final_set": []}), base, brief


def _save(base, brief):
    (base / "brief.json").write_text(json.dumps(brief, sort_keys=True))
    (base / "prompt.txt").write_text("private instructions\n\n" + json.dumps(brief))


def test_feedback_counts_use_proposals_for_coverage_and_tested_factors_for_rates(tmp_path):
    events, s, factors, _, brief = _sample(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    sessions = [dict(s, session="resumed", start_seq=100), dict(s, role="test", agent="r05"), s]
    row, = feedback(tmp_path, events, sessions, factors)
    assert row == dict(agent="r01", research_round=3, feedback_status="verified",
                       prior=5, shown=2, approved_prior=2, approved_shown=1, last=4, last_shown=2,
                       last_tested_shown=2, pass_shown=1, last_tested_hidden=1, pass_hidden=1)
    assert "private" not in json.dumps(row)
    assert verified_entries(tmp_path, s, events, factors) == brief["org"]["my_ideas"]
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_missing_prompt_does_not_prove_delivery_and_missing_brief_is_not_zero(tmp_path):
    events, s, factors, base, _ = _sample(tmp_path)
    (base / "prompt.txt").unlink()
    row, = feedback(tmp_path, events, [s], factors)
    assert row["feedback_status"] == "brief_only" and row["shown"] == 2
    with pytest.raises(ValueError, match="Missing or inconsistent"):
        verified_entries(tmp_path, s, events, factors)
    (base / "brief.json").unlink()
    row, = feedback(tmp_path, events, [s], factors)
    assert row["feedback_status"] == "unavailable"
    assert all(row[k] is None for k in COUNTS)


@pytest.mark.parametrize("defect", [
    "repeated", "unknown", "current", "foreign", "score", "gate", "test", "prompt", "wrong_round",
    "future_gate", "future_test", "late_submit", "wrong_test_round", "missing_factor", "redirect", "malformed",
])
def test_invalid_or_future_feedback_is_excluded(tmp_path, defect):
    events, s, factors, base, brief = _sample(tmp_path)
    entries = brief["org"]["my_ideas"]
    f = entries[0]["factors"][0]
    if defect == "repeated":
        entries.append(entries[0])
    if defect in {"unknown", "current", "foreign"}:
        entries[1]["item"] = defect
    if defect == "score":
        f["pnl_bps"] = 0.1
    if defect == "gate":
        f["gate"] = "rejected"
    if defect == "test":
        f["stages"][0]["result"] = "fail"
    if defect == "wrong_round":
        brief["round"]["number"] = 4
    if defect == "future_gate":
        s["start_seq"] -= 1
    if defect == "future_test":
        s["start_seq"] -= 2
    if defect == "late_submit":
        submit = next(e for e in events if e["type"] == "org_action" and e["factor_id"] == "f2")
        events.remove(submit)
        events.append(dict(submit, seq=events[-1]["seq"] + 1))
        factors = factor_paths(events, {"final_set": []})
    if defect == "wrong_test_round":
        next(e for e in events if e.get("kind") == "results" and "f2" in e["results"])["round"] = 3
    if defect == "missing_factor":
        entries[0]["factors"].pop()
    if defect == "redirect":
        s["session"] = "../other"
    _save(base, brief)
    if defect == "prompt":
        (base / "prompt.txt").write_text("private\n\n{}")
    if defect == "malformed":
        (base / "brief.json").write_text("not json")
    row, = feedback(tmp_path, events, [s], factors)
    assert row["feedback_status"] == "inconsistent"
    assert all(row[k] is None for k in COUNTS)
    with pytest.raises(ValueError, match="Missing or inconsistent"):
        verified_entries(tmp_path, s, events, factors)


def test_first_round_and_empty_shown_set(tmp_path):
    events, s, factors, base, brief = _sample(tmp_path)
    brief["org"]["my_ideas"] = []
    _save(base, brief)
    row, = feedback(tmp_path, events, [s], factors)
    assert row["shown"] == 0 and row["last_tested_hidden"] == 3
    brief["round"]["number"] = 1
    _save(base, brief)
    row, = feedback(tmp_path, events, [dict(s, start_seq=1, research_round=1)], factors)
    assert row["feedback_status"] == "verified" and all(row[k] == 0 for k in COUNTS)
