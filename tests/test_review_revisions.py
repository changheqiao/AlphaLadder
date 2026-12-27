import csv
import json

import pytest

from analysis.review_revisions import main, trial_rows


def _write_trial(path, batches, seed=7):
    path.mkdir()
    events = []

    def log(kind, **kw):
        events.append(dict(type=kind, seq=len(events) + 1, **kw))

    def review(index):
        log("review", round=1, reviews=batches[index])

    log("trial_started", seed=seed, rounds=2)
    log("session_started", round=1, agent="r01")
    log("evaluate", round=1, agent="r01")
    log("session_ended", round=1, agent="r01", tokens={"charged_tokens": 50})
    log("review_queue", round=1, factor_ids=["a", "b"])
    log("session_started", round=1, agent="reviewer")
    log("evaluate", round=1, agent="reviewer")
    log("token_usage", round=1, agent="reviewer", tokens={"charged_tokens": 10})
    review(0)
    log("evaluate", round=1, agent="reviewer")
    review(1)
    log("session_ended", round=1, agent="reviewer", tokens={"charged_tokens": 40})
    log("session_started", round=1, agent="reviewer")
    log("evaluate", round=1, agent="reviewer")
    review(2)
    log("session_ended", round=1, agent="reviewer", tokens={"charged_tokens": 20})
    log("review_queue", round=2, factor_ids=[])
    log("trial_finished", evaluate_calls=4)
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


OK = {"verdict": "ok", "vetoed": False, "reason": "private"}
VETO = {"verdict": "duplicate", "vetoed": True, "reason": "private"}
RISK = {"verdict": "overfit_risk", "vetoed": False, "reason": "private"}


def test_distinguishes_review_events_from_session_boundaries(tmp_path, capsys):
    batches = [{"a": OK, "b": OK}, {"b": RISK, "a": VETO}, {"a": OK, "b": RISK}]
    trials = [_write_trial(tmp_path / f"trial-{i}", batches, i) for i in (5, 6)]
    main([str(trial) for trial in trials])
    output = capsys.readouterr().out
    assert "private" not in output
    rows = list(csv.DictReader(output.splitlines()))
    assert [(r["trial"], r["seed"], r["round"]) for r in rows] == [
        (f"trial-{i}", str(i), str(r)) for i in (5, 6) for r in (1, 2)]
    assert {k: int(v) for k, v in rows[0].items() if k not in ("trial", "seed", "round")} == {
        "team_charged_tokens": 110, "team_evaluations": 4,
        "reviewer_sessions": 2, "reviewer_charged_tokens": 60,
        "later_sessions": 1, "later_charged_tokens": 20,
        "reviewer_evaluations": 3, "after_first_evaluations": 2, "later_evaluations": 1,
        "review_batches": 3, "decisions": 2,
        "verdict_changes_first_last": 1, "verdict_changes_any": 2, "verdict_changes_later": 1,
        "veto_changes_first_last": 0, "veto_changes_any": 1, "veto_changes_later": 1,
    }
    assert rows[1]["decisions"] == rows[1]["later_charged_tokens"] == "0"


def test_rejects_partial_review(tmp_path):
    full = {"a": OK, "b": OK}
    trial = _write_trial(tmp_path / "incomplete", [full, {"a": VETO}, full])
    with pytest.raises(ValueError, match="full queue"):
        trial_rows(trial)
