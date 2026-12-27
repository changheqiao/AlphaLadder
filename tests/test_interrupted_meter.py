"""The last charged foreground action must be proved by the original meters."""
import json

import pytest

from analysis import agent_behavior as ab
from tests.test_foreground_audit import item, rollout, stamp


def interrupted(tmp_path):
    rows, snapshots = rollout("qr-wait job-1")
    rows.pop()
    snapshots[0].update(total_tokens=110)
    usage = dict(rows[-1]["payload"]["usage"], total_tokens=110)
    rows[-1].update(timestamp=stamp(10), payload=dict(thread_id="t", usage=usage,
                    thread_token_usage=dict(usage), turn_token_usage=dict(usage)))
    transcript = tmp_path / "transcript.jsonl"
    started = item("qr-wait job-1", status="in_progress")
    started.update(status="in_progress", result=None)
    transcript.write_text(json.dumps(dict(type="item.started", item=started)) + "\n")
    end = dict(time=stamp(50), status="timeout", tokens=snapshots[0].copy())
    return rows, snapshots, (end, [snapshots[0].copy()], transcript, .1)


def test_only_verified_interrupted_bill_is_counted(tmp_path):
    rows, snapshots, evidence = interrupted(tmp_path)
    (req,), missed = ab.parse(map(json.dumps, rows), "t", snapshots, [], {}, interrupted=evidence)
    assert req.actions["foreground_unfinished"] == req.actions["metered_tail"] == 1
    assert req.tokens["charged_tokens"] == 38 and not req.actions["commands"]
    assert missed == {"CommandExecution": 1, "unmetered_tail": 0}
    with pytest.raises(ValueError):
        ab.parse(map(json.dumps, rows), "t", snapshots, [], {})


@pytest.mark.parametrize("field", ["usage", "turn_token_usage", "thread_token_usage",
                                   "thread", "completed", "event", "transcript", "end", "price", "extra"])
def test_any_missing_corroboration_is_rejected(tmp_path, field):
    rows, snapshots, evidence = interrupted(tmp_path)
    end, logs, transcript, weight = evidence
    payload = rows[-1]["payload"]
    if field in payload:
        payload[field]["input_tokens"] += 1
    elif field == "thread":
        payload["thread_id"] = "other"
    elif field == "event":
        logs.clear()
    elif field == "completed":
        end["status"] = "ok"
    elif field == "end":
        end["tokens"]["charged_tokens"] = 11
    elif field == "price":
        weight = 1
    elif field == "transcript":
        transcript.write_text(transcript.read_text().replace("job-1", "job-2"))
    elif field == "extra":
        rows.append(dict(type="event_msg", payload=dict(type="unknown")))
    with pytest.raises(ValueError):
        ab.parse(map(json.dumps, rows), "t", snapshots, [], {}, interrupted=(end, logs, transcript, weight))
