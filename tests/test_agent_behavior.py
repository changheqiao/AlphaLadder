import json

import pytest

from analysis.agent_behavior import Request, classify, label_seat, observe, parse


def row(kind, t=0, **data):
    return json.dumps(dict(type=kind, timestamp=f"1970-01-01T00:00:00.{t:03}Z", payload=data))


def command(cmd):
    return dict(type="CommandExecution", command=["/bin/zsh", "-lc", cmd], exit_code=0)


def usage(n):
    return dict(input_tokens=100 * n, cached_input_tokens=80 * n, output_tokens=10 * n,
                reasoning_output_tokens=4 * n)


def response(t, n):
    return [row("response_item", t, type="custom_tool_call", name="exec"),
            row("token_usage_record", t, usage=usage(1)),
            row("event_msg", t + 10, type="token_count", info=dict(total_token_usage=usage(n)))]


def test_background_job_and_duplicate_snapshots():
    rows = [row("session_meta", id="a"), *response(5, 1)]
    rows += [rows[-1], *response(50, 2)]
    # A command starting with the first response finishes after the second.
    rows += [row("event_msg", 80, type="item_completed", started_at_ms=6, completed_at_ms=80,
                 item=command("qr-evaluate --wait")),
             row("event_msg", 55, type="item_completed", started_at_ms=51, completed_at_ms=55,
                 item=command("qr-post --kind idea")),
             row("token_usage_record", 90, usage=usage(1))]
    snapshots = [dict(usage(n), charged_tokens=38 * n) for n in (1, 2)]
    events = [(32, "evaluate", "evaluate"), (52, "post", "post"), (95, "quick", "quick")]
    (first, second), missed = parse(rows, "a", snapshots, events, {})
    assert missed == {"unmetered_tail": 1, "quick": 1}
    assert first.actions["background_evals"] == 1
    assert classify(first, set())[0] == "evaluate"
    assert classify(second, set())[0] == "post"
    assert first.tokens == second.tokens == snapshots[0]
    with pytest.raises(ValueError, match="thread mismatch"):
        parse(rows, "b", snapshots, [], {})
    with pytest.raises(ValueError, match="meters disagree"):
        parse(rows, "a", [snapshots[0], snapshots[0]], [], {})


def test_separate_mixed_factor_helper_and_path_reuse():
    items = [({}, Request(i, i, {})) for i in range(6)]
    scripts = {}
    for (_, req), cmd in zip(items, [
        "cat > helper.py <<'PY'\nprint('qr-evaluate')\nPY",
        "qr-python helper.py", "python3 ./helper.py", "qr-evaluate --job job-42",
        "cat > signal.py <<'PY'\npass\nPY", "qr-quick signal.py",
    ]):
        observe(req, command(cmd), scripts)
    items[4][1].actions["quick"] += 1
    items[5][1].actions.update(["evaluate", "submit"])
    label_seat(items)
    assert [meta["activity"] for meta, _ in items] == ["script", "analysis", "analysis", "poll", "mixed", "mixed"]
    assert items[0][0]["reuse_edits"] == 1
    assert items[4][0]["tags"] == "factor|quick"
    assert items[5][0]["script_edits"] == 0


def test_unresolved_concurrent_jobs_are_excluded():
    rows = [row("session_meta", id="a"), *response(5, 1), *response(50, 2)]
    for t in (6, 51):
        rows.append(row("event_msg", 80, type="item_completed", started_at_ms=t, completed_at_ms=80,
                        item=command("qr-evaluate --wait")))
    snapshots = [dict(usage(n), charged_tokens=38 * n) for n in (1, 2)]
    reqs, missed = parse(rows, "a", snapshots, [(53, "evaluate", "evaluate")], {})
    assert missed["evaluate"] == 1
    assert not any(r.actions["evaluate"] for r in reqs)
