import csv
import json

from analysis.functional_behavior import (allocation_records, direct_summary, direction_records, factor_paths,
                                          jobs, operation, research_round, tool_windows, wait_streaks,
                                          write_behavior)


def test_legacy_output_does_not_mean_a_new_direction_was_delivered():
    events = [
        dict(type="directions", seq=29, round=1, agent="lead", binds=True,
             given={"r01": "private direction", "r02": "private direction"}),
        dict(type="org_phase", seq=35, round=1, phase="direct", agent="lead", output=True),
        dict(type="session_ended", seq=1770, round=1, phase="direct", agent="lead", status="token_budget"),
        dict(type="org_phase", seq=1772, round=2, phase="direct", agent="lead", output=True),
    ]
    rows = direction_records(events, {"lead": ("r01", "r02")}, 2)
    first, second = rows
    assert first["decision"] == "issued" and first["direction_seqs"] == "29"
    assert second["reported_output"] and second["decision"] == "fallback"
    assert second["covered"] == 0 and second["fallback_seats"] == 2 and second["budget_stop"]
    assert second["report_matches"] is None and second["session_end_seq"] == 1770
    assert "private direction" not in json.dumps(rows)
    metrics = direct_summary(rows)
    assert metrics["behavior_direct_issued"] == metrics["behavior_direct_fallback"] == 1
    assert metrics["behavior_direct_budget_stops"] == 1
    assert metrics["direction_totals"]["covered"] == 2 and metrics["direction_totals"]["expected"] == 4


def test_direction_coverage_uses_recipient_sets_and_audits_the_scheduler():
    def send(n, keys, kind="issued", binds=True):
        return dict(type="directions", round=n, seq=n, agent="lead", binds=binds, given=keys, kind=kind)

    events = [
        send(1, ["r01"], binds=False),  # one-off advice has no standing effect
        send(2, ["r01"]), send(2, ["r01"]),  # a revision does not cover the second seat
        dict(type="org_phase", seq=4, round=2, phase="direct", agent="lead", output=True,
             decision="issued", covered=2, expected=2),
        send(3, ["r02"]), send(3, ["r01"]),
        send(4, ["r01", "r02"], kind="renewed"),
        dict(type="session_ended", seq=7, round=3, phase="direct", agent="lead", status="token_budget"),
        dict(type="session_ended", seq=8, round=3, phase="direct", agent="lead", status="ok"),
        dict(type="org_phase", seq=9, round=4, phase="direct", agent="lead", output=True,
             decision="renewed", covered=2, expected=2),
        send(5, ["r01"]),
    ]
    rows = direction_records(events, {"lead": ("r01", "r02"), "other": ("r01",)}, 5)
    lead = [r for r in rows if r["agent"] == "lead"]
    assert [r["decision"] for r in lead] == ["missing", "partial", "issued", "renewed", "partial"]
    assert all(r["decision"] == "missing" for r in rows if r["agent"] == "other")
    assert lead[1]["covered"] == 1 and not lead[1]["report_matches"] and lead[1]["missing_seats"] == 1
    assert lead[3]["report_matches"] and lead[3]["renewed_seats"] == 2
    assert lead[3]["budget_sessions"] == 1 and not lead[3]["budget_stop"]
    assert lead[4]["covered"] == 1 and lead[4]["fallback_seats"] == 1
    totals = direct_summary(rows)
    assert totals["behavior_direct_phases"] == 10 and totals["behavior_direct_missing"] == 6
    assert totals["direction_totals"]["budget_sessions"] == 1
    assert not totals["behavior_direct_budget_stops"]


def test_wait_streaks_keep_session_boundaries_and_exclude_foreground_job():
    actions = ("log_read", "wait", "process_poll", "job_wait", "wait", "wait")
    rows = [dict(session="a" if i < 5 else "b", agent="r01", role="idea", research_round=1,
                 operation=op, request=i + 1, charged_tokens=100) for i, op in enumerate(actions)]
    first, second, third = wait_streaks(rows)
    assert first["requests"] == 2 and first["charged_tokens"] == 200 and first["process_polls"] == 1
    assert first["preceding_operation"] == "log_read"
    assert second["preceding_operation"] == "job_wait" and second["requests"] == 1
    assert third["preceding_operation"] is None and third["session"] == "b"


def test_querying_a_process_is_distinct_from_sending_input_and_working(tmp_path):
    row = {"activity": "no_action"}
    poll = 'text(await tools.write_stdin({session_id:12,chars:""}))'
    assert operation([("exec", poll)], row) == "process_poll"
    assert operation([("exec", poll.replace('""', '"abc"'))], row) != "process_poll"
    assert operation([("exec", poll + ";await tools.apply_patch(p)")], row) != "process_poll"
    assert operation([("wait", "")], row) == "wait"
    batch = 'let r = await tools.exec_command({cmd:"qr-wait job-1 job-2",yield_time_ms:30000})\n'
    batch += 'while (r.session_id) r = await tools.write_stdin({session_id:r.session_id,chars:""})'
    assert operation([("exec", batch)], row) == "job_wait"
    assert operation([("exec", batch.replace("job-2", "job-2 && echo x"))], row) != "job_wait"
    assert operation([("exec", batch.replace("qr-wait job-1 job-2", "qr-quick f.py --wait-for 600"))],
                     {"activity": "quick"}) == "quick"
    assert operation([], row) == "no_tool"
    path = tmp_path / "rollout.jsonl"
    data = [{"type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "input": poll}},
            {"type": "token_usage_record", "payload": {"usage": {"n": 1}}},
            {"type": "token_usage_record", "payload": {"usage": {"n": 2}}}]
    path.write_text("".join(json.dumps(x) + "\n" for x in data))
    assert list(tool_windows(path)) == [(2, {"n": 1}, [("exec", poll)]), (3, {"n": 2}, [])]


def test_repeats_respect_scoring_parameters():
    base = dict(type="evaluate", round=1, agent="a", seq=1, factor_ids=["x"])
    result = jobs([dict(base, job="job1", folds=None), dict(base, job="job2", folds=[{}]),
                   dict(base, job="job3", folds=None)], {"a": {"role": "test"}})
    assert [r["repeat_of"] for r in result] == [None, None, "job1"]


def test_trace_preserves_the_failed_stage_and_uses_latest_votes():
    events = [dict(type="submission_scored", agent="c", factor_id=k, seq=i, round=1, status="scored")
              for i, k in enumerate(["a", "b"])]
    events.extend([dict(type="handover", kind="results", agent="t", seq=3, results={"a":"fail","b":"pass"}),
                   dict(type="gate_vote", agent="v", seq=4, votes={"b":"reject"}),
                   dict(type="gate_vote", agent="v", seq=5, votes={"b":"approve"})])
    a, b = factor_paths(events, {"final_set": ["b"], "without_gate": {"factor_ids": ["a"]}})
    assert a["test"] == "fail" and not a["vote"] and a["selected_without_gate"]
    assert b["selected"] and b["vote"] == "approve" and b["vote_seq"] == 5


def organization_trial(root, adapter="OfflineCodex"):
    """A seat outspends its initial share, an idle seat yields it, and a third round opens."""
    seats = {"a": dict(role="idea", token_budget=90), "b": dict(role="code", token_budget=210)}
    org = dict(template={"name": "functional"}, binding="hard", seats=seats,
               budget_policy="rolling", team_token_budget=300)
    meta = dict(adapter=adapter, seed=7, cached_input_weight=0.5, org=org, rounds=2)
    events = []

    def emit(event, **data):
        n = len(events) + 1
        events.append(dict(type=event, time=f"2026-12-20T00:00:{n:02d}Z", seq=n, **data))

    usage = dict(input_tokens=60, cached_input_tokens=40, output_tokens=10, reasoning_output_tokens=5)
    tokens = dict(usage, charged_tokens=50, total_tokens=70)
    thread = "4d7d52be-a079-47b1-83bb-52b4a70f8750"
    emit("trial_started", **meta)
    for n in range(1, 4):
        common = dict(agent="a", phase="research", round=n, session=f"s{n}")
        emit("rolling_grant", round=n, stage="idea", grants={"a": 70}, inbox={"a": 0}, remaining=350 - n * 50)
        emit("session_started", token_budget=70, **common)
        if n < 3:
            emit("handover", kind="ideas", agent="a", items=[f"i{n}"])
        directory = root / "sessions" / common["session"]
        directory.mkdir(parents=True)
        transcript = directory / "transcript.jsonl"
        transcript.write_text(json.dumps(dict(thread_id=thread)) + "\n")
        (directory / "token-usage.jsonl").write_text(json.dumps(tokens) + "\n")
        log = [dict(type="session_meta", payload=dict(id=thread)),
               dict(type="response_item", timestamp=events[-1]["time"],
                    payload=dict(type="custom_tool_call", name="wait", input="secret marker")),
               dict(type="token_usage_record", payload=dict(usage=usage)),
               dict(type="event_msg", timestamp=events[-1]["time"],
                    payload=dict(type="token_count", info=dict(total_token_usage=usage))),
               dict(type="token_usage_record", payload=dict(usage=usage))]  # unmetered tail
        (directory / "rollout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
        emit("session_ended", status="ok", transcript=str(transcript), tokens=tokens, **common)
        emit("rolling_settle", round=n, stage="idea", charged={"a": 50}, returned={"a": 20}, remaining=300 - n * 50)
    emit("rolling_stop", round=3, agent="a", reason="no_progress")
    emit("rolling_close", rounds=3, remaining=150, reason="done")
    emit("agent_done", agent="a", token_budget=150, charged_tokens=150)
    emit("agent_done", agent="b", token_budget=0, charged_tokens=0)
    emit("trial_finished")
    ledger = {"a": dict(tokens=dict({k: 3 * v for k, v in tokens.items()}, sessions=3),
                        role="idea", status="ok", unspent_charged_tokens=0),
              "b": dict(tokens={"sessions": 0}, role="code", status="idle", unspent_charged_tokens=0)}
    (root / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in events))
    (root / "trial.json").write_text(json.dumps(meta))
    (root / "agent_ledger.json").write_text(json.dumps(ledger))
    (root / "selection.json").write_text(json.dumps({"final_set": []}))


def test_rolling_summary_includes_idle_seat_extra_round_and_actual_usage(tmp_path):
    organization_trial(tmp_path)
    out = tmp_path / "report"
    result = write_behavior(tmp_path, out)
    assert result["behavior_status"] == "verified"
    assert result["behavior_budget_share"] == 0.5
    assert result["behavior_poll_share"] == 1
    assert result["behavior_poll_charged"] == 150
    assert result["behavior_requests"] == result["behavior_poll_requests"] == 3
    summary = json.loads((out / "summary.json").read_text())
    assert summary["team_pool_remaining"] == 150 and summary["rounds_played"] == 3
    assert summary["empty_idea_sessions"] == 1 and summary["totals"]["ideas"] == 2
    with (out / "seats.csv").open() as f:
        a, b = csv.DictReader(f)
    assert (a["budget"], a["final_budget"], a["charged_tokens"]) == ("90", "150", "150")
    assert b["status"] == "idle" and b["requests"] == "0"
    with (out / "rounds.csv").open() as f:
        rounds = list(csv.DictReader(f))
    assert len(rounds) == 6
    assert rounds[2]["granted"] == "70" and rounds[2]["returned"] == "20"
    assert rounds[2]["stop_reason"] == "no_progress"
    for report in out.iterdir():
        assert "secret marker" not in report.read_text()


def test_partial_metering_never_looks_like_zero_requests_or_leaves_stale_rows(tmp_path):
    organization_trial(tmp_path)
    out = tmp_path / "report"
    assert write_behavior(tmp_path, out)["behavior_requests"] == 3
    (tmp_path / "sessions/s1/token-usage.jsonl").write_text("{}\n")
    metrics = write_behavior(tmp_path, out)
    assert metrics["behavior_status"] == "incomplete"
    assert metrics["behavior_requests"] is None and metrics["behavior_poll_share"] is None
    assert (out / "requests.csv").read_text() == ""
    assert metrics["behavior_budget_share"] == 0.5  # still reconciled to the event ledger
    events = tmp_path / "events.jsonl"
    events.write_text("\n".join(events.read_text().splitlines()[:-1]) + "\n")
    metrics = write_behavior(tmp_path, out)
    assert metrics["behavior_status"] == "incomplete" and metrics["behavior_budget_share"] is None
    summary = json.loads((out / "summary.json").read_text())
    assert summary["trial_error"] == "unfinished" and summary["closed_session_charged"] == 150


def test_scripted_usage_is_labeled_and_does_not_count_as_model_work(tmp_path):
    organization_trial(tmp_path, adapter="PipedScriptedOrg")
    out = tmp_path / "report"
    metrics = write_behavior(tmp_path, out)
    assert metrics["behavior_status"] == "event_only"
    assert metrics["behavior_requests"] is metrics["behavior_budget_share"] is None
    summary = json.loads((out / "summary.json").read_text())
    assert summary["simulated"] and summary["totals"]["ideas"] == 2


def test_other_providers_keep_real_session_cost_without_inferring_operations(tmp_path):
    organization_trial(tmp_path, adapter="MeteredClaudeAdapter")
    metrics = write_behavior(tmp_path, tmp_path / "report")
    assert metrics["behavior_status"] == "event_only"
    assert metrics["behavior_requests"] is metrics["behavior_poll_charged"] is None
    assert metrics["behavior_budget_share"] == 0.5


def test_stage_charge_must_match_sessions_even_when_team_total_matches(tmp_path):
    organization_trial(tmp_path)
    events = tmp_path / "events.jsonl"
    rows = [json.loads(s) for s in events.read_text().splitlines()]
    next(r for r in rows if r["type"] == "rolling_settle")["charged"]["a"] = 45
    events.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert write_behavior(tmp_path, tmp_path / "report")["behavior_status"] == "incomplete"


def test_manager_brief_and_vote_both_count_towards_the_research_round():
    events = [dict(type="org_phase", round=1, agent="a", target=100, charged=n) for n in (20, 60)]
    _, targets = allocation_records(events)
    assert targets[1, "a"] == {"available": 200, "settled": 80}
    for phase in ("direct", "allocate"):
        assert research_round(dict(round=0, phase=phase)) == 1
    assert research_round(dict(round=1, phase="gate")) == 1
