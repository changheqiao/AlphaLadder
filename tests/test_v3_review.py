"""Synthetic end-of-run receipts exercise the actual common and rolling gates."""
import csv
import json

import pytest

from functional_v3 import host
from functional_v3.host.review import CAP, CELL, review
from orchestrator import trajectory
from orchestrator.org import review as common
from qrbase.artifacts import file_hash, write_json


CODE = {"source_sha256": "a" * 64}


def read(path):
    return json.loads(path.read_text())


def write_events(directory, events):
    with (directory / "events.jsonl").open("w") as stream:
        for seq, event in enumerate(events, 1):
            stream.write(json.dumps({**event, "seq": seq}) + "\n")


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "source_sha", lambda: CODE["source_sha256"])
    monkeypatch.setattr(common, "code_identity", lambda: CODE)
    root = tmp_path / "example-v3"
    directory = root / "trials" / CELL
    zero = dict(sessions=0, charged_tokens=0, raw_tokens=0)
    spend = dict(sessions=6, charged_tokens=6000, raw_tokens=12000)
    roles = {"lead1": "lead", "r01": "code"}
    pool = CAP - spend["charged_tokens"]
    network = dict.fromkeys(("outside_ip", "loopback", "loopback_ipv6", "other_seat", "unix_socket"), "EPERM")
    launch = dict(transport="codex exec", returncode=0, network=dict(network, broker="authenticated"))
    write_json(root / "plan.json", dict(
        order=[CELL], rehearsal=None, evaluation="development CV", provider="codex", model="gpt-6.2-sol",
        prior_spend=zero, spend_cap_charged_tokens=CAP, budget_policy="rolling", roll_until_spent=True,
        developer_tools=True, shared_runtime=True, rounds=2, development_id="dev", model_id="model",
        infrastructure_id="infra", infrastructure=dict(active_agents_per_trial=3, trial_queue_cap=6),
        clock_check={"mismatches": 0}, later_data_scan={"readable_by_sessions": {}},
        runtime={"read_guard": {"sandbox_layer": dict(readable=[], launch=launch)}},
        templates={"functional": dict(team_token_budget=CAP, seat_token_budgets=dict.fromkeys(roles, CAP // 2))}))
    write_json(root / "ledger.json", dict(this_experiment=spend, prior_experiments=zero,
                                          charged_tokens_total=6000, spend_cap=CAP))
    write_json(root / "oos-manifest.json", {"example": True})
    digest = file_hash(root / "oos-manifest.json")
    write_json(root / "progress.json", dict(active=None, completed=[CELL], stopped=None, failed={}, notes={},
               complete=True, attempts={CELL: [dict(trial=CELL, status="ok")]}, manifest_sha256=digest))
    row = dict(experiment=root.name, trial=CELL, template="functional", binding="hard", status="ok",
               model="gpt-6.2-sol", infrastructure_id="infra", budget_policy="rolling", team_token_budget=CAP,
               charged_tokens=6000, total_tokens=12000, actual_rounds=3, manifest_sha256=digest)
    with (root / "registry.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    write_json(directory / "summary.json", dict(data_id="dev", model_id="model", code=CODE,
                                                 charged_tokens=6000, total_tokens=12000))
    write_json(directory / "agent_ledger.json", {agent: dict(
        status="ok", role=role, unspent_charged_tokens=0, round_charged_tokens=[1000] * 3,
        tokens=dict(sessions=3, charged_tokens=3000, total_tokens=6000)) for agent, role in roles.items()})
    write_json(directory / "behavior/summary.json", dict(
        simulated=False, behavior_status="verified", rounds_played=3, rounds_planned=2, selected=1,
        accepted=3, scored=3, repeated_jobs=0, totals=spend, team_pool_remaining=pool, unspent=pool,
        team_token_budget=CAP, stop_reason="no_new_scored_factor"))
    write_json(directory / "behavior/runtime/summary.json", dict(
        simulated=False, status="verified", finished=True, partial=False, open_sessions=0,
        pending_jobs=0, queued=4, completed=4, failed=0, closed_sessions=6, charged_tokens=6000,
        poll_charged=0, busy_refusals=0, foreground_timeouts=0))
    write_json(directory / "org-check.json", dict(problems=[], carried_out=0))
    write_json(directory / "leak-screen.json", dict(network=[], later_data_paths=[], factors=[]))
    write_json(directory / "resource-summary.json", dict(
        samples=3, cpu_samples=3, error_count=0, max_active_agents=3, max_outstanding_jobs=6))
    write_json(directory / "resources.jsonl", {"sample": 1})
    events = []
    for number in range(1, 4):
        if number == 3:
            events.append(dict(type="rolling_extend", round=number))
        for agent, role in roles.items():
            phase = "direct" if agent == "lead1" else ("support" if number == 1 else "research")
            label = f"{number:02}-{agent}-{phase}-1"
            usage = dict(total_tokens=2000, charged_tokens=1000)
            write_json(directory / "sessions" / label / "token-usage.jsonl", usage)
            session = dict(session=label, agent=agent, phase=phase, round=number)
            events.extend([dict(session, type="session_started"), dict(session, type="session_ended", tokens=usage),
                           dict(session, type="context_dispatch", role="support" if phase == "support" else role,
                                brief_chars=120, prompt_chars=200)])
    events.append(dict(type="rolling_close", remaining=pool, rounds=3, reason="no_new_scored_factor"))
    write_events(directory, events)
    return directory


def test_rollover_and_team_pool_pass(trial):
    assert review(trial.parent.parent) == []
    report = read(trial / "review.json")
    assert report["checks_passed"] and report["rounds_played"] == 3
    assert report["team_pool_remaining"] == report["unused_tokens"] == CAP - 6000
    assert report["context_dispatch"]["sessions"] == 6
    assert report["context_dispatch"]["roles"]["support"]["charged_tokens"] == 1000
    assert report["context_dispatch"]["roles"]["code"]["sessions"] == 2


def test_source_scope_is_identical_in_standalone_and_launch_reviews(trial, monkeypatch):
    original = trajectory.CODE_DIRS
    monkeypatch.setattr(common, "code_identity", lambda: CODE if "functional_v3" in trajectory.CODE_DIRS else {})
    assert review(trial.parent.parent) == []
    assert trajectory.CODE_DIRS == original
    with host.installed():
        assert review(trial.parent.parent) == []
    assert trajectory.CODE_DIRS == original


@pytest.mark.parametrize("path,updates", [
    ("../../progress.json", {"complete": False}),
    ("../../ledger.json", {"charged_tokens_total": 6001}),
    ("../../oos-manifest.json", {"changed": True}),
    ("summary.json", {"code": {"source_sha256": "b" * 64}}),
    ("org-check.json", {"carried_out": 1}),
    ("leak-screen.json", {"network": ["violation"]}),
    ("resource-summary.json", {"error_count": 1}),
    ("resource-summary.json", {"max_active_agents": 4}),
    ("behavior/summary.json", {"team_pool_remaining": 0}),
    ("behavior/summary.json", {"stop_reason": "budget_overrun"}),
    ("behavior/summary.json", {"rounds_played": 2}),
    ("behavior/runtime/summary.json", {"open_sessions": 1}),
    ("behavior/runtime/summary.json", {"closed_sessions": 5}),
    ("sessions/01-r01-support-1/token-usage.jsonl", {"charged_tokens": 1010}),
])
def test_bad_receipts_are_retained_for_review(trial, path, updates):
    write_json(trial / path, {**read(trial / path), **updates})
    attention = review(trial.parent.parent)
    report = read(trial / "review.json")
    assert attention and report["attention"] == attention and not report["checks_passed"]


@pytest.mark.parametrize("change", ["missing", "duplicate", "wrong_role", "empty", "wrong_session", "no_extension"])
def test_dispatch_and_extension_integrity(trial, change):
    events = [json.loads(line) for line in (trial / "events.jsonl").read_text().splitlines()]
    if change == "missing":
        events.pop(2)
    elif change == "duplicate":
        events[5] = events[2]
    elif change == "wrong_role":
        events[5]["role"] = "code"
    elif change == "empty":
        events[2]["prompt_chars"] = 0
    elif change == "wrong_session":
        events[2]["session"] = "unmetered"
    else:
        events = [e for e in events if e["type"] != "rolling_extend"]
    write_events(trial, events)
    assert review(trial.parent.parent)


def test_missing_telemetry_writes_a_failed_receipt(trial):
    (trial / "resource-summary.json").unlink()
    assert "resource-summary.json" in review(trial.parent.parent)[0]
    assert not read(trial / "review.json")["checks_passed"]
