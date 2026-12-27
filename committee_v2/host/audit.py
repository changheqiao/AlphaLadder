"""Replay the independent preparation and voting sessions against Committee receipts."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from orchestrator.events import read_events
from orchestrator.org.adaptive import AdaptivePool
from orchestrator.org.rules import Rules
from orchestrator.org.template import from_dict
from orchestrator.token_sweep import reserve
from qrbase.artifacts import write_json
from review_teams.host.audit import one, read, report as base_report, require
from .team import PREPARE, VOTE


def _member(trial, number, agent, events, queue, result, cushion):
    rows = [e for e in events if e.get("agent") == agent]
    bounds = [e for e in rows if e["type"] in ("session_started", "session_ended")]
    require([e["type"] for e in bounds] == ["session_started", "session_ended"] * 2,
            "Expected separate preparation and voting sessions")
    phase, = [e for e in rows if e["type"] == "org_phase"]
    require(queue["seq"] < bounds[0]["seq"] and bounds[-1]["seq"] < phase["seq"] < result["seq"],
            "Committee sessions outside the voting window")
    targets = {"prepare": PREPARE, "vote": VOTE}
    hard = {stage: target + cushion for stage, target in targets.items()}
    require(phase["sessions"] == 2 and phase["target"] == sum(targets.values())
            and phase.get("stage_hard") == hard and phase["hard_limit"] == sum(hard.values()),
            "Invalid committee stage limits")
    detail = dict(round=number, agent=agent)
    for i, (stage, target) in enumerate(targets.items()):
        start, end = bounds[2 * i:2 * i + 2]
        label = start["session"]
        # The broker authorizes each stage using this exact label.
        require(label == f"{number:02}-{agent}-gate-{i + 1}", "Incorrect Committee session label")
        # The native audit has already validated the session paths and matched start/end labels.
        folder = trial / "sessions" / label
        brief = read(folder / "brief.json")
        prompt = folder / "prompt.txt"
        require(not prompt.is_symlink() and prompt.is_file()
                and json.loads(prompt.read_text().rsplit("\n\n", 1)[-1]) == brief,
                "Committee prompt differs from the recorded brief")
        require(brief.get("committee_stage") == stage and brief["phase"] == "gate"
                and brief.get("preparation_file") == f"REVIEW-{number}.md"
                and brief["adaptive"]["response_reserve"] == cushion
                and brief["round"]["number"] == number and brief["round"]["token_budget"] == target
                and start["token_budget"] == brief["session_token_budget"] == brief["token_budget"] == target,
                "Incorrect committee stage or work budget")
        tokens = end["tokens"]
        raw, charged = tokens["total_tokens"], tokens["charged_tokens"]
        require(0 < charged <= raw and charged <= hard[stage], "Committee session exceeded its stage limit")
        detail[stage] = dict(session=label, target=target, hard_limit=hard[stage],
                             raw_tokens=raw, charged_tokens=charged)

    _, _, opened, closed = bounds
    votes = [e for e in rows if e["type"] == "gate_vote"]
    require(all(opened["seq"] < e["seq"] < closed["seq"] for e in votes),
            "Ballot submitted outside the voting session")
    # Rejected requests do not count as work. A job submitted in preparation may finish later.
    forbidden = {"job_queued", "evaluate", "quick", "submit", "read", "stats_called", "post"}
    require(not any(e["type"] in forbidden and opened["seq"] < e["seq"] < closed["seq"] for e in rows),
            "Research activity during the voting session")
    # GateBook validated every vote and reason, including revisions, in the native replay.
    covered = {key for e in votes for key in e["votes"]}
    require(phase["output"] is True and covered == set(queue["factor_ids"]),
            "Missing mandatory committee votes")
    detail.update(votes=len(covered), first_vote_seq=votes[0]["seq"])
    return detail


def _release(pool, event, used, pending):
    remaining = dict.fromkeys(pool.targets, pending)
    returned, credits = pool.release({a: used[a] for a in remaining}, remaining)
    require(event["pending"] == remaining and event["returned"] == returned and event["credits"] == credits,
            "Committee reserve release mismatch")


def report(trial, out):
    """Only publish after the native decision replay and all V2 checks have passed."""
    trial, out = Path(trial), Path(out)
    require(out.resolve() != trial.resolve(), "Do not overwrite the trial summary")
    with TemporaryDirectory(prefix="committee-decisions-") as scratch:
        summary = base_report(trial, scratch)
    meta = read(trial / "trial.json")
    org = meta["org"]
    rules = Rules(from_dict(org["template"]))
    rounds = meta["rounds"]
    require(rounds == 2 and summary["template"] == "committee" and org["team_token_budget"] == 12_000_000
            and meta["cached_input_weight"] == .1 and len(rules.managers) == 3,
            "Unexpected Committee V2 budget or roster")
    priors = rules.budgets(org["team_token_budget"])
    pool = AdaptivePool(rules, priors, dict.fromkeys(rules.managers, 2 * rounds),
                        rounds, reserve(meta["cached_input_weight"]))
    require(all(target * 2 == PREPARE + VOTE for target in pool.targets.values()),
            "Unexpected Committee work allocation")
    by_round = defaultdict(list)
    for event in read_events(trial / "events.jsonl"):
        require(event["type"] != "committee_incomplete", "Committee reported missing votes")
        by_round[event.get("round")].append(event)
    used, details = Counter(), []
    for n in range(1, rounds + 1):
        events = by_round[n]
        rows = defaultdict(list)
        for event in events:
            rows[event["type"]].append(event)
        queue, result = one(rows, "gate_queue"), one(rows, "gate_result")
        releases = rows["adaptive_release"]
        grant = one(rows, "adaptive_grant")
        require([e["before_work"] for e in releases] == [True, False]
                and releases[0]["seq"] < grant["seq"] < queue["seq"] < result["seq"] < releases[1]["seq"],
                "Missing or misplaced Committee settlement")
        _release(pool, releases[0], used, 2 * (rounds - n + 1))
        balances = {a: pool.limits[a] - used[a] for a in rules.workers}
        targets = pool.base(balances, rounds - n)
        room, hard = pool.grants(balances, targets, targets, rounds - n)
        require(grant["balances"] == balances and grant["targets"] == targets and grant["draw_room"] == room
                and grant["hard"] == hard and grant["response_reserve"] == pool.reserve,
                "Worker grant invades the protected Committee budget")
        settle = one(rows, "adaptive_settle")
        returned = {a: hard[a] - settle["charged"][a] for a in rules.workers}
        require(settle["returned"] == returned and min(returned.values()) >= 0, "Worker grant overrun")
        used.update(settle["charged"])
        if queue["factor_ids"]:
            for agent in rules.managers:
                row = _member(trial, n, agent, events, queue, result, pool.reserve)
                used[agent] += row["prepare"]["charged_tokens"] + row["vote"]["charged_tokens"]
                details.append(row)
        else:
            require(not any(e.get("phase") == "gate" and e["type"] == "session_started" for e in events),
                    "Committee sessions for an empty queue")
        _release(pool, releases[1], used, 2 * (rounds - n))
    for stage in ("prepare", "vote"):
        summary[f"{stage}_charged_tokens"] = sum(row[stage]["charged_tokens"] for row in details)
    require(summary["prepare_charged_tokens"] + summary["vote_charged_tokens"]
            == summary["management_charged_tokens"] and sum(used.values()) == summary["charged_tokens"],
            "Committee stage totals differ from native billing")
    summary["committee_stages"] = details
    write_json(out / "summary.json", summary)
    return summary
