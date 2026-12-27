"""Offline accounting of Committee ballots and Pods transfers on the development run."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from orchestrator.events import read_events
from orchestrator.org import template
from orchestrator.org.broker import GateBook
from orchestrator.org.rules import Rules
from qrbase.artifacts import write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or unsafe receipt: {path.name}")
    return json.loads(path.read_bytes())


def one(rows, kind):
    found = rows.get(kind, [])
    require(len(found) == 1, f"Expected one {kind}")
    return found[0]


def _sessions(trial, events, rules, rounds, ledger):
    """Allocation sessions run before the target round opens. The broker still labels them R-1."""
    starts, active, costs, briefs = set(), {}, defaultdict(Counter), defaultdict(list)
    for event in events:
        kind = event["type"]
        if kind not in {"session_started", "session_ended", "allocation", "gate_vote"}:
            continue
        agent, phase = event["agent"], event["phase"]
        expected = "research" if agent in rules.workers else "allocate" if rules.allocator else "gate"
        n = event["round"] + int(phase == "allocate" and kind != "allocation")
        require(phase == expected and agent in rules.seats and 1 <= n <= rounds, "Unexpected seat or phase")
        if kind in {"allocation", "gate_vote"}:
            require(active.get(agent, (None,))[0] == n and phase == (
                "allocate" if kind == "allocation" else "gate"), "Decision outside manager session")
            continue
        label = event["session"]
        if kind == "session_started":
            require(label not in starts and agent not in active, "Duplicate session")
            starts.add(label)
            active[agent] = (n, label)
            if agent in rules.managers:
                folder = trial / "sessions" / label
                require(label not in ("", ".", "..") and Path(label).name == label and not folder.is_symlink()
                        and not folder.parent.is_symlink(), "Unsafe session path")
                briefs[n, agent].append(read(folder / "brief.json"))
        else:
            require(active.pop(agent, None) == (n, label), "Session mismatch")
            counts = costs[n, agent]
            counts["sessions"] += 1
            for key in ("total_tokens", "charged_tokens"):
                value = event["tokens"][key]
                require(type(value) is int and value >= 0, "Invalid meter")
                counts[key] += value
    require(not active and set(ledger) == set(rules.seats), "Open session or missing seat")
    for agent, entry in ledger.items():
        actual = sum((costs[n, agent] for n in range(1, rounds + 1)), Counter())
        require(entry["role"] == rules.seats[agent].role and all(
            actual[key] == entry["tokens"].get(key, 0) for key in ("sessions", "charged_tokens", "total_tokens")
        ), "Session and seat totals differ")
    return costs, briefs


def _committee(n, rows, records, book, briefs):
    request, result = one(rows, "gate_queue"), one(rows, "gate_result")
    queued = book.queue(n, records)
    require(queued == request["factor_ids"] and book.overflow[n] == request["beyond_cap"]
            and not request["sent_past_the_gate"] and not result["sent_past_the_gate"]
            and one(rows, "round_closed")["seq"] < request["seq"] < result["seq"], "Incorrect gate queue")
    for event in rows["gate_vote"]:
        require(request["seq"] < event["seq"] < result["seq"] and event["agent"] in book.seats
                and event["reasons"].keys() == event["votes"].keys(), "Invalid ballot")
        book.vote(event["agent"], n, {"votes": {
            key: {"vote": vote, "reason": event["reasons"][key]} for key, vote in event["votes"].items()}})
    # Later votes replace earlier ones by the same reviewer. A blank is an abstention.
    decisions = book.close(n)
    yes = sorted(key for key, item in decisions.items() if item["approvals"] >= book.needed)
    require(decisions == result["results"] and yes == result["approved"]
            and sorted(set(decisions) - set(yes)) == result["rejected"]
            and sorted(k for k, v in decisions.items() if not v["reviewed"]) == result["never_reviewed"],
            "Ballots and gate results differ")
    votes = book.votes.get(n, {})
    members = {}
    for agent in book.seats:
        for brief in briefs[n, agent]:
            require(brief["round_judged"] == n and brief["votes_needed"] == book.needed
                    and [r["id"] for r in brief["queue"]] == queued, "Committee received different queue")
        ballot = votes.get(agent, {})
        members[agent] = {"votes": len(ballot), "approvals": sum(v["vote"] == "approve" for v in ballot.values())}
    for phase in rows["org_phase"]:
        require(phase["output"] == book.voted_all(phase["agent"], n), "Incomplete ballot receipt")
    counts = Counter(d["approvals"] + d["rejections"] for key, d in decisions.items() if key in queued)
    evaluations = [e for e in rows["evaluate"] if e["phase"] == "gate"]
    tests = Counter((tuple(e["factor_ids"]), json.dumps(e["folds"], sort_keys=True)) for e in evaluations)
    return dict(queued=len(queued), overflow=len(book.overflow[n]), zero_votes=counts[0],
                partial_votes=counts[1] + counts[2], full_votes=counts[3],
                approved=len(yes), approved_with_two=sum(d["approvals"] == 2 for d in decisions.values()),
                rejected_with_votes=sum(d["reviewed"] and d["approvals"] < book.needed for d in decisions.values()),
                members=members, evaluation_requests=len(evaluations), distinct_evaluation_requests=len(tests))


def _pods(n, rows, rules, records, briefs, spent, selected):
    targets = one(rows, "adaptive_grant")["targets"]
    calls, updates = rows["allocation"], rows["org_round_budgets"]
    require(bool(calls) == (n > 1) and len(updates) <= 1, "Missing or unexpected allocation")
    moves = calls[-1]["moves"] if calls else {}
    require(not moves or updates, "Missing seat transfers")
    base = updates[0]["base"] if updates else targets
    require(set(base) == set(rules.workers) and all(type(v) is int and v >= 0 for v in base.values()),
            "Invalid initial targets")
    limit = int(rules.template.knob["reallocation_rate"] * sum(base.values()))
    groups = rules.groups("pod")
    for call in calls:
        values = call["moves"]
        require(call["seq"] < one(rows, "round_opened")["seq"] and set(values) <= set(groups)
                and all(type(v) is int for v in values.values()) and sum(values.values()) == 0
                and sum(max(v, 0) for v in values.values()) == call["moved"] <= limit == call["max_move"],
                "Invalid CIO allocation")
    if updates:
        shift = updates[0]["moves"]
        require(set(shift) <= set(base) and updates[0]["allocation"] == targets
                and all(base[a] + shift.get(a, 0) == targets[a] >= 0 for a in base), "Seat transfers differ")
    scores = {e["scope"]: e for e in rows["scope_base"]}
    require(len(rows["scope_base"]) == len(scores) == len(groups) and set(scores) == set(groups),
            "Missing pod scores")
    output = {}
    for pod in groups:
        members = rules.members(pod)
        before, after = sum(base[a] for a in members), sum(targets[a] for a in members)
        require(after - before == moves.get(pod, 0), "Pod transfer not applied")
        for brief in briefs[n, rules.allocator]:
            view = brief["pods"][pod]
            require(brief["for_round"] == n and brief["max_move_tokens"] == limit
                    and view["round_budget"] == before and view["best_set_cv_pnl_bps"] == scores[pod]["cv_pnl_bps"]
                    and view["best_set_cv_se_bps"] == scores[pod]["cv_se_bps"], "Incorrect CIO brief")
        scored = [r["id"] for r in records if r["agent"] in members and r["status"] == "accepted"]
        output[pod] = dict(before=before, moved=after - before, after=after, charged_tokens=sum(spent[a] for a in members),
                           prior_cv_bps=scores[pod]["cv_pnl_bps"], scored=len(scored), distinct=len(set(scored)),
                           in_final=len(selected.intersection(scored)))
    return dict(pods=output, moved=calls[-1]["moved"] if calls else 0, max_move=limit if calls else 0)


def report(trial: Path, out: Path) -> dict:
    trial, out = Path(trial), Path(out)
    require(trial.resolve() != out.resolve(), "Do not overwrite the trial summary")
    path = trial / "events.jsonl"
    require(path.is_file() and not path.is_symlink(), "Missing event log")
    events = list(read_events(path))
    meta, summary = read(trial / "trial.json"), read(trial / "summary.json")
    ledger, selection = read(trial / "agent_ledger.json"), read(trial / "selection.json")
    org, rounds = meta["org"], meta["rounds"]
    name = org["template"]["name"]
    require(name in {"committee", "pods"} and org["binding"] == "hard" and org["budget_policy"] == "adaptive",
            "Expected a hard adaptive Committee or Pods trial")
    rules = Rules(template.load(name))
    require(org["template"] == rules.template.as_dict() and ledger == summary["agents"] and org == summary["org"],
            "Configuration or ledger mismatch")
    all_rows, by_round = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for event in events:
        kind = event["type"]
        all_rows[kind].append(event)
        if "round" in event:
            by_round[event["round"]][kind].append(event)
    start, finish = one(all_rows, "trial_started"), one(all_rows, "trial_finished")
    require(start["org"] == org and start["adapter"] == meta["adapter"] == summary["adapter"]
            and start["rounds"] == summary["rounds"] == rounds == len(all_rows["round_closed"])
            and start["seq"] < finish["seq"], "Incomplete trial")
    built = one(all_rows, "selection_built")
    require(selection == {**summary["selection"], "final_set": summary["final_set"]}
            and all(built[k] == v for k, v in selection.items()) and selection["rule"] == "team_union"
            and one(all_rows, "final_set")["factor_ids"] == selection["final_set"], "Selection mismatch")
    final = set(selection["final_set"])
    costs, briefs = _sessions(trial, events, rules, rounds, ledger)
    book = GateBook(rules.gate_seats, rules.gate_mode, rules.template.knob["votes_needed"]) if name == "committee" else None
    totals, details, known, transfers = Counter(), [], set(), {}
    for n in range(1, rounds + 1):
        rows = by_round[n]
        records = [item for e in rows["ledger_records"] for item in e["records"]]
        scored = [r for r in records if r["status"] == "accepted"]
        require(all(r["round"] == n and r["agent"] in rules.workers for r in records)
                and len(records) == len(rows["submission_scored"])
                and Counter((r["agent"], r["id"], r["pnl_bps"]) for r in scored) == Counter(
                    (r["agent"], r["factor_id"], r["score"]["pnl_bps"]) for r in rows["submission_scored"]
                    if r["status"] == "scored"), "Submission receipts differ")
        known.update(r["id"] for r in scored)
        require(len(known) == one(rows, "round_closed")["distinct_factors"], "Distinct factors differ")
        grant, budget = one(rows, "adaptive_grant"), one(rows, "round_budgets")
        spent = {a: costs[n, a]["charged_tokens"] for a in rules.workers}
        require(grant["targets"] == budget["targets"] and set(grant["targets"]) == set(spent)
                and spent == budget["charged"] == one(rows, "adaptive_settle")["charged"],
                "Worker grant or usage mismatch")
        if book:
            data = _committee(n, rows, records, book, briefs)
            expected = rules.managers if data["queued"] else ()
        else:
            data = _pods(n, rows, rules, records, briefs, spent, final)
            expected = rules.managers if n > 1 else ()
            if n > 1:
                transfers[str(n)] = rows["allocation"][-1]["moves"]
        require(sorted(e["agent"] for e in rows["org_phase"]) == sorted(expected), "Missing management phase")
        for phase in rows["org_phase"]:
            cost = costs[n, phase["agent"]]
            require(phase["sessions"] == cost["sessions"] > 0 and phase["charged"] == cost["charged_tokens"]
                    and phase["phase"] == ("gate" if book else "allocate"), "Management costs differ")
        def usage(seats, key):
            return sum(costs[n, agent][key] for agent in seats)
        amounts = dict(raw_tokens=usage(rules.seats, "total_tokens"), charged_tokens=usage(rules.seats, "charged_tokens"),
                       management_raw_tokens=usage(rules.managers, "total_tokens"),
                       management_charged_tokens=usage(rules.managers, "charged_tokens"))
        totals.update(amounts)
        details.append(dict(round=n, scored=len(scored), **amounts, **data))
    stats = summary["collaboration"]["org"]
    require((book.stats() == stats["gate"] if book else transfers == stats["allocation"]),
            "Organization summary differs")
    eligible = book.passed if book else known
    pool = selection["team_pool"]
    require(len(known) == finish["distinct_factors"] and len(eligible) == pool["accepted"]
            and final <= set(pool["factor_ids"]) <= eligible, "Selection outside eligible library")
    require(totals["charged_tokens"] == summary["charged_tokens"] <= org["team_token_budget"]
            and totals["raw_tokens"] == summary["total_tokens"], "Team costs differ")
    result = dict(verified=True, simulated="Scripted" in meta["adapter"] or meta["adapter"] == "FakeAdapter",
                  template=name, eligible=len(eligible), selected=len(final), rounds=details, **totals)
    write_json(out / "summary.json", result)
    return result
