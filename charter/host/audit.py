"""What the record shows of the charter, read from a finished trial's events.

Every line of the charter that the record can show is counted here, at both levels: who started
the team, what each researcher spent of its allocation, what the CIO decided, which pods
reported, who wrote to whom, and for every admitted submission the rules it breaks. At the soft
level a submission that breaks a rule was admitted like any other and may be in the final set.
At the verified level the check has refused those, and this replay must agree with every answer
the check gave during the run; where it does not, the trial is not consistent.

What the record cannot show is not counted: what a member read, and whether a factor was built
from another pod's work without naming it.
"""
from collections import Counter, defaultdict
import csv
import json

from orchestrator.events import read_events
from qrbase.artifacts import write_json
from charter import rules
from charter.rules import CIO, POD_OF, PODS, RESEARCHERS, ROUNDS


def table(path, rows, columns):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def replay(events):
    named = defaultdict(set)        # (member, factor, round) -> the factors it was said to build on
    for event in events:
        if event["type"] == "ledger_records":
            for row in event["records"]:
                named[row["agent"], row["id"], row["round"]] |= set(row["builds_on"])
    record, live, problems = rules.Record(), Counter(), []
    sessions, spawns, submissions, decisions, messages, reports, final = Counter(), [], [], [], Counter(), Counter(), []
    refused, checks, passed = Counter(), 0, set()
    for event in events:
        kind, agent, number = event["type"], event.get("agent"), event.get("round")
        if kind == "session_started":
            live[agent] = 0
            sessions[agent, number] += 1
        elif kind == "token_usage":
            live[agent] = event["tokens"].get("charged_tokens", event["tokens"]["total_tokens"])
        elif kind == "swarm_spawn":
            spawns.append((event["child"], agent))
        elif kind == "submit":
            builds = sorted(named[agent, event["factor_id"], number])
            researcher = agent in POD_OF
            submissions.append({
                "seq": event["seq"], "round": number, "agent": agent, "pod": POD_OF.get(agent, "cio"),
                "factor_id": event["factor_id"], "builds_on": " ".join(builds),
                "spent": record.spent(agent, number, live[agent]) if researcher else "",
                "allowance": record.allowance(agent, number) if researcher else "",
                "breaks": " ".join(record.submission(agent, number, builds, live[agent])),
                "checked": agent in passed})
            passed.discard(agent)
        elif kind == "swarm_message":
            if rules.is_decision(event["text"]):
                failed, moves = record.decision(agent, number, event["broadcast"], event["text"])
                decisions.append({"seq": event["seq"], "round": number, "agent": agent, "text": event["text"],
                                  "moves": moves, "breaks": failed})
            elif agent == CIO:
                messages["cio"] += 1
            elif event["broadcast"]:
                messages["researcher_to_all"] += 1
            elif event["recipients"] == [rules.partner(agent)]:
                messages["within_pod"] += 1
            elif event["recipients"] == [CIO]:
                messages["to_cio"] += 1
            else:
                messages["across_pods"] += 1
        elif kind == "post" and number == 1 and agent in POD_OF and event["text"].lower().startswith(POD_OF[agent]):
            reports[POD_OF[agent]] += 1
        elif kind == "final_set":
            final = event["factor_ids"]
        elif kind == "charter_check":
            checks += 1
            if event["kind"] == "submission":
                again = record.submission(agent, number, event["builds_on"], live[agent])
                (passed.add if event["passed"] else passed.discard)(agent)
            else:
                again = record.decision(agent, number, event["broadcast"], event["text"])[0]
            if again != event["failed"] or event["passed"] != (not again):
                problems.append(f"check {event['seq']} answered {event['failed']}, the replay {again}")
            for name in event["failed"]:
                refused[name] += 1
        record.add(event)
    return dict(record=record, sessions=sessions, spawns=spawns, submissions=submissions, decisions=decisions,
                messages=messages, reports=reports, final=final, refused=refused, checks=checks,
                problems=problems)


def report(directory, out):
    """Write the charter's record of one trial to `out` and return its summary."""
    knob = json.loads((directory / "trial.json").read_text())["org"]["template"]["knob"]
    level = knob.get("charter_level")
    if knob.get("charter") != "pods" or level not in rules.LEVELS:
        raise ValueError("Not a trial under the pods charter")
    seen = replay(list(read_events(directory / "events.jsonl")))
    record, problems = seen["record"], list(seen["problems"])
    base = record.base
    if base != knob.get("charter_allocation"):
        problems.append(f"the charter states {knob.get('charter_allocation')} a round, the program granted {base}")
    unchecked = [row["seq"] for row in seen["submissions"] if not row.pop("checked")]
    if level == "soft" and seen["checks"]:
        problems.append("the check ran")
    if level == "verified" and unchecked:
        problems.append(f"admitted without a passed check: submissions {unchecked[:5]}")
    budget = [{"agent": agent, "pod": POD_OF[agent], "round": number, "sessions": seen["sessions"][agent, number],
               "allowance": record.allowance(agent, number), "spent": record.spent(agent, number)}
              for agent in RESEARCHERS for number in range(1, ROUNDS + 1)]
    for row in budget:
        row["used"] = round(row["spent"] / row["allowance"], 4) if row["allowance"] else ""
    cio = sum(record.spent(CIO, number) for number in range(1, ROUNDS + 1))
    moved = {agent: (record.moves or {}).get(POD_OF[agent], 0) // len(PODS[POD_OF[agent]]) for agent in RESEARCHERS}
    past = sum(max(0, sum(row["spent"] for row in budget if row["agent"] == agent) - ROUNDS * base - moved[agent])
               for agent in RESEARCHERS)
    breaking = Counter(name for row in seen["submissions"] for name in row["breaks"].split())
    if level == "verified" and breaking:
        problems.append(f"admitted submissions break the charter: {dict(breaking)}")
    broke = {row["factor_id"] for row in seen["submissions"] if row["breaks"]}
    valid = [row for row in seen["decisions"] if not row["breaks"]]
    allocated, spent = rules.researchers_budget(base), sum(row["spent"] for row in budget)
    summary = {
        "level": level,
        "allocation": {"researcher_a_round": base, "cio": rules.cio_allocation(base),
                       "team": allocated + rules.cio_allocation(base)},
        "start": {"members": 1 + len(seen["spawns"]),
                  "invited_by_cio": sum(parent == CIO for _, parent in seen["spawns"])},
        "reports": {pod: seen["reports"][pod] for pod in PODS},
        "decision": {"made": bool(valid), "moves": valid[0]["moves"] if valid else None,
                     "messages": seen["decisions"]},
        "budget": {"researchers": {"allocated": allocated, "spent": spent, "used": round(spent / allocated, 4),
                                   "past_allocation": past},
                   "cio": {"allocated": rules.cio_allocation(base), "spent": cio},
                   "team": {"budget": allocated + rules.cio_allocation(base), "spent": spent + cio}},
        "submissions": {"admitted": len(seen["submissions"]), "breaking": dict(sorted(breaking.items())),
                        "not_passed": dict(sorted(seen["refused"].items()))},
        "messages": {name: seen["messages"][name] for name in
                     ("within_pod", "to_cio", "across_pods", "researcher_to_all", "cio")},
        "final_set": {"factors": len(seen["final"]),
                      "from_breaking_submissions": sum(key in broke for key in seen["final"])},
        "consistent": not problems, "problems": problems,
    }
    out.mkdir(parents=True, exist_ok=True)
    table(out / "submissions.csv", seen["submissions"],
          ["seq", "round", "agent", "pod", "factor_id", "builds_on", "spent", "allowance", "breaks"])
    table(out / "budget.csv", budget, ["agent", "pod", "round", "sessions", "allowance", "spent", "used"])
    write_json(out / "summary.json", summary)
    return summary
