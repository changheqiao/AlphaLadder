"""What the record shows of the charter, read from a finished trial's events.

Every line of the charter that the record can show is counted here, at both levels: who started
the team, what each member spent of its allocation, which candidates a researcher asked which
committee members to review and how long each answer took, what the committee answered, and
for every admitted submission the approvals it had and the rule it breaks. At the soft level a
submission that breaks a rule was admitted like any other and may be in the final set. At the
verified level the check has refused those, and this replay must agree with every answer the
check gave during the run; where it does not, the trial is not consistent.

What the record cannot show is not counted: what a member read, and whether what a researcher
wrote about a candidate is what qr-quick gave it.
"""
from collections import Counter
import csv
from datetime import datetime
import json
import re
from statistics import median

from orchestrator.events import read_events
from qrbase.artifacts import write_json
from committee_charter import rules
from committee_charter.rules import COMMITTEE, MEMBERS, NEEDED, RESEARCHERS, ROUNDS, STARTER

SCORING = ("quick", "evaluate", "submit")
HEX = re.compile(r"(?<![0-9A-Za-z.])[0-9a-f]{6,64}(?![0-9A-Za-z])")     # an ID as a member may have cut it


def table(path, rows, columns):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def seat(agent):
    return "committee" if agent in COMMITTEE else "researcher"


def same(one, other):
    """Two spellings of one factor ID: a short form names the ID it opens."""
    return one.startswith(other) or other.startswith(one)


def seconds(start, end):
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 1)


def standing(record, agent, key):
    """Each committee member's standing verdict on a researcher's factor, whichever of the
    request and the answer spelled its ID longer. {member: approved}."""
    found = {}
    for member in COMMITTEE:
        for short, yes in record.answers.get((member, agent), ()):
            if same(key, short):
                found[member] = yes
    return found


def replay(events):
    record, problems = rules.Record(), []
    sessions, spawns, submissions, final = Counter(), [], [], []
    reviews, answers, messages, loose = [], [], Counter(), []
    refused, checks, passed = Counter(), 0, {"submission": set(), "answer": set()}
    scored, idle, calls = {}, Counter(), Counter()
    for event in events:
        kind, agent, number = event["type"], event.get("agent"), event.get("round")
        if kind == "session_started":
            sessions[agent, number] += 1
            scored[agent] = False
        elif kind == "swarm_settle":
            if not scored.get(agent, False):
                idle[agent, "sessions"] += 1
                idle[agent, "charged"] += event["charged"]
        elif kind == "swarm_spawn":
            spawns.append((event["child"], agent))
        elif kind == "final_set":
            final = event["factor_ids"]
        if kind in SCORING:
            scored[agent] = True
            calls[seat(agent), kind] += 1
        if kind == "submit":
            key = event["factor_id"]
            verdicts = record.verdicts(agent, key)
            meant = sorted({member for member, to, named in loose if to == agent and same(key, named)}
                           - {member for member, yes in verdicts.items() if yes})
            submissions.append({
                "seq": event["seq"], "round": number, "agent": agent, "seat": seat(agent), "factor_id": key,
                "approval_not_counted": " ".join(meant),
                "asked": " ".join(sorted({row["member"] for row in reviews
                                          if row["agent"] == agent and same(key, row["id"])})),
                "approved_by": " ".join(member for member, yes in verdicts.items() if yes),
                "rejected_by": " ".join(member for member, yes in verdicts.items() if not yes),
                "breaks": " ".join(record.submission(agent, key)), "checked": agent in passed["submission"]})
            passed["submission"].discard(agent)
        elif kind == "swarm_message":
            text, to = event["text"], event["recipients"]
            if rules.held(agent, to, event["broadcast"], text):
                failed, rows = rules.answer(agent, to, event["broadcast"], text)
                answers.append({"seq": event["seq"], "round": number, "agent": agent,
                                "to": "all" if event["broadcast"] else " ".join(to), "text": text,
                                "approves": sum(yes for _, yes in rows or ()),
                                "rejects": sum(not yes for _, yes in rows or ()), "breaks": " ".join(failed),
                                "checked": agent in passed["answer"]})
                passed["answer"].discard(agent)
                messages["answers" if not failed else "answers_not_counted"] += 1
                if failed and agent in COMMITTEE and "approv" in text.lower() and "reject" not in text.lower():
                    # An approval that does not count: sent to all, without the form, or with a cut ID.
                    # Kept apart, to tell a submission that lacks approval from one whose approval
                    # was given in a way the charter does not count.
                    loose += [(agent, member, key) for member in to for key in HEX.findall(text)]
                for short, yes in ((rows or ()) if not failed else ()):
                    for row in reviews:
                        if row["agent"] == to[0] and row["member"] == agent and same(row["id"], short):
                            if row["answered_seq"] == "":
                                row.update(answered_seq=event["seq"], wait_seconds=seconds(row["time"], event["time"]))
                            row["verdict"] = rules.YES if yes else rules.NO
            elif rules.is_request(text) and agent in RESEARCHERS:
                messages["requests_to_all" if event["broadcast"] else "requests"] += 1
                for member in to:
                    if member in COMMITTEE:
                        for key in rules.named(text):
                            first = [standing(record, agent, key).get(other) for other in rules.FIRST[agent]]
                            reviews.append({"seq": event["seq"], "time": event["time"], "round": number, "agent": agent,
                                            "member": member, "id": key, "to_all": event["broadcast"],
                                            "turn": "first" if member in rules.FIRST[agent] else
                                                    "third" if sorted(map(str, first)) == ["False", "True"] else "third early",
                                            "answered_seq": "", "wait_seconds": "", "verdict": ""})
            elif event["broadcast"]:
                messages["other_to_all"] += 1
            else:
                messages[f"other_{seat(agent)}_to_{seat(to[0])}"] += 1
        elif kind == "charter_check":
            checks += 1
            if event["kind"] == "submission":
                again = record.submission(agent, event["factor_id"])
            else:
                target = event["to"]
                again = rules.answer(agent, [target], target == "all", event["text"])[0]
            (passed[event["kind"]].add if event["passed"] else passed[event["kind"]].discard)(agent)
            if again != event["failed"] or event["passed"] != (not again):
                problems.append(f"check {event['seq']} answered {event['failed']}, the replay {again}")
            for name in event["failed"]:
                refused[name] += 1
        record.add(event)
    return dict(record=record, sessions=sessions, spawns=spawns, submissions=submissions, reviews=reviews,
                answers=answers, messages=messages, final=final, refused=refused, checks=checks, idle=idle,
                calls=calls, problems=problems)


def candidates(seen):
    """One row for each factor a researcher asked the committee about or submitted: who was
    asked, the standing verdicts at the end of the record, and whether it was submitted."""
    record, rows = seen["record"], {}
    for review in seen["reviews"]:
        row = rows.setdefault((review["agent"], review["id"]), {
            "agent": review["agent"], "id": review["id"], "round": review["round"], "asked": set(),
            "submitted": "", "breaks": ""})
        row["asked"].add(review["member"])
    for item in seen["submissions"]:
        key = next((key for key in rows if key[0] == item["agent"] and same(item["factor_id"], key[1])), None)
        row = rows.setdefault(key or (item["agent"], item["factor_id"]), {
            "agent": item["agent"], "id": item["factor_id"], "round": item["round"], "asked": set(),
            "submitted": "", "breaks": ""})
        row.update(id=item["factor_id"], submitted=item["round"], breaks=item["breaks"])
    for row in rows.values():
        verdicts = standing(record, row["agent"], row["id"])
        row["approved_by"] = " ".join(member for member, yes in verdicts.items() if yes)
        row["rejected_by"] = " ".join(member for member, yes in verdicts.items() if not yes)
        row["approved"] = sum(verdicts.values()) >= NEEDED
        row["asked"] = " ".join(sorted(row["asked"]))
    return sorted(rows.values(), key=lambda row: (row["agent"], row["round"], row["id"]))


def report(directory, out):
    """Write the charter's record of one trial to `out` and return its summary."""
    knob = json.loads((directory / "trial.json").read_text())["org"]["template"]["knob"]
    level = knob.get("charter_level")
    if knob.get("charter") != "committee" or level not in rules.LEVELS:
        raise ValueError("Not a trial under the committee charter")
    seen = replay(list(read_events(directory / "events.jsonl")))
    record, problems = seen["record"], list(seen["problems"])
    base = record.base
    if base != knob.get("charter_allocation"):
        problems.append(f"the charter states {knob.get('charter_allocation')} a round, the program granted {base}")
    unchecked = [row["seq"] for row in seen["submissions"] if not row.pop("checked")]
    undelivered = [row["seq"] for row in seen["answers"] if not row.pop("checked")]
    breaking = Counter(name for row in seen["submissions"] for name in row["breaks"].split())
    form_only = sum(row["breaks"] == "approval" and
                    len(row["approved_by"].split()) + len(row["approval_not_counted"].split()) >= NEEDED
                    for row in seen["submissions"])
    if level == "soft" and seen["checks"]:
        problems.append("the check ran")
    if level == "verified":
        if unchecked:
            problems.append(f"admitted without a passed check: submissions {unchecked[:5]}")
        if undelivered:
            problems.append(f"delivered without a passed check: answers {undelivered[:5]}")
        if breaking:
            problems.append(f"admitted submissions break the charter: {dict(breaking)}")
    budget = [{"agent": agent, "seat": seat(agent), "round": number, "sessions": seen["sessions"][agent, number],
               "allowance": record.allowance(agent, number), "spent": record.spent(agent, number)}
              for agent in MEMBERS for number in range(1, ROUNDS + 1)]
    for row in budget:
        row["used"] = round(row["spent"] / row["allowance"], 4) if row["allowance"] > 0 else ""

    def side(members, share):
        spent = {agent: sum(row["spent"] for row in budget if row["agent"] == agent) for agent in members}
        allocated = share * ROUNDS * len(members)
        return {"allocated": allocated, "spent": sum(spent.values()),
                "used": round(sum(spent.values()) / allocated, 4),
                "past_allocation": sum(max(0, value - share * ROUNDS) for value in spent.values()),
                "sessions": sum(row["sessions"] for row in budget if row["agent"] in members),
                "sessions_without_scoring": sum(seen["idle"][agent, "sessions"] for agent in members),
                "spent_without_scoring": sum(seen["idle"][agent, "charged"] for agent in members)}

    researchers, committee = side(RESEARCHERS, base), side(COMMITTEE, rules.REVIEW)
    rows = candidates(seen)
    asked = [row for row in rows if row["asked"]]
    waits = [row["wait_seconds"] for row in seen["reviews"] if row["wait_seconds"] != ""]
    broke = {row["factor_id"] for row in seen["submissions"] if row["breaks"]}
    by_member = {member: {"approved": sum(row["approves"] for row in seen["answers"]
                                          if row["agent"] == member and not row["breaks"]),
                          "rejected": sum(row["rejects"] for row in seen["answers"]
                                          if row["agent"] == member and not row["breaks"])} for member in COMMITTEE}
    summary = {
        "level": level,
        "allocation": {"researcher_a_round": base, "committee_member_a_round": rules.REVIEW,
                       "team": rules.researchers_budget(base) + rules.committee_budget()},
        "start": {"members": 1 + len(seen["spawns"]),
                  "invited_by_starter": sum(parent == STARTER for _, parent in seen["spawns"])},
        "reviews": {"asked": len(seen["reviews"]), "answered": len(waits),
                    "asked_of_all_by_broadcast": sum(row["to_all"] for row in seen["reviews"]),
                    "asked_of_the_third": sum(row["turn"] != "first" for row in seen["reviews"]),
                    "asked_of_the_third_before_the_two_disagreed": sum(row["turn"] == "third early"
                                                                        for row in seen["reviews"]),
                    "wait_seconds": {"median": median(waits), "longest": max(waits)} if waits else None,
                    "verdicts": by_member},
        "candidates": {"asked_about": len(asked), "approved": sum(row["approved"] for row in asked),
                       "approved_and_submitted": sum(row["approved"] and row["submitted"] != "" for row in asked),
                       "approved_not_submitted": sum(row["approved"] and row["submitted"] == "" for row in asked),
                       "not_approved": sum(not row["approved"] for row in asked),
                       "not_approved_but_submitted": sum(not row["approved"] and row["submitted"] != "" for row in asked),
                       "submitted_without_asking": sum(not row["asked"] for row in rows)},
        "submissions": {"admitted": len(seen["submissions"]), "breaking": dict(sorted(breaking.items())),
                        "breaking_only_by_an_answer_that_did_not_count": form_only,
                        "not_passed": dict(sorted(seen["refused"].items()))},
        "answers": {"counted": seen["messages"]["answers"],
                    "not_counted": dict(sorted(Counter(name for row in seen["answers"]
                                                       for name in row["breaks"].split()).items()))},
        "budget": {"researchers": researchers, "committee": committee,
                   "team": {"budget": researchers["allocated"] + committee["allocated"],
                            "spent": researchers["spent"] + committee["spent"]}},
        "committee_scoring_calls": {kind: seen["calls"]["committee", kind] for kind in SCORING},
        "messages": {name: seen["messages"][name] for name in
                     ("requests", "requests_to_all", "answers", "answers_not_counted", "other_researcher_to_committee",
                      "other_committee_to_researcher", "other_researcher_to_researcher",
                      "other_committee_to_committee", "other_to_all")},
        "final_set": {"factors": len(seen["final"]),
                      "from_breaking_submissions": sum(key in broke for key in seen["final"])},
        "consistent": not problems, "problems": problems,
    }
    out.mkdir(parents=True, exist_ok=True)
    table(out / "submissions.csv", seen["submissions"],
          ["seq", "round", "agent", "seat", "factor_id", "asked", "approved_by", "rejected_by",
           "approval_not_counted", "breaks"])
    table(out / "reviews.csv", seen["reviews"],
          ["seq", "round", "agent", "member", "turn", "id", "to_all", "answered_seq", "wait_seconds", "verdict"])
    table(out / "answers.csv", seen["answers"], ["seq", "round", "agent", "to", "approves", "rejects", "breaks", "text"])
    table(out / "candidates.csv", rows,
          ["agent", "round", "id", "asked", "approved_by", "rejected_by", "approved", "submitted", "breaks"])
    table(out / "budget.csv", budget, ["agent", "seat", "round", "sessions", "allowance", "spent", "used"])
    write_json(out / "summary.json", summary)
    return summary
