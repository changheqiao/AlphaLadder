"""The rule checker: how much of a run was outside its template.

It reads two files of a trial, `trial.json` (which carries the template and the binding) and
`events.jsonl`, and nothing else. Every `org_action` event holds an action and the target the
broker judged; the checker puts each one through the same rule function (`Rules.breach`) and counts.

    actions            every rule-relevant action the seats took (reads, posts, submissions, draws,
                       handovers between stages)
    outside            those the template forbids: carried out under soft binding (`breach`),
                       refused under hard binding (`refused`)
    rule_breaking_share   outside / actions

It also checks the log against itself and reports every disagreement in `problems`:

- an action whose logged rule or outcome differs from what the rule function gives for the binding;
- a board post in a channel its author's seat does not post to, with no breach on record;
- a factor sent past the gate, or tokens drawn past an allocation, with no breach on record;
- in a team with two leads, a submission whose logged share counts differ from a recount of the
  log, or whose share differs from the template's for the directions on record;
- in a team with stages, a submission whose logged judgement differs from what the step's logged
  inboxes give, a factor submitted from outside the stage that writes factors, or work sent back,
  with no breach on record;
- under hard binding, any of these effects at all, and any factor that a worker was given by
  `qr-library`, evaluated or nominated without one of the seats its role reads having submitted it
  or the factor having been handed to the worker for its step.

What the log cannot show is not checked: the content of a ledger or board read (the log holds
their size only), and which factors a gate had let through when a seat read the library. For
those the checker has the broker's own record of the request and nothing to hold against it.

    python -m orchestrator.org.checker runs/trials/<trial> [...]
"""
import json
from pathlib import Path
import sys

from orchestrator.events import read_events
from orchestrator.org.rules import RULES, Rules
from orchestrator.org.template import from_dict

OUTCOMES = ("within", "breach", "refused")


def expected_outcome(rule, binding):
    return "within" if rule is None else ("refused" if binding == "hard" else "breach")


def check(directory):
    directory = Path(directory)
    trial = json.loads((directory / "trial.json").read_text())
    org = trial.get("org")
    if org is None:
        raise ValueError(f"{directory} is not a run from an organization template")
    rules, binding = Rules(from_dict(org["template"])), org["binding"]
    by_action, by_rule, by_role, by_round, problems = {}, {}, {}, {}, []
    breaches = {"post": {}, "gate": set(), "draw": set(), "stage": set(), "back": {}}   # effects a breach accounts for
    posts, sent, drawn, carried_out_logged = [], {}, {}, 0
    submitted, received = {}, []                                 # factor -> its authors; factors workers were given
    holders, lines = {}, {}             # worker -> the leads whose direction it holds; (worker, round) -> line -> count
    handed, item_of = {}, {}            # seat -> what its open step handed it; factor -> the idea it was written for
    outside_stage, backs = [], {}       # submissions from outside the writing stage; (seat, round) -> work sent back
    for event in read_events(directory / "events.jsonl"):
        kind = event["type"]
        if kind == "org_action":
            agent, action, target = event["agent"], event["action"], event["target"]
            rule = rules.breach(agent, action, target)
            outcome = expected_outcome(rule, binding)
            carried_out_logged += event["outcome"] == "breach"
            if rule != event["rule"] or outcome != event["outcome"]:
                problems.append({"seq": event["seq"], "problem": "the log disagrees with the rule function",
                                 "logged": [event["rule"], event["outcome"]], "replayed": [rule, outcome]})
            for table, key in ((by_action, action), (by_role, rules.seats[agent].role), (by_round, str(event["round"]))):
                row = table.setdefault(key, dict.fromkeys(OUTCOMES, 0))
                row[outcome] += 1
            if rule is not None:
                by_rule[rule] = by_rule.get(rule, 0) + 1
            if action == "submit" and "line" in target:
                # Two leads: the counts the broker judged, against a recount of the log.
                counts = lines.setdefault((agent, event["round"]), {})
                share = rules.line_weights(tuple(sorted(holders.get(agent, ())))).get(target["line"])
                if (target["line_count"], target["count"]) != (counts.get(target["line"], 0), sum(counts.values())) \
                        or share is None or abs(share - target["line_weight"]) > 1e-9:
                    problems.append({"seq": event["seq"], "problem": "a submission's share counts differ from the log",
                                     "logged": [target["line_count"], target["count"], target["line_weight"]],
                                     "recounted": [counts.get(target["line"], 0), sum(counts.values()), share]})
                if event["outcome"] != "refused":
                    counts[target["line"]] = counts.get(target["line"], 0) + 1
            if action == "submit" and "pipeline" in target:
                # Stages: "handed" means a seat of the writing stage, on an idea its step handed it.
                mine = handed.get(agent, set())
                ideas = mine | {item_of.get(key) for key in mine}
                was = "handed" if rules.stage(agent) == rules.submit_stage and target.get("item") in ideas - {None} \
                    else "outside"
                if was != target["pipeline"]:
                    problems.append({"seq": event["seq"], "problem": "a submission's stage judgement differs from "
                                     "the step's inboxes", "logged": target["pipeline"], "replayed": was})
                if event["outcome"] != "refused" and target.get("item") is not None:
                    item_of[event.get("factor_id")] = target["item"]
            if outcome == "breach":
                if action == "submit" and target.get("pipeline") == "outside":
                    breaches["stage"].add((agent, event.get("factor_id")))
                if action == "handover":
                    key = (agent, event["round"])
                    breaches["back"][key] = breaches["back"].get(key, 0) + 1
                if action == "post":
                    key = (agent, event["round"], target["channel"])
                    breaches["post"][key] = breaches["post"].get(key, 0) + 1
                elif action == "submit" and rule == "accept.gate":
                    breaches["gate"].add(event.get("factor_id"))
                elif action == "draw":
                    breaches["draw"].add((agent, event["round"]))
        elif kind == "submit":
            submitted.setdefault(event["factor_id"], set()).add(event["agent"])
            if rules.stages and rules.stage(event["agent"]) != rules.submit_stage:
                outside_stage.append(event)
        elif kind in {"read", "evaluate", "nominate"} and event.get("phase") == "research" and "factor_ids" in event:
            received.append((event, frozenset(handed.get(event["agent"], ()))))
        elif kind == "directions" and event["binds"]:
            for worker in event["given"]:
                holders.setdefault(worker, set()).add(event["agent"])
        elif kind == "org_step":
            for seat, keys in event["inbox"].items():
                handed[seat] = set(keys) | set(event["returned"].get(seat, []))
        elif kind == "handover" and event["kind"] == "back":
            key = (event["agent"], event["round"])
            backs[key] = backs.get(key, 0) + 1
        elif kind == "round_closed":
            posts.extend(event["posts"])
        elif kind == "gate_queue":
            sent[event["round"]] = event["sent_past_the_gate"]
        elif kind == "org_round_budgets":
            drawn[event["round"]] = event["drawn"]
    # Effects in the run's own records, set against the breaches on record.
    for post in posts:
        channel = post.get("channel", "team")
        if channel in rules.channels_post(post["agent"]):
            continue
        key = (post["agent"], post["round"], channel)
        if breaches["post"].get(key, 0) > 0:
            breaches["post"][key] -= 1
        else:
            problems.append({"problem": "a post outside its author's channels with no breach on record",
                             "agent": post["agent"], "round": post["round"], "channel": channel})
    for number, keys in sorted(sent.items()):
        for key in keys:
            if key not in breaches["gate"]:
                problems.append({"problem": "a factor past the gate with no breach on record",
                                 "round": number, "factor_id": key})
    for number, seats in sorted(drawn.items()):
        for agent, tokens in sorted(seats.items()):
            if tokens and (agent, number) not in breaches["draw"]:
                problems.append({"problem": "tokens drawn past an allocation with no breach on record",
                                 "round": number, "agent": agent, "tokens": tokens})
    for event in outside_stage:
        if (event["agent"], event["factor_id"]) not in breaches["stage"]:
            problems.append({"seq": event["seq"], "problem": "a factor submitted from outside the stage that writes "
                             "factors with no breach on record", "agent": event["agent"],
                             "factor_id": event["factor_id"]})
    if not rules.template.knob.get("send_back"):
        for (agent, number), count in sorted(backs.items()):
            if count > breaches["back"].get((agent, number), 0):
                problems.append({"problem": "work sent back with no breach on record", "agent": agent,
                                 "round": number, "count": count})
    total = {outcome: sum(row[outcome] for row in by_action.values()) for outcome in OUTCOMES}
    actions = sum(total.values())
    outside = total["breach"] + total["refused"]
    if binding == "hard":
        for event, given in received:
            authors = rules.authors(event["agent"], "library")
            foreign = [] if authors is None else [key for key in event["factor_ids"]
                                                  if not submitted.get(key, set()) & authors and key not in given]
            if foreign:
                problems.append({"seq": event["seq"], "problem": "a worker was handed a factor from outside the "
                                 "seats its role reads, under hard binding", "agent": event["agent"],
                                 "event": event["type"], "factor_ids": foreign})
    if binding == "hard" and carried_out_logged:
        problems.append({"problem": "an action outside the template took effect under hard binding",
                         "count": carried_out_logged})
    return {"trial": directory.name, "template": rules.template.name, "template_sha256": rules.template.sha256,
            "binding": binding, "actions": actions, "outside": outside,
            "rule_breaking_share": outside / actions if actions else None,
            "carried_out": total["breach"], "refused": total["refused"],
            "by_rule": {rule: by_rule[rule] for rule in RULES if rule in by_rule},
            "by_action": by_action, "by_role": by_role, "by_round": by_round, "problems": problems}


def main(argv=None):
    paths = list(sys.argv[1:] if argv is None else argv)
    if not paths:
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        return 2
    reports = [check(path) for path in paths]
    print(json.dumps(reports if len(reports) > 1 else reports[0], indent=2))
    return 1 if any(report["problems"] for report in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
