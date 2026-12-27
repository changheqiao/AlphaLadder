"""Replay the decision path from stage receipts. Do not execute a researcher's code."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from functional_v3.host.prompts import support_prompt
from orchestrator.events import read_events
from orchestrator.org.rules import Rules
from orchestrator.org.template import from_dict
from qrbase.artifacts import digest, write_json
from .prompts import prompt as role_prompt
from .rights import EVIDENCE, review_queue


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(p):
    require(p.is_file() and not p.is_symlink(), "Invalid V4 evidence path")
    return json.loads(p.read_bytes())


def _paths(trial, events, seats, rules):
    """Check actual delivery of private cards and the absence of implicit restart."""
    started, active, saved, seen = {}, {}, {}, set()
    stats = Counter()
    reads, by_session = Counter(), Counter()
    for e in events:
        kind, agent, n = e["type"], e.get("agent"), e.get("round")
        if kind == "session_started":
            label = e["session"]
            require(label not in started and agent not in active and Path(label).name == label
                    and label not in ("", ".", ".."), "Duplicate or unsafe session identity")
            started[label] = agent
            active[agent] = label
            directory = trial / "sessions" / label
            require(not directory.is_symlink() and not directory.parent.is_symlink(), "Redirected session")
            brief = read(directory / "brief.json")
            org = brief["org"]
            prompt = directory / "prompt.txt"
            instructions = support_prompt() if e["phase"] == "support" else role_prompt(rules, agent)
            require(not prompt.is_symlink(), "Redirected V4 prompt")
            text, payload = prompt.read_text().rsplit("\n\n", 1)
            require(text == instructions and json.loads(payload) == brief,
                    f"Incorrect V4 role prompt or delivered brief in {label}")
            if seats[agent]["role"] != "idea":
                require("research_path" not in org, "Proposal checkpoint on another role")
                continue
            previous = saved.get(agent)
            card = org["research_path"]
            require((card is None and previous is None) or
                    (previous is not None and isinstance(card, dict) and digest(card) == previous["digest"]
                     and card["agent"] == agent and card["session"] == previous["session"]
                     and card["decision"] == previous["decision"]), "Wrong private checkpoint")
            repeat = (n, agent) in seen
            require(org["feedback_index_only"] is repeat and
                    (not repeat or all(set(r) == {"item", "family", "title"} for r in org["my_ideas"])),
                    "Repeated full proposal history")
            seen.add((n, agent))
            stats.update(sessions=1, resumed_same_round=int(repeat), cards_delivered=int(card is not None))
        elif kind == "session_ended":
            require(active.pop(agent) == e["session"], "Unmatched session")
            if seats[agent]["role"] == "idea":
                stats["charged_tokens"] += e["tokens"]["charged_tokens"]
                stats["raw_tokens"] += e["tokens"]["total_tokens"]
        elif kind == "v4_path_saved":
            require(seats[agent]["role"] == "idea" and active.get(agent) == e["session"]
                    and e["decision"] in ("resume", "finish"), "Unexpected proposal checkpoint")
            stats["checkpoints"] += 1
            saved[agent] = e
        elif kind == "v4_continuation":
            entry = saved.get(agent, {})
            decision = entry.get("decision") if entry.get("session") == e["session"] else None
            require(started[e["session"]] == agent and decision == e["decision"]
                    and e["renewed"] is (decision == "resume"), "Unexpected continuation decision")
            stats["requested_renewals" if e["renewed"] else "yielded"] += 1
        elif kind == "context_read" and seats[agent]["role"] == "idea":
            reads[agent, e["key"]] += 1
            by_session[e["session"], e["key"]] += 1
    require(not active, "Open sessions at close")
    return dict(stats, context_reads=reads.total(), distinct_items=len(reads),
                repeated_in_new_sessions=len(by_session) - len(reads))


def _round(events, number, validators, selected):
    def one(kind, stage=None):
        found = [e for e in events if e["type"] == kind and (stage is None or e.get("stage") == stage)]
        require(len(found) == 1, f"Missing or duplicate {kind} {stage} in round {number}")
        return found[0]

    step = one("org_step", "test")
    scored = one("org_step_closed", "code")["scored"]
    scores = {e["factor_id"]: e["score"]["pnl_bps"] for e in events
              if e["type"] == "submission_scored" and e["status"] == "scored" and e["factor_id"] in scored}
    require(set(scored) == set(scores) == {f for b in step["inbox"].values() for f in b},
            "Mismatch between scoring and test assignments")
    evidence, filed, sources, jobs, done, decisions = {}, {}, set(), {}, set(), {}
    reviewed, pending = {}, {}
    route = one("v4_review_queue")
    inbox = one("org_step", "validation")["inbox"]
    appeals = set(route["reconsider"])
    for e in events:
        kind, a = e["type"], e.get("agent")
        if kind == "context_read" and e["source"]:
            sources.add((a, e["key"], e["session"]))
        elif kind == "evaluate":
            jobs[e["job"]] = (a, e["factor_ids"])
        elif kind == "job_finished" and e["action"] == "evaluate":
            done.add((a, e["job"]))
        elif kind == "handover" and e["kind"] == "results":
            filed.update(e["results"])
        elif kind == "v4_test_evidence":
            for k, row in e["results"].items():
                require(e["seq"] < route["seq"] and k in step["inbox"][a] and filed[k] == row["result"]
                        and all(row[field] in values for field, values in EVIDENCE.items())
                        and row["note"].strip(), "Evidence outside a test assignment")
                if row["integrity"] == "defect":
                    require((a, k, row["source_session"]) in sources, "Hard veto without a source receipt")
                evidence[k] = row
        elif kind == "gate_vote":
            for k, vote in e["votes"].items():
                require(k in inbox[a] and vote in ("approve", "reject") and e["reasons"][k].strip(),
                        "Unassigned or malformed validation")
                if k in appeals:
                    require(k not in pending, "Missing second-look receipt")
                    pending[k] = (a, vote)
                elif vote == "approve" and evidence[k]["integrity"] == "unknown":
                    require(any(pair[:2] == (a, k) for pair in sources), "Unknown integrity approved unread")
                decisions[k] = vote
        elif kind == "v4_reconsideration":
            k, vote, job = e["factor_id"], e["vote"], e["job"]
            require(pending.pop(k, None) == (a, vote) and (a, k, e["source_session"]) in sources,
                    "Reconsideration without a corresponding ballot and source")
            if vote == "approve":
                require((a, job) in done and jobs[job][0] == a and k in jobs[job][1],
                        "Reversal without independent completed evaluation")
            reviewed[k] = vote
    require(filed == {k: r["result"] for k, r in evidence.items()}, "Missing tester evidence")
    expected = review_queue(scores, evidence)
    require(all(route[k] == ids for k, ids in expected.items()), "Changed review priorities")
    ordered = expected["reconsider"] + expected["passed"]
    require(inbox == {a: ordered[i::2] for i, a in enumerate(validators)}, "Changed validator assignments")
    approved = {k for k in decisions if decisions[k] == "approve"}
    result = one("gate_result")
    require(not pending and approved == set(result["approved"])
            and set(reviewed) == appeals.intersection(decisions), "Unreconciled votes and decisions")
    missing_votes = sorted(set(ordered) - decisions.keys())
    reversed_ids = sorted(appeals & approved)
    return dict(round=number, scored=len(scores), tested=len(evidence), **{k: len(v) for k, v in expected.items()},
                evidence={f: dict(Counter(r[f] for r in evidence.values())) for f in EVIDENCE},
                validator_load={a: len(inbox[a]) for a in validators}, votes=len(decisions),
                missing_votes=missing_votes, admitted=len(approved), approved_after_fail=reversed_ids,
                selected_after_fail=sorted(appeals & approved & selected),
                positive_marginal_fails=sum(r["result"] == "fail" and r["marginal"] == "positive"
                                            for r in evidence.values()))


def report(trial, out):
    trial, out = Path(trial), Path(out)
    summary = read(trial / "summary.json")
    seats = summary["org"]["seats"]
    validators = sorted(a for a, row in seats.items() if row["role"] == "validation")
    require(len(validators) == 2 and summary["org"]["functional_v4"]["private_path"] is True,
            "Unexpected V4 roster")
    events = list(read_events(trial / "events.jsonl"))
    windows = defaultdict(list)
    for e in events:
        if e.get("round"):
            windows[e["round"]].append(e)
    numbers = [e["round"] for e in events if e["type"] == "gate_result"]
    require(numbers and numbers == list(range(1, len(numbers) + 1)), "Invalid V4 rounds")
    rounds = [_round(windows[n], n, validators, set(summary["final_set"])) for n in numbers]
    result = dict(verified=all(not r["missing"] and not r["missing_votes"] for r in rounds),
                  rounds=rounds, proposers=_paths(trial, events, seats, Rules(from_dict(summary["org"]["template"]))),
                  totals={k: sum(r[k] for r in rounds) for k in
                          ("scored", "tested", "passed", "reconsider", "excluded", "deferred", "votes", "admitted")},
                  approved_after_fail=sum(len(r["approved_after_fail"]) for r in rounds),
                  selected_after_fail=sum(len(r["selected_after_fail"]) for r in rounds))
    write_json(out / "summary.json", result)
    return result
