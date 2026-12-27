"""Measure what reached the first idea brief of each round, never inferred use.

Coverage counts distinct proposals. Pass counts concern tested factors from the
immediately preceding round only. An untested proposal is not a negative label.
Only the explicitly delivered my_ideas channel is observable here. Other agent
memory, instructions and notes may carry additional information.
"""
import json
from pathlib import Path


COUNTS = ("prior", "shown", "approved_prior", "approved_shown", "last", "last_shown",
          "last_tested_shown", "pass_shown", "last_tested_hidden", "pass_hidden")
INVALID = (ValueError, KeyError, TypeError, AttributeError, RecursionError)


def _brief(trial, session):
    name = session["session"]
    base = trial / "sessions" / name
    source, prompt = base / "brief.json", base / "prompt.txt"
    if (not name or name in (".", "..") or Path(name).name != name
            or any(p.is_symlink() for p in (base.parent, base, source, prompt))):
        raise ValueError("Invalid session path")
    brief = json.loads(source.read_text())
    if "my_ideas" not in brief["org"]:
        raise FileNotFoundError("No direct feedback channel")
    shown = brief["org"]["my_ideas"]
    if (not isinstance(shown, list) or brief["org"]["seat"] != "idea"
            or brief["round"]["number"] != session["research_round"]):
        raise ValueError("Incorrect brief identity or malformed feedback")
    if not prompt.exists():
        return "brief_only", shown
    # The scheduler appends the entire JSON brief after a blank line. Substring
    # matches on IDs would mistake e.g. ...-1 for ...-10, and miss wrong labels.
    if json.loads(prompt.read_text().rstrip().rsplit("\n\n", 1)[-1]) != brief:
        raise ValueError("Prompt and brief differ")
    return "verified", shown


def _history(session, events, factors):
    """Index only seat-owned proposals and outcomes available at the cutoff."""
    number, cutoff = session["research_round"], session["start_seq"]
    prior, submissions, scores, tests, gates = {}, {}, {}, {}, {}
    for e in events:
        if e["seq"] >= cutoff:
            break
        kind = e["type"]
        if kind == "handover" and e["kind"] == "ideas" and e["agent"] == session["agent"]:
            if not isinstance(e["items"], list) or not 0 < e["round"] < number:
                raise ValueError("Unexpected proposal history")
            for item in e["items"]:
                if not item or item in prior:
                    raise ValueError("Invalid proposal identity")
                prior[item] = e["round"]
        elif kind == "org_action" and e["action"] == "submit" and "factor_id" in e:
            submissions[e["round"], e["agent"], e["factor_id"]] = e["target"].get("item")
        elif kind == "submission_scored":
            scores[e["factor_id"]] = e
        elif kind == "handover" and e["kind"] == "results":
            tests.update({key: (value, e["seq"], e["round"]) for key, value in e["results"].items()})
        elif kind == "gate_result":
            gates.update({key: (row["result"], e["round"]) for key, row in e["results"].items()})
            gates.update({key: ("sent_past_the_gate", e["round"]) for key in e.get("sent_past_the_gate", [])})
    by_idea = {item: {} for item in prior}
    seen = set()
    for f in factors:
        item = f["idea"]
        if item not in prior or f["round"] >= number:
            continue
        key = f["factor_id"]
        score = scores[key]
        rnd = prior[item]
        if (key in seen or score["seq"] != f["score_seq"] or score["round"] != rnd
                or f["round"] != rnd or submissions[rnd, score["agent"], key] != item
                or f["test"] not in (None, "pass", "fail")
                or tests.get(key, (None, None, rnd)) != (f["test"], f["test_seq"], rnd)
                or gates.get(key, (None, rnd)) != (f["gate_result"], rnd)):
            raise ValueError("Ambiguous factor or outcome after the cutoff")
        seen.add(key)
        by_idea[item][key] = f
    return prior, by_idea, scores


def _measure(session, events, factors, entries):
    prior, links, scores = _history(session, events, factors)
    shown = set()
    states = {None: None, "approved": "joined", "rejected": "rejected", "sent_past_the_gate": "joined"}
    for entry in entries:
        item = entry["item"]
        if (item in shown or item not in prior or entry["round"] != prior[item]
                or entry["taken_up"] is not bool(links[item]) or not isinstance(entry["factors"], list)):
            raise ValueError("Brief contains an unknown, stale or duplicate proposal")
        shown.add(item)
        seen = set()
        for outcome in entry["factors"]:
            key = outcome["factor_id"]
            factor = links[item][key]
            score = scores[key].get("score") or {}
            tests = [row["result"] for row in outcome["stages"] if row["stage"] == "test"]
            if (key in seen or tests != ([factor["test"]] if factor["test"] is not None else [])
                    or states[factor["gate_result"]] != outcome["gate"]
                    or any(outcome[k] != score.get(k) for k in ("pnl_bps", "se_bps"))):
                raise ValueError("Feedback differs from observed result")
            seen.add(key)
        if seen != links[item].keys():
            raise ValueError("Missing factor outcome")

    approved = {item for item, rows in links.items() if any(f["gate_result"] == "approved" for f in rows.values())}
    last = {item for item, rnd in prior.items() if rnd == session["research_round"] - 1}
    row = dict(prior=len(prior), shown=len(shown), approved_prior=len(approved),
               approved_shown=len(approved & shown), last=len(last), last_shown=len(last & shown))
    for suffix, items in (("shown", last & shown), ("hidden", last - shown)):
        tests = [f["test"] for item in items for f in links[item].values() if f["test"] is not None]
        row["last_tested_" + suffix] = len(tests)
        row["pass_" + suffix] = tests.count("pass")
    return row


def verified_entries(trial: Path, session: dict, events: list[dict], factors: list[dict]) -> list[dict]:
    """Return prompt-verified entries for local analysis only. Entries contain private text."""
    try:
        status, entries = _brief(Path(trial), session)
        if status != "verified":
            raise ValueError("Missing prompt")
        _measure(session, events, factors, entries)
    except (OSError, *INVALID):
        raise ValueError("Missing or inconsistent direct feedback") from None
    return entries


def feedback(trial: Path, events: list[dict], sessions: list[dict], factors: list[dict]) -> list[dict]:
    """Use a verified event log, session_records and factor_paths. Export counts only."""
    first = {}
    for s in sorted(sessions, key=lambda row: row["start_seq"]):
        if s["role"] == "idea" and s["phase"] == "research":
            first.setdefault((s["research_round"], s["agent"]), s)
    rows = []
    for (rnd, agent), session in sorted(first.items()):
        row = dict(agent=agent, research_round=rnd, **dict.fromkeys(COUNTS))
        try:
            status, entries = _brief(Path(trial), session)
            row.update(_measure(session, events, factors, entries))
            row["feedback_status"] = status
        except OSError:
            row["feedback_status"] = "unavailable"
        except INVALID:
            row["feedback_status"] = "inconsistent"
        rows.append(row)
    return rows
