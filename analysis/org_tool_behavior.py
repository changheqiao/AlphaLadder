"""Audit a team's developer tools from broker records, without running published code.

    python -m analysis.org_tool_behavior --trial TRIAL --out TRIAL/behavior/tools

Feedback counts are self-reports. Used seats and cross-seat pairs require a prior
fetch and that seat's latest feedback to be 'used'. A fetch alone proves no use.
Only closed support sessions are costed here. Their charges are already in the
team ledger. No attribution of savings or of mixed research sessions is made.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from orchestrator.events import read_events
from qrbase.artifacts import write_json


def _tool(name, history):
    counts = Counter()
    requesters, fetched, feedback = set(), Counter(), {}
    publisher = digest = published = claimant = None
    status = None
    invalid = []
    for e in history:
        op, agent = e["op"], e["agent"]
        counts[op] += 1
        if op == "request":
            requesters.add(agent)
            status = status or "pending"  # requests for an existing slug do not reopen it
        elif op == "claim" and status == "pending":
            claimant = agent
        elif op in ("publish", "decline") and status == "pending" and claimant == agent:
            if op == "publish":
                publisher, digest, published = agent, e.get("sha256"), e["seq"]
                status = "published"
                if not digest or e.get("role") != "code" or e.get("phase") != "support":
                    invalid.append(str(e["seq"]))
            else:
                status = "declined"
        elif op == "get" and publisher and digest and e.get("sha256") == digest:
            fetched[agent] += 1
        elif (op == "feedback" and fetched[agent] and e.get("sha256", digest) == digest
              and e.get("feedback") in ("used", "failed")):
            feedback[agent] = e["feedback"]
            counts[e["feedback"]] += 1
        else:
            invalid.append(str(e["seq"]))

    users = {a for a, state in feedback.items() if state == "used"}
    others = users - {publisher}
    row = dict(name=name, status=status, first_round=history[0]["round"], first_seq=history[0]["seq"],
               requests=counts["request"], requesters="|".join(sorted(requesters)),
               claims=counts["claim"], publisher=publisher, publish_seq=published, sha256=digest,
               fetches=fetched.total(), fetchers="|".join(sorted(fetched)),
               used_feedback=counts["used"], failed_feedback=counts["failed"],
               users="|".join(sorted(users)), cross_seat_pairs=len(others),
               cross_seat_users="|".join(sorted(others)), invalid_seqs="|".join(invalid))
    return row, requesters, fetched, feedback


def _catalog(path, records):
    """Check publisher identity, bytes, fetches and final ratings. Export no tool contents."""
    if not path.is_file():
        return "missing"
    try:
        snapshot = json.loads(path.read_text())
        tools, tickets = snapshot["tools"], snapshot["tickets"]
        if set(tickets) != set(records) or set(tools) != {k for k, r in records.items() if r[0]["publisher"]}:
            return "mismatch"
        for name, (row, requesters, fetched, feedback) in records.items():
            ticket = tickets[name]
            if ticket["status"] != row["status"] or set(ticket["requesters"]) != requesters:
                return "mismatch"
            if name in tools:
                tool = tools[name]
                digest = hashlib.sha256(tool["source"].encode()).hexdigest()
                if (digest != tool["sha256"] or digest != row["sha256"] or tool["author"] != row["publisher"]
                        or tool["fetches"] != dict(fetched) or tool["feedback"] != feedback):
                    return "mismatch"
    except (KeyError, AttributeError, OSError, ValueError, TypeError):
        return "unreadable"
    return "matched"


def _write(path, rows):
    with path.open("w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def report(trial, out):
    """Write a redacted event summary and per-tool/round CSVs. Retain the last valid prefix."""
    trial, out = Path(trial), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    histories, rounds = defaultdict(list), defaultdict(Counter)
    finished = False
    simulated = error = None
    try:
        for e in read_events(trial / "events.jsonl"):
            kind = e["type"]
            if kind == "trial_started":
                adapter = e.get("adapter", "")
                simulated = "Scripted" in adapter or adapter == "FakeAdapter"
            elif kind == "trial_finished":
                finished = True
            elif kind == "tool_budget":
                r = rounds[e["round"]]
                r["target"], r["maximum"] = e["target"], e["maximum"]
            elif kind == "rolling_grant" and e["stage"] == "support":
                rounds[e["round"]]["granted"] += sum(e["grants"].values())
            elif kind == "session_ended" and e["phase"] == "support":
                r = rounds[e["round"]]
                r["support_sessions"] += 1
                r["support_charged_tokens"] += e["tokens"]["charged_tokens"]
            elif kind == "toolbox":
                r = rounds[e["round"]]
                if e["op"] not in ("list", "request", "claim", "publish", "decline", "get", "feedback"):
                    raise ValueError("Unexpected catalog operation")
                if e["op"] != "list":
                    if not isinstance(e["name"], str) or not isinstance(e["agent"], str):
                        raise ValueError("Invalid tool name or seat")
                    histories[e["name"]].append(e)
                r[e["op"]] += 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        error = type(exc).__name__
    records = {name: _tool(name, group) for name, group in sorted(histories.items())}
    rows = [record[0] for record in records.values()]
    catalog = _catalog(trial / "tool_library.json", records)
    status = "verified" if catalog == "matched" else "event_only"
    if not finished or error or catalog in ("mismatch", "unreadable") or any(row["invalid_seqs"] for row in rows):
        status = "incomplete"
    measures = ("granted", "support_sessions", "support_charged_tokens", "list", "request", "claim", "publish",
                "decline", "get", "feedback")
    periods = [dict(round=n, target=r.get("target"), maximum=r.get("maximum"), **{k: r[k] for k in measures})
               for n, r in sorted(rounds.items())]
    summary = dict(schema_version=1, status=status, catalog_status=catalog, simulated=simulated,
                   finished=finished, event_error=error, list_calls=sum(r["list"] for r in periods),
                   requests=sum(r["requests"] for r in rows),
                   requested_tools=sum(bool(r["requests"]) for r in rows),
                   requesters=len({a for _, people, _, _ in records.values() for a in people}),
                   claims=sum(r["claims"] for r in rows),
                   published_tools=sum(r["status"] == "published" for r in rows),
                   declined_tools=sum(r["status"] == "declined" for r in rows),
                   open_requests=sum(r["status"] == "pending" for r in rows),
                   fetches=sum(r["fetches"] for r in rows),
                   fetched_tools=sum(bool(r["fetches"]) for r in rows),
                   used_feedback=sum(r["used_feedback"] for r in rows),
                   failed_feedback=sum(r["failed_feedback"] for r in rows),
                   used_tools=sum(bool(r["users"]) for r in rows),
                   cross_seat_tools=sum(bool(r["cross_seat_pairs"]) for r in rows),
                   cross_seat_pairs=sum(r["cross_seat_pairs"] for r in rows),
                   support_sessions=sum(r["support_sessions"] for r in periods),
                   support_charged_tokens=sum(r["support_charged_tokens"] for r in periods))
    _write(out / "by_tool.csv", rows)
    _write(out / "by_round.csv", periods)
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(report(arguments.trial, arguments.out)))
