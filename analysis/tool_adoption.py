"""Audit public helper delivery and adoption in an archived trial, without executing seat code.

    python -m analysis.tool_adoption --trial TRIAL --out REPORT

Delivery means a published name and digest in both the research brief and the
model input. A recommendation is an exact name mention in its directive. All
broker list/get/feedback counts include managers and support. A successful shell
command plus a matching import and call in the final snapshot is *inference*,
never proof of execution or benefit. No runtime call receipts exist in v1.
Skips are optional self-reports. The session rows retain the last reason and
feedback in that session. The summary counts every valid report.
Compare charged_per_scored across matched trials. Support is included in team
charges. Counts of pairs exclude authors and deduplicate repeated sessions.
"""
import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

from analysis import org_tool_behavior as broker
from orchestrator.events import read_events
from orchestrator.foreground_audit import foreground_command, foreground_result
from qrbase.artifacts import write_json


FIELDS = ("research_sessions", "delivered_sessions", "recommended_sessions", "pause_enabled_sessions",
          "list_calls", "requests", "fetches", "used_feedback", "failed_feedback", "inferred_use_pairs",
          "skipped", "support_charged_tokens", "charged_tokens", "scored")
SKIP_REASONS = ("already_local", "poor_fit", "setup_cost", "unsafe")
ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError)
SCRIPT = re.compile(r"(?:\./)?(?:qr-python|python(?:3(?:\.\d+)?)?)\s+(?:\./)?([a-zA-Z_]\w*\.py)")


def _file(root, name):
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected regular file")
    return path


def _brief(root):
    brief = json.loads(_file(root, "brief.json").read_text())
    # The scheduler appends exactly one JSON line with the actual brief.
    prompt = _file(root, "prompt.txt").read_text().rstrip().rsplit("\n", 1)[-1]
    if json.loads(prompt) != brief:
        raise ValueError("Prompt/brief mismatch")
    org = brief["org"]
    box = org["toolbox"]
    entries = {entry["name"]: entry["sha256"] for entry in box["tools"]}
    directives = org.get("directive") or []
    if isinstance(directives, dict):
        directives = [directives]
    mentions = {word for d in directives for word in re.findall(r"\w+", d["text"])}
    return entries, mentions, bool(box.get("can_pause"))


def _source(work, script):
    with _file(work, script).open("rb") as stream:
        source = stream.read(256 * 1024 + 1)
    if len(source) > 256 * 1024:
        raise ValueError("Script too large")
    return source


def _calls(work, script):
    """Conservative, top-level imports and simple calls in root-level Python files only."""
    body = ast.parse(_source(work, script).decode("utf-8")).body
    modules, functions = {}, {}
    for stmt in body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                modules[alias.asname or alias.name] = alias.name
        if isinstance(stmt, ast.ImportFrom) and not stmt.level:
            for alias in stmt.names:
                functions[alias.asname or alias.name] = stmt.module, alias.name
        if not isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign)) or not isinstance(stmt.value, ast.Call):
            continue
        fn = stmt.value.func
        if isinstance(fn, ast.Name) and fn.id in functions:
            yield functions[fn.id]
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in modules:
            yield modules[fn.value.id], fn.attr


def _inferred(root, fetch_times):
    """Match a successful foreground invocation starting strictly after the seat's first valid get."""
    work = root / "work"
    if work.is_symlink() or not work.is_dir():
        raise ValueError("Missing work snapshot")
    found, starts = set(), {}
    with (_file(root, "transcript.jsonl").open() as trace, _file(root, "line-times.jsonl").open() as times):
        for index, (line, stamp) in enumerate(zip(trace, times, strict=True), 1):
            event, timing = json.loads(line), json.loads(stamp)
            if timing["line"] != index:
                raise ValueError("Unaligned timestamps")
            item = event.get("item", {})
            command = foreground_command(item)
            if not command:
                continue
            if event["type"] == "item.started":
                starts[item["id"]] = command, datetime.fromisoformat(timing["time"])
            if event["type"] != "item.completed" or foreground_result(item)["is_error"]:
                continue
            start = starts.get(item["id"])
            # Common case: write script by heredoc then run it on its own final line.
            match = SCRIPT.fullmatch(command.strip().splitlines()[-1]) if command.strip() else None
            if not start or start[0] != command or not match:
                continue
            try:
                calls = list(_calls(work, match[1]))
            except (*ERRORS, SyntaxError):
                continue
            for module, fn in calls:
                if not module or not module.isidentifier():
                    continue
                try:
                    source = _source(work, module + ".py")
                    digest = hashlib.sha256(source).hexdigest()
                    if digest in fetch_times and start[1] > datetime.fromisoformat(fetch_times[digest]):
                        if any(isinstance(n, ast.FunctionDef) and n.name == fn
                               for n in ast.parse(source.decode("utf-8")).body):
                            found.add(digest)
                except (*ERRORS, SyntaxError):
                    # Standard library and third-party imports need not have a local file.
                    continue
    return found


def _audit_session(trial, start, published, fetched, counts, issues, *, simulated):
    """One row per tool available at the start or fetched during this research session."""
    agent, session = start["agent"], start["session"]
    root = trial / "sessions" / session
    entries, mentions, can_pause = {}, set(), None
    if (not re.fullmatch(r"[\w-]+", session) or root.parent.is_symlink() or root.is_symlink()):
        issues["unsafe_session_paths"] += 1
        return []
    try:
        entries, mentions, can_pause = _brief(root)
    except ERRORS:
        issues["unverified_briefs"] += 1
    prior = {name: e for (seat, name), e in fetched.items() if seat == agent}
    evidence = set()
    # Identical bodies under several fetched slugs cannot identify which was used.
    digests = Counter(e["sha256"] for e in prior.values())
    times = {e["sha256"]: e.get("time") for e in prior.values() if digests[e["sha256"]] == 1}
    # Scripted seats exercise catalog operations without metered Codex commands.
    if times and not simulated:
        try:
            evidence = _inferred(root, times)
        except ERRORS:
            issues["incomplete_use_traces"] += 1
    rows = []
    if entries.keys() - published.keys():
        issues["unpublished_entries"] += 1
    for name, pub in published.items():
        available = int(pub["publish_seq"]) < start["seq"]
        if not available and name not in prior and name not in start["skips"]:
            continue
        delivered = available and entries.get(name) == pub["sha256"]
        if name in entries and not delivered:
            issues["invalid_brief_entries"] += 1
        inferred = name in prior and pub["sha256"] in evidence
        rows.append(dict(agent=agent, session=session, round=start["round"], tool=name,
                         available_at_start=available, delivered=delivered, recommended=name in mentions,
                         can_pause=can_pause, fetched_by_start=name in prior and prior[name]["seq"] < start["seq"],
                         fetched_by_end=name in prior, inferred_use=None if simulated else inferred,
                         author=agent == pub["publisher"],
                         feedback=start["feedback"].get(name), skip_reason=start["skips"].get(name)))
    counts["delivered_sessions"] += any(r["delivered"] for r in rows)
    counts["recommended_sessions"] += any(r["recommended"] for r in rows)
    counts["pause_enabled_sessions"] += bool(can_pause)
    return rows


def report(trial, out):
    """Reconcile with the existing broker audit, then add exposure, usage and cost measures."""
    trial, out = Path(trial), Path(out)
    base = broker.report(trial, out / "broker")
    with (out / "broker" / "by_tool.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    published = {r["name"]: r for r in records if r["status"] == "published"}
    invalid = {int(n) for r in records for n in r["invalid_seqs"].split("|") if n}
    issues, seats = Counter(), defaultdict(Counter)
    active, fetched, reasons, details = {}, {}, Counter(), []
    enabled = bool(records or base["list_calls"] or base["catalog_status"] != "missing")
    started = selected = None
    try:
        for e in read_events(trial / "events.jsonl"):
            kind = e["type"]
            if kind == "trial_started":
                started = e
                template = (e.get("org") or {}).get("template", {})
                enabled |= bool(template.get("knob", {}).get("developer_tools"))
            elif kind == "session_started":
                if e["agent"] in active:
                    raise ValueError("Overlapping sessions for same seat")
                active[e["agent"]] = dict(e, skips={}, feedback={})
            elif kind == "session_ended":
                agent = e["agent"]
                start = active.pop(agent)
                if any(start[k] != e[k] for k in ("session", "round", "phase")):
                    raise ValueError("Unmatched session")
                row = seats[agent]
                charge = e["tokens"]["charged_tokens"]
                if type(charge) is not int or charge < 0:
                    raise ValueError("Invalid session charge")
                row["charged_tokens"] += charge
                if e["phase"] == "support":
                    row["support_charged_tokens"] += charge
                if e["phase"] == "research":
                    row["research_sessions"] += 1
                    if enabled:
                        details.extend(_audit_session(trial, start, published, fetched, row, issues,
                                                      simulated=base["simulated"]))
            elif kind == "toolbox" and e["seq"] not in invalid:
                agent, op = e["agent"], e["op"]
                if op == "get":
                    fetched.setdefault((agent, e["name"]), e)
                    seats[agent]["fetches"] += 1
                elif op == "feedback":
                    seats[agent][e["feedback"] + "_feedback"] += 1
                    if agent in active:
                        active[agent]["feedback"][e["name"]] = e["feedback"]
                elif op in ("list", "request"):
                    seats[agent]["list_calls" if op == "list" else "requests"] += 1
            elif kind == "tool_skipped":
                agent, name, reason = e["agent"], e["name"], e["reason"]
                start, pub = active.get(agent), published.get(name)
                if (not start or e["phase"] != "research" or reason not in SKIP_REASONS
                        or any(e[k] != start[k] for k in ("session", "round", "phase"))
                        or not pub or int(pub["publish_seq"]) >= e["seq"] or pub["sha256"] != e["sha256"]):
                    issues["invalid_skip"] += 1
                    continue
                start["skips"][name] = reason
                reasons[reason] += 1
                seats[agent]["skipped"] += 1
            elif kind == "submission_scored" and e["status"] == "scored":
                seats[e["agent"]]["scored"] += 1
            elif kind == "final_set":
                selected = len(e["factor_ids"])
    except ERRORS as exc:
        issues[type(exc).__name__] += 1
    if not started or active:
        issues["unfinished_sessions_or_missing_start"] += 1
    started = started or {}
    org = started.get("org") or {}
    pairs = {(r["agent"], r["tool"]) for r in details if r["inferred_use"] and not r["author"]}
    for agent, _ in pairs:
        seats[agent]["inferred_use_pairs"] += 1
    rows = [dict(agent=a, role=org.get("seats", {}).get(a, {}).get("role"), **{k: seat[k] for k in FIELDS})
            for a, seat in sorted(seats.items())]
    totals = {k: sum(r[k] for r in rows) for k in FIELDS}
    if base["simulated"]:
        totals["inferred_use_pairs"] = None
        for row in rows:
            row["inferred_use_pairs"] = None
    totals["team_charged_tokens"] = totals.pop("charged_tokens")
    if any(totals[k] != base[k] for k in ("list_calls", "fetches", "used_feedback", "failed_feedback",
                                           "requests", "support_charged_tokens")):
        issues["broker_mismatch"] += 1
    summary_file = trial / "summary.json"
    if summary_file.exists():
        try:
            if json.loads(summary_file.read_text())["charged_tokens"] != totals["team_charged_tokens"]:
                issues["charge_mismatch"] += 1
        except ERRORS:
            issues["unreadable_summary"] += 1
    status = base["status"] if enabled else "no_library"
    if issues or base["status"] == "incomplete":
        status = "incomplete"
    unit = None
    if status != "incomplete" and totals["scored"]:
        unit = totals["team_charged_tokens"] / totals["scored"]
    summary = dict(schema_version=1, status=status, issues=dict(issues), library_enabled=enabled,
                   simulated=base["simulated"], seed=started.get("seed"), organization=org.get("template", {}).get("name"),
                   published_tools=base["published_tools"], reported_use_pairs=base["cross_seat_pairs"],
                   verified_use_pairs=None, skip_reasons=dict(reasons), selected=selected,
                   charged_per_scored=unit, **totals)
    broker._write(out / "by_seat.csv", rows)
    broker._write(out / "by_session_tool.csv", details)
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.trial, args.out)))
