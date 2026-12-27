"""Offline activity accounting for the Codex exec fleet experiments (steps 5, 5c and 6a).

Only usage counters, action metadata and coarse classes leave the parser. Never
execute archived commands. A label describes what a response *did*, not which
tokens it needed or why the agent acted.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from statistics import median
from uuid import UUID

from analysis.review_revisions import trial_rows
from orchestrator.events import read_events
from orchestrator.foreground_audit import foreground_command, foreground_result

EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs/experiments"
ARCHIVES = ("2026-11-28-step5-ladder", "2026-11-30-step5c-l5v2", "2026-12-02-step6")
DESIGNS = {"shared_ledger": "L3", "review_team": "L4", "lead_team": "L5"}
KEYS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
EVENTS = {"quick": "quick", "evaluate": "evaluate", "submit": "submit", "post": "post",
          "review": "review", "cards_proposed": "coordinate", "card_closed": "coordinate",
          "test_closed": "coordinate", "reflection": "coordinate", "nominate": "select",
          "select": "select", "lead_pick": "select", "read": "team_read", "rejected": "rejected"}
OWNERS = {"review": "reviewer", "cards_proposed": "lead", "reflection": "lead"}
QR = re.compile(r"\bqr-(quick|evaluate|submit|post|review|propose|close|reflect|select|ledger|board|library)\b"
                r"(?!\s+--(?:job|help)\b)")
TAGS = {"propose": "coordinate", "close": "coordinate", "reflect": "coordinate",
        "ledger": "team_read", "board": "team_read", "library": "team_read"}
# Match direct script invocations only. Do not treat a quoted command in a
# heredoc or a help string as an evaluation, submission, post or vote.
SCRIPT = re.compile(r"""(?:^|[\s;&|])(?:qr-python|python3?|bash|zsh|sh)\s+(?:-\w+\s+)*["']?([.\w/-]+\.(?:py|sh))\b""")
FACTOR = re.compile(r"""(?:^|[\s;&|])qr-(?:quick|submit)\s+["']?([.\w/-]+\.py)\b""")
WRITE = re.compile(r"""\b(?:cat|tee)\s+(?:<<\s*['"]?\w+['"]?\s+)?(?:>>?\s*)?["']?([.\w/-]+\.(?:py|sh|md))(?=["'\s;]|$)""")
METRICS = (*KEYS, "charged_tokens", "commands", "failed_commands", "script_edits", "reuse_edits",
           "background_evals", *sorted(set(EVENTS.values())))


def millis(iso):
    return int(datetime.fromisoformat(iso).timestamp() * 1000)


def find_log(session, ended, root):
    with (session / "transcript.jsonl").open() as f:
        thread = str(UUID(json.loads(next(f))["thread_id"]))
    for suffix in (".jsonl", ".jsonl.zst"):
        local = session / ("rollout" + suffix)
        if local.exists():
            return local, thread
    if root:
        for offset in (0, -1, 1):
            day = (datetime.fromisoformat(ended) + timedelta(days=offset)).strftime("%Y/%m/%d")
            for suffix in (".jsonl", ".jsonl.zst"):
                match = next((root / day).glob(f"rollout-*-{thread}{suffix}"), None)
                if match:
                    return match, thread
    raise FileNotFoundError(f"No matching exec rollout for {session}")


@dataclass
class Request:
    start: int
    stop: int
    tokens: dict
    actions: Counter = field(default_factory=Counter)
    writes: set = field(default_factory=set)
    launches: set = field(default_factory=set)
    factors: set = field(default_factory=set)
    hints: set = field(default_factory=set)


def _path(path):
    return str(Path(path.rsplit("/work/", 1)[-1]))


def hints(text):
    return {TAGS.get(name, name) for name in QR.findall(text)}


def observe(req, item, scripts):
    a = req.actions
    if item["type"] == "FileChange":
        if item["status"] != "completed":
            a["failed_edit"] += 1
            return
        for path, change in item["changes"].items():
            if change["type"] == "delete":
                continue
            name = _path(path)
            req.writes.add(name)
            body = change.get("content", "") or change.get("unified_diff", "")
            if re.search(r"(?m)^\+?def\s+factor\s*\(", body):
                req.factors.add(name)
            if name.endswith((".py", ".sh")):
                if change["type"] == "add":
                    scripts[name] = set()
                scripts.setdefault(name, set()).update(hints(body))
        return
    a["commands"] += 1
    a["failed_commands"] += int(item.get("exit_code") not in (None, 0))
    # Ignore inline program bodies. A shell fragment is metadata, never run it.
    line = item["command"][-1].split("\n", 1)[0]
    req.factors.update(map(_path, FACTOR.findall(line)))
    req.hints.update(hints(line))
    for name in map(_path, SCRIPT.findall(line)):
        req.launches.add(name)
        req.hints.update(scripts.get(name, ()))
    if "<<" in line:
        for m in WRITE.finditer(line):
            if ">" in m[0] or m[0].startswith("tee"):
                req.writes.add(_path(m[1]))
    if re.search(r"\b(?:qr-python|python3?|jq|awk)\b", line):
        a["analysis"] += 1
    if re.search(r"\bqr-evaluate\s+--job\b", line):
        a["poll"] += 1


def _interrupted_response(row, thread, prior, snapshots, launches, call_at, evidence):
    """A foreground response is billed before the tool returns. Require the
    original cumulative records and an unfinished call, never infer a charge."""
    from orchestrator.codex_app import charged

    end, meters, transcript, weight = evidence
    payload = row["payload"]
    latest = snapshots[-1]
    if (end.get("status") not in {"timeout", "token_budget"} or row["type"] != "token_usage_record"
            or payload.get("thread_id") != thread or end["tokens"] != latest or meters != snapshots):
        raise ValueError("Uncorroborated final response")
    delta = payload["usage"]
    if (not all(type(delta.get(k)) is int and delta[k] >= 0 for k in KEYS)
            or delta["input_tokens"] <= 0 or delta["cached_input_tokens"] > delta["input_tokens"]
            or delta["reasoning_output_tokens"] > delta["output_tokens"]
            or delta.get("total_tokens") != delta["input_tokens"] + delta["output_tokens"]):
        raise ValueError("Invalid final response usage")
    for totals in (payload["thread_token_usage"], payload["turn_token_usage"]):
        if any(totals[k] != latest[k] or latest[k] != prior.get(k, 0) + delta[k]
               for k in (*KEYS, "total_tokens")):
            raise ValueError("Final response and cumulative usage disagree")
    if (round(charged(latest, weight)) != latest["charged_tokens"]
            or prior and round(charged(prior, weight)) != prior["charged_tokens"]):
        raise ValueError("Final response charge mismatch")
    with transcript.open() as stream:
        last = None
        for line in stream:
            last = json.loads(line)
    commands = [cmd for i, cmd in launches.values() if i == len(snapshots) - 1]
    stop = millis(row["timestamp"])
    if (not last or last["type"] != "item.started" or last["item"].get("status") != "in_progress"
            or commands != [foreground_command(last["item"])] or call_at is None
            or not call_at <= stop <= millis(end["time"])):
        raise ValueError("Unverified interrupted foreground call")
    usage = {k: delta[k] for k in KEYS}
    usage["charged_tokens"] = latest["charged_tokens"] - prior.get("charged_tokens", 0)
    request = Request(call_at, stop, usage)
    request.actions["metered_tail"] = 1
    return request


def parse(fp, thread, snapshots, events, scripts, *, interrupted=None):
    """Pair one usage record with each change of the cumulative counter.

    Commands can complete during a later request. Use the start clock, never
    their position in the stream. Exclude unfinished tails from the ledger.
    """
    requests, tools = [], []
    launches, completed = {}, set()
    pending = call_at = None
    call = None
    prior = {}
    verified = False
    for line in fp:
        row = json.loads(line)
        kind, p = row["type"], row.get("payload") or {}
        subtype = p.get("type")
        if kind == "session_meta":
            if p["id"] != thread:
                raise ValueError("Rollout thread mismatch")
            verified = True
        elif kind == "response_item" and subtype in ("custom_tool_call", "function_call"):
            command = foreground_command(p)
            if command is not None:
                if p["call_id"] in launches:
                    raise ValueError("Duplicate foreground call ID")
                launches[p["call_id"]] = len(requests), command
            if call_at is None:
                call_at = millis(row["timestamp"])
                call = p.get("name")
        elif kind == "token_usage_record":
            if pending is not None:
                raise ValueError("Multiple usage records before meter update")
            pending = p["usage"]
        elif kind == "event_msg" and subtype == "item_completed":
            item = p["item"]
            command = foreground_command(item)
            if command is not None:
                result = foreground_result(item)
                item = dict(type="CommandExecution", command=[command], foreground_id=item["id"],
                            exit_code=-1 if result["is_error"] else 0, timed_out=result["timed_out"],
                            truncated=result["truncated"])
            if item["type"] in {"CommandExecution", "FileChange"}:
                tools.append((p["started_at_ms"], p["completed_at_ms"], item))
        elif kind == "event_msg" and subtype == "token_count" and p.get("info"):
            total = p["info"]["total_token_usage"]
            if all(total[k] == prior.get(k) for k in KEYS):
                continue
            delta = {k: total[k] - prior.get(k, 0) for k in KEYS}
            if not pending or any(delta[k] != pending[k] for k in KEYS):
                raise ValueError("Per-response usage differs from cumulative meter")
            if len(requests) >= len(snapshots):
                raise ValueError("Missing harness snapshot")
            snap = snapshots[len(requests)]
            if any(snap[k] != total[k] for k in KEYS):
                raise ValueError("Harness and rollout meters disagree")
            delta["charged_tokens"] = snap["charged_tokens"] - prior.get("charged_tokens", 0)
            end = millis(row["timestamp"])
            request = Request(call_at if call_at is not None else end, end, delta)
            if call in ("sleep", "wait"):
                request.actions["wait"] += 1
            requests.append(request)
            prior = {**total, "charged_tokens": snap["charged_tokens"]}
            pending = call_at = call = None
    if verified and interrupted and pending is not None and len(requests) + 1 == len(snapshots):
        requests.append(_interrupted_response(row, thread, prior, snapshots, launches, call_at, interrupted))
        pending = None
    if not verified or len(requests) != len(snapshots):
        raise ValueError("Unverified or incomplete session")
    starts = [req.start for req in requests]
    if starts != sorted(starts):
        raise ValueError("Out-of-order response windows")

    def at(t):
        i = bisect_right(starts, t) - 1
        if i >= 0 and t <= requests[i].stop:
            return requests[i]
        return None

    missed = Counter()
    running, foreground = [], []
    for t, done, item in sorted(tools, key=lambda x: x[0]):
        if "foreground_id" in item:
            # The metered response may close before the command starts. Tie the
            # completion back to the launch by call ID instead of its log position.
            key = item["foreground_id"]
            if key in completed or key not in launches or launches[key][1] != item["command"][0]:
                raise ValueError("Unmatched foreground completion")
            completed.add(key)
            index = launches[key][0]
            req = requests[index] if index < len(requests) else None
            foreground.append((t, done, req))
            if req is not None:
                req.actions["foreground"] += 1
                if item["timed_out"]:
                    req.actions["foreground_timeout"] += 1
                if item["truncated"]:
                    req.actions["foreground_truncated"] += 1
        else:
            req = at(t)
        if req is None:
            missed[item["type"]] += 1
        else:
            observe(req, item, scripts)
        if item["type"] == "CommandExecution":
            running.append((t, done, req))
    for key in launches.keys() - completed:
        index = launches[key][0]
        if index < len(requests):
            requests[index].actions["foreground_unfinished"] += 1
            missed["CommandExecution"] += 1
    for t, tag, action in events:
        # Commands can finish in later turns. Break ties only when the
        # corresponding CLI is visible for exactly one candidate response.
        candidates = {id(r): r for start, end, r in foreground if start <= t <= end}
        synchronous = bool(candidates)
        if not synchronous:
            current = at(t)
            candidates = {id(r): r for start, end, r in running if start <= t <= end}
            if current is not None:
                candidates[id(current)] = current
        if len(candidates) > 1:
            candidates = {k: r for k, r in candidates.items() if r and action in r.hints}
        req = next(iter(candidates.values())) if len(candidates) == 1 else None
        if req is None:
            missed[tag] += 1
        else:
            req.actions[tag] += 1
            if tag == "evaluate" and t > req.stop and not synchronous:
                req.actions["background_evals"] += 1
    missed["unmetered_tail"] = int(pending is not None)
    return requests, missed


def classify(req, factors):
    """Keep distinct major actions mixed. Retain secondary flags for auditing."""
    tags = set(req.actions)
    for name in req.writes:
        if name.endswith((".py", ".sh")):
            tags.add("factor" if name in factors else "script")
        elif re.search(r"(?:^|/)reviews?[^/]*\.json$", name, re.I):
            tags.add("review")
        elif re.search(r"(cards|reflection)[^/]*\.json$", name, re.I):
            tags.add("coordinate")
        elif name.lower().endswith(".md"):
            tags.add("notes")
        else:
            tags.add("other_write")
    major = tags & {"factor", "script", "submit", "evaluate", "quick", "review",
                    "post", "coordinate", "select", "notes", "other_write"}
    if len(major) > 1:
        label = "mixed"
    elif major:
        label = next(iter(major))
    else:
        label = next((k for k in ("rejected", "failed_edit", "poll", "team_read", "analysis", "commands", "wait")
                      if k in tags), "no_action")
        if label == "commands":
            label = "other_command"
    return label, "|".join(sorted(tags - {"commands", "failed_commands"}))


def label_seat(items):
    # A workdir persists for this seat only. Reuse means direct invocation
    # in at least two distinct responses at or after an edit of this path.
    factors = {name for _, req in items for name in req.factors}
    runs = Counter()
    for meta, req in reversed(items):
        runs.update(req.launches)
        scripts = {name for name in req.writes - factors if name.endswith((".py", ".sh"))}
        label, tags = classify(req, factors)
        meta.update(activity=label, tags=tags, **req.tokens)
        meta.update({k: req.actions[k] for k in METRICS if k not in req.tokens})
        meta["script_edits"] = len(scripts)
        meta["reuse_edits"] = sum(runs[name] >= 2 for name in scripts)


def read_trial(trial, design, rollouts, *, cached_weight=0.1):
    """Return redacted per-response rows and audit totals for each session."""
    by_agent, audits, active = defaultdict(list), [], {}
    scripts = defaultdict(dict)
    meters = {}
    for e in read_events(trial / "events.jsonl"):
        kind = e["type"]
        agent = e.get("agent") or OWNERS.get(kind)
        if kind == "trial_started":
            seed = e["seed"]
            if e["cached_input_weight"] != cached_weight:
                raise ValueError(f"This comparison requires a {cached_weight} cache weight")
        elif kind == "session_started":
            if agent in active:
                raise ValueError("Overlapping sessions for one agent")
            active[agent] = []
            meters[agent] = []
        elif kind == "token_usage" and agent in meters:
            meters[agent].append(e["tokens"])
        elif kind == "select" and e.get("source") != "lead_pick":
            continue  # The harness's deterministic selection has no model request.
        elif kind in EVENTS:
            tag = EVENTS[kind]
            active[agent].append((millis(e["time"]), tag, e["action"] if kind == "rejected" else tag))
        elif kind == "session_ended":
            session = trial / "sessions" / Path(e["transcript"]).parent.name
            path, thread = find_log(session, e["time"], rollouts)
            with (session / "token-usage.jsonl").open() as log:
                snapshots = [json.loads(line) for line in log]
            if not snapshots or snapshots[-1] != e["tokens"]:
                raise ValueError(f"Session total mismatch in {session}")
            opener = open
            if path.suffix == ".zst":
                from compression import zstd  # Python 3.14, only for compressed archives
                opener = zstd.open
            events = active.pop(agent)
            counts = Counter(tag for _, tag, _ in events)
            evidence = (e, meters.pop(agent), session / "transcript.jsonl", cached_weight)
            with opener(path, "rb") as fp:
                requests, missed = parse(fp, thread, snapshots, events, scripts[agent], interrupted=evidence)
            # The broker's round counter advances after the lead proposes.
            meta = dict(design=design, seed=seed, round=e["round"],
                        research_round=e["round"] + int(e["phase"] == "propose"),
                        agent=agent, phase=e["phase"], session=session.name)
            audits.append(dict(meta, requests=len(requests), status=e["status"],
                               peak_context=max(req.tokens["input_tokens"] for req in requests),
                               **{k: e["tokens"][k] for k in (*KEYS, "charged_tokens")},
                               **{"events_" + k: counts[k] for k in sorted(set(EVENTS.values()))},
                               **{"unmatched_" + k: missed[k] for k in sorted(set(EVENTS.values()))},
                               unmatched_commands=missed["CommandExecution"], unmatched_edits=missed["FileChange"],
                               unmetered_tail=missed["unmetered_tail"]))
            for i, req in enumerate(requests, 1):
                # Four equal spans of request indices, only for longer sessions.
                quartile = 1 + 4 * (i - 1) // len(requests) if len(requests) >= 20 else None
                by_agent[agent].append((dict(meta, request=i, quartile=quartile), req))
    if active:
        raise ValueError("Trial has unfinished sessions")
    for items in by_agent.values():
        label_seat(items)
    return [row for items in by_agent.values() for row, _ in items], audits


def summarize(rows, group):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in group)].append(r)
    for key, subset in sorted(groups.items()):
        inputs = sorted(r["input_tokens"] for r in subset)
        yield dict(zip(group, key), requests=len(subset),
                   **{k: sum(r[k] for r in subset) for k in METRICS},
                   median_context=median(inputs), peak_context=inputs[-1])


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path, help="token-experiments directory")
    parser.add_argument("--rollouts", type=Path, help="Optional historical Codex sessions root")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, audits, revisions = [], [], []
    for archive in ARCHIVES:
        with (EXPERIMENTS / archive / "cells.csv").open() as f:
            for cell in csv.DictReader(f):
                if cell.get("step") not in (None, "5c", "6a"):
                    continue
                trial = args.runs / cell["experiment"] / "trials" / cell["trial"]
                design = DESIGNS.get(cell["design"], cell["design"])
                batch, sessions = read_trial(trial, design, args.rollouts)
                if sum(r["charged_tokens"] for r in batch) != int(cell["charged_tokens"]):
                    raise ValueError(f"Cell total mismatch in {trial}")
                for tag, column in (("evaluate", "evaluate_calls"), ("submit", "submissions"),
                                    ("quick", "quick_checks")):
                    if sum(r["events_" + tag] for r in sessions) != int(cell[column]):
                        raise ValueError(f"{tag} count mismatch in {trial}")
                rows.extend(batch)
                audits.extend(sessions)
                if design == "L4":
                    revisions.extend(trial_rows(trial))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "requests.csv", rows)
    write(args.out / "sessions.csv", audits)
    write(args.out / "activities.csv", list(summarize(rows, ("design", "activity"))))
    long_sessions = [row for row in rows if row["quartile"]]
    write(args.out / "context.csv", list(summarize(long_sessions, ("quartile", "activity"))))
    write(args.out / "by_seat.csv", list(summarize(rows, ("design", "seed", "research_round", "agent", "activity"))))
    write(args.out / "reviews.csv", revisions)
    print(f"{len(rows)} metered responses from {len(audits)} sessions")


if __name__ == "__main__":
    main()
