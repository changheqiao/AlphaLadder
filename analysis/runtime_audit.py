"""Offline runtime counters for any organization. Never execute trial code or read transcripts.

    python -m analysis.runtime_audit --trial TRIAL_DIR --out REPORT_DIR

Charges and foreground calls come from closed sessions. Manager targets and bills
describe completed org_phase records. The bill already appears in session charges.
Queue pressure counts wait episodes. Only verified behavior reports can identify
pure model polls. Missing poll telemetry is null.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

from orchestrator.events import read_events
from qrbase.artifacts import write_json


JOBS = {"job_queued": "queued", "job_finished": "completed", "job_failed": "failed"}
ACTION_FIELDS = (*JOBS.values(), "busy_refusals")
FIELDS = ("closed_sessions", "charged_tokens", "foreground_sessions", "foreground_calls", "foreground_timeouts",
          *ACTION_FIELDS, "queue_backpressure", "paused_waits", "blocked_waits", "manager_assigned", "manager_charged")
POLL_FIELDS = ("poll_requests", "poll_charged")
DATA_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, csv.Error)


def _polls(trial, totals, phases):
    """Only copy verified meters. Independently reconcile optional session rows before grouping."""
    root = trial / "behavior"
    try:
        data = json.loads((root / "summary.json").read_text())
        if data["behavior_status"] != "verified" or data.get("simulated"):
            return
        meters = data.get("totals", {})
        if (meters.get("sessions", totals["closed_sessions"]) != totals["closed_sessions"]
                or meters.get("charged_tokens", totals["charged_tokens"]) != totals["charged_tokens"]):
            return
        polls = {k: data[f"behavior_{k}"] for k in POLL_FIELDS}
        if (not all(type(v) is int and v >= 0 for v in polls.values())
                or polls["poll_charged"] > totals["charged_tokens"]):
            return
        totals.update(polls)
        by_phase = defaultdict(Counter)
        with (root / "sessions.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                counts = by_phase[row["phase"]]
                counts["closed_sessions"] += 1
                for k in ("charged_tokens", *POLL_FIELDS):
                    counts[k] += int(row[k])
        if any(sum(r[k] for r in by_phase.values()) != polls[k] for k in POLL_FIELDS):
            return
        if set(by_phase) - set(phases) or any(by_phase[p][k] != r[k] for p, r in phases.items()
                                             for k in ("closed_sessions", "charged_tokens")):
            return
        for phase, counts in phases.items():
            counts.update({k: by_phase[phase][k] for k in POLL_FIELDS})
    except DATA_ERRORS:
        # Missing or incomplete request data must not erase independent broker evidence.
        return


def _seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid job duration")
    return value


def _timings(samples):
    """Wall seconds per job, not additive agent time. Missing telemetry stays unknown."""
    def summarize(values):
        if not values:
            return {"n": 0, "sum": None, "p95": None}
        return {"n": len(values), "sum": round(sum(values), 6),
                "above_90s": sum(v > 90 for v in values), "above_600s": sum(v > 600 for v in values),
                "p95": round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 6)}

    return {action: {name: summarize(columns[name]) for name in ("queue_seconds", "scoring_seconds", "job_seconds")}
            for action, columns in sorted(samples.items())}


def report(trial, out):
    """Write redacted counters, retaining the valid prefix of a truncated trial."""
    trial, out = Path(trial), Path(out)
    phases, actions = defaultdict(Counter), defaultdict(Counter)
    active, queued, settled = set(), {}, set()
    samples, running = defaultdict(lambda: defaultdict(list)), {}
    started = finished = False
    simulated = error = None
    try:
        for e in read_events(trial / "events.jsonl"):
            kind = e["type"]
            if kind == "trial_started":
                started = True
                adapter = e.get("adapter", "")
                simulated = "Scripted" in adapter or adapter == "FakeAdapter"
            elif kind == "trial_finished":
                finished = True
            elif kind == "session_started":
                active.add(e["agent"])
            elif kind == "session_ended":
                active.discard(e.get("agent"))
                counts = phases[e["phase"]]
                tokens, guard = e["tokens"], e.get("guard") or {}
                # token_usage is cumulative and guard_hit repeats these same guard counters.
                counts["closed_sessions"] += 1
                counts["charged_tokens"] += tokens.get("charged_tokens", tokens.get("total_tokens", 0))
                counts["foreground_sessions"] += int("foreground_calls" in guard)
                counts["foreground_calls"] += guard.get("foreground_calls", 0)
                counts["foreground_timeouts"] += guard.get("foreground_timeouts", 0)
            elif kind == "org_phase":
                counts = phases[e["phase"]]
                counts["manager_assigned"] += e["target"]
                counts["manager_charged"] += e["charged"]
            elif kind == "queue_backpressure":
                if e["available"] != 0 or not all(isinstance(e[k], bool) for k in ("paused", "blocked")):
                    raise ValueError("Invalid queue wait")
                counts = phases[e["phase"]]
                counts["queue_backpressure"] += 1
                counts["paused_waits"] += int(e["paused"])
                counts["blocked_waits"] += int(e["blocked"])
            elif kind == "job_started":
                job, action = e["job"], e["action"]
                if job in running or job in settled or queued.get(job) != (e["phase"], action):
                    raise ValueError("Unmatched job start")
                running[job] = _seconds(e["queue_seconds"]) if "queue_seconds" in e else None
                if running[job] is not None:
                    samples[action]["queue_seconds"].append(running[job])
            elif kind in JOBS or (kind == "rejected" and str(e.get("reason", "")).startswith("busy:")):
                phase, action = e["phase"], e["action"]
                if kind in JOBS:
                    job = e["job"]
                    if kind == "job_queued":
                        if job in queued:
                            raise ValueError("Duplicate job")
                        queued[job] = phase, action
                    elif job in settled or queued.get(job) != (phase, action):
                        raise ValueError("Unmatched job outcome")
                    else:
                        settled.add(job)
                        if kind == "job_finished" and "seconds" in e:
                            duration = _seconds(e["seconds"])
                            samples[action]["scoring_seconds"].append(duration)
                            if running.get(job) is not None:
                                samples[action]["job_seconds"].append(running[job] + duration)
                key = JOBS.get(kind, "busy_refusals")
                phases[phase][key] += 1
                actions[action][key] += 1
    except DATA_ERRORS as exc:
        error = type(exc).__name__

    pending = len(queued) - len(settled)
    partial = not started or not finished or bool(error or active or pending)
    totals = {k: sum(row[k] for row in phases.values()) for k in FIELDS}
    rows = {p: {**{k: r[k] for k in FIELDS}, **dict.fromkeys(POLL_FIELDS)} for p, r in sorted(phases.items())}
    totals.update(dict.fromkeys(POLL_FIELDS))
    if not partial and not simulated:
        _polls(trial, totals, rows)
    status = "verified" if totals["poll_requests"] is not None else "event_only"
    summary = dict(schema_version=1, status="incomplete" if partial else status, finished=finished, partial=partial,
                   event_error=error, simulated=simulated, open_sessions=len(active), pending_jobs=pending,
                   **totals, by_action={a: {k: r[k] for k in ACTION_FIELDS} for a, r in sorted(actions.items())},
                   job_timings=_timings(samples), by_phase=rows)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "by_phase.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("phase", *FIELDS, *POLL_FIELDS), lineterminator="\n")
        writer.writeheader()
        for phase, row in rows.items():
            writer.writerow(dict(phase=phase, **row))
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.trial, args.out)))
