"""Render broker events to a lightweight trial monitor."""
import argparse
from html import escape
import json
from pathlib import Path
import time

from orchestrator.events import read_events, replay
from qrbase.artifacts import atomic_bytes


def render(trial, output):
    path = Path(trial) / "events.jsonl"
    events = list(read_events(path))
    state = replay(path)
    round_number = max((e.get("round", 0) for e in events), default=0)
    pending = {e["job"] for e in events if e["type"] == "job_queued"} - {
        e["job"] for e in events if e["type"] in {"job_finished", "job_failed"}
    }
    spend = {}
    for event in events:
        if event["type"] == "session_started":
            entry = spend.setdefault(event["agent"], {"budget_usd": 0, "spent_usd": 0})
            entry["budget_usd"] += event["budget_usd"]
        if event["type"] == "session_ended":
            spend[event["agent"]]["spent_usd"] += event["cost_usd"]
    latencies = [e["seconds"] for e in events if e["type"] == "job_finished"]
    monitor = {
        "round": round_number, "outstanding_jobs": len(pending), "spend_by_agent": spend,
        "mean_job_seconds": sum(latencies) / len(latencies) if latencies else None,
        "library": list(state["library"].values()),
    }
    details = escape(json.dumps(monitor, indent=2, ensure_ascii=False))
    page = f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30"><title>Trial monitor</title><h1>{escape(path.parent.name)}</h1><pre>{details}</pre>'
    atomic_bytes(output, page.encode())
    return bool(events) and events[-1]["type"] in {"trial_finished", "trial_failed"}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-monitor")
    parser.add_argument("trial", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args(argv)
    while True:
        terminal = render(args.trial, args.output)
        if terminal or not args.watch:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
