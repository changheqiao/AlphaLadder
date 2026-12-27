"""Offline static audit of completed, cumulative per-seat work snapshots.

Run python -m analysis.private_reuse TRIAL [--out REPORT.json]. No commands
or archived modules are executed. Keep this operator report out of seat briefs.
"""
import argparse
import json
from pathlib import Path
import re

from research_runtime.private_reuse import History, scan_work


def _completed(trial):
    sessions, labels, finished = [], set(), False
    with (trial / "events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["type"] == "trial_finished":
                finished = True
            if event["type"] != "session_ended":
                continue
            label = event["session"]
            if finished or label in labels or not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
                raise ValueError("Unexpected, duplicate or unsafe session identifier")
            labels.add(label)
            sessions.append((label, event["agent"], event["round"], event["phase"]))
    if not finished:
        raise ValueError("This audit requires a finished trial")
    return sessions


def audit_trial(trial: Path) -> dict:
    """Process end events in order, including same-round continuations/support."""
    trial = Path(trial)
    root = trial / "sessions"
    if root.is_symlink() or (trial / "events.jsonl").is_symlink():
        raise ValueError("Expected local trial artifacts")
    seats, rows = {}, []
    for label, agent, number, phase in _completed(trial):
        session = root / label
        if session.is_symlink():
            raise ValueError("Expected a local session directory")
        result = scan_work(session / "work", seen=seats.setdefault(agent, History()))
        rows.append(dict(session=label, agent=agent, round=number, phase=phase, **result))
    return {
        "evidence": "static_work_snapshots",
        "interpretation": (
            "New local import edges and new duplicate helper occurrences per seat, "
            "first observed in session-end order. Counts in duplicate groups are cumulative. "
            "Repeated characters count AST source spans once, excluding the first copy. "
            "Standalone factor files are excluded from duplicate counts. "
            "Snapshots cannot establish generation, execution, equivalent behavior or savings."
        ),
        "totals": {
            "seats": len(seats),
            "sessions": len(rows),
            "limited_sessions": sum(bool(r["truncated"] or r["skipped"]) for r in rows),
            "import_edges": sum(i["count"] for r in rows for i in r["imports"]),
            "duplicate_copies": sum(d["new_copies"] for r in rows for d in r["duplicates"]),
            "repeated_chars": sum(r["repeated_chars"] for r in rows),
        },
        "sessions": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = json.dumps(audit_trial(args.trial), indent=2, ensure_ascii=False)
    if args.out:
        with args.out.open("x") as output:
            print(report, file=output)
    else:
        print(report)


if __name__ == "__main__":
    main()
