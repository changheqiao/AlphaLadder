"""Summarize reviewer activity in finished L4 trials, one row per round.

Every review replaces the entire queue. Changes count distinct decisions, so a
reversal counts once under "any" and zero under "first_last". "After_first"
counts evaluate events after the first review, including in the same session.
"Later" uses only sessions started after that review. Session totals are metered
charges for the whole role, including research, evaluation and writing.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

from orchestrator.events import read_events
from orchestrator.review_team import REVIEWER


def _round(events):
    queues = [e["factor_ids"] for e in events if e["type"] == "review_queue"]
    if len(queues) != 1:
        raise ValueError("Expected one review queue per round")
    queue = queues[0]
    batches = []
    starts = {}
    sessions = []
    evaluations = []
    team_charge = team_evals = 0
    for event in events:
        kind = event["type"]
        agent = event.get("agent")
        seq = event["seq"]
        if kind == "session_started":
            if agent in starts:
                raise ValueError("Overlapping sessions for the same seat")
            starts[agent] = seq
        elif kind == "session_ended":
            if agent not in starts:
                raise ValueError("Session ended without a start")
            start = starts.pop(agent)
            charge = event["tokens"]["charged_tokens"]
            team_charge += charge
            if agent == REVIEWER:
                sessions.append((start, charge))
        elif kind == "evaluate":
            team_evals += 1
            if agent == REVIEWER:
                if agent not in starts:
                    raise ValueError("Evaluation outside reviewer session")
                evaluations.append(seq)
        elif kind == "review":
            notes = event["reviews"]
            if REVIEWER not in starts or notes.keys() != set(queue):
                raise ValueError("Expected a full queue in an active reviewer session")
            batches.append((seq, notes))
    if starts or bool(queue) != bool(batches):
        raise ValueError("Unfinished sessions or inconsistent review queue")

    first = batches[0][0] if batches else float("inf")
    later = [(start, charge) for start, charge in sessions if start > first]
    boundary = later[0][0] if later else float("inf")
    row = {
        "team_charged_tokens": team_charge, "team_evaluations": team_evals,
        "reviewer_sessions": len(sessions), "reviewer_charged_tokens": sum(c for _, c in sessions),
        "later_sessions": len(later), "later_charged_tokens": sum(c for _, c in later),
        "reviewer_evaluations": len(evaluations),
        "after_first_evaluations": sum(seq > first for seq in evaluations),
        "later_evaluations": sum(seq > boundary for seq in evaluations),
        "review_batches": len(batches), "decisions": len(queue),
    }
    # A reviewer can revise their report several times in one session.
    before_later = sum(seq < boundary for seq, _ in batches)
    for name, field in (("verdict", "verdict"), ("veto", "vetoed")):
        histories = [[notes[key][field] for _, notes in batches] for key in queue]
        row[name + "_changes_first_last"] = sum(h[0] != h[-1] for h in histories)
        row[name + "_changes_any"] = sum(len(set(h)) > 1 for h in histories)
        row[name + "_changes_later"] = sum(h[before_later - 1] != h[-1] for h in histories)
    return row


def trial_rows(trial):
    trial = Path(trial)
    rounds = defaultdict(list)
    start = finish = None
    for event in read_events(trial / "events.jsonl"):
        if event["type"] == "trial_started":
            start = event
        elif event["type"] == "trial_finished":
            finish = event
        elif event["type"] in {"session_started", "session_ended", "evaluate", "review_queue", "review"}:
            rounds[event["round"]].append(event)
    if not start or not finish or sorted(rounds) != list(range(1, start["rounds"] + 1)):
        raise ValueError("Expected a finished trial with all rounds")
    rows = [{"trial": trial.name, "seed": start["seed"], "round": number, **_round(rounds[number])}
            for number in sorted(rounds)]
    if sum(r["team_evaluations"] for r in rows) != finish["evaluate_calls"]:
        raise ValueError("Evaluation count disagrees with trial total")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+", help="L4 trial directory with events.jsonl")
    args = parser.parse_args(argv)
    rows = [row for trial in args.trials for row in trial_rows(trial)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
