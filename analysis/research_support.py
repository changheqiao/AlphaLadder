"""Research tools and progress in one completed trial. Never execute archived code."""
import argparse
from collections import Counter
import json
from pathlib import Path

from analysis import private_reuse, tool_adoption
from orchestrator.events import read_events
from orchestrator.foreground_audit import foreground_arguments
from qrbase.artifacts import write_json


def outcomes(events):
    sessions, reminders, decisions, windows = {}, [], {}, {}
    receipts, pairs, matches = Counter(), set(), Counter()
    for event in events:
        kind = event["type"]
        session = event.get("session")
        if kind == "session_ended" and event["phase"] == "research":
            sessions[session] = event["tokens"]["charged_tokens"]
        elif kind == "research_window":
            windows[session] = event
        elif kind == "research_reminder":
            reminders.append(event)
        elif kind == "research_decision":
            decisions[session, event["reminder_request"]] = event
        elif kind == "stats_called":
            receipts.update(event["names"])
            pairs.update((event["agent"], name) for name in event["names"])
        elif kind == "research_suggestions":
            matches.update(tool["match"] for tool in event["suggested"])

    rows = []
    for event in reminders:
        session = event["session"]
        decision = decisions.get((session, event["request"]), {})
        end = windows.get(session)
        rows.append(dict(session=session, request=event["request"], idle=event["idle"],
                         decision=decision.get("decision"), evidence=decision.get("evidence"),
                         progress_later=end["progress"] > event["progress"] if end else None,
                         charged_to_session_end=sessions[session] - event["charged"]))
    # The same stretch may trigger two reminders. Count a session's tail only once.
    tails = {}
    for row in rows:
        tails.setdefault(row["session"], row)
    return dict(missing_windows=len(sessions.keys() - windows.keys()), monitored_sessions=len(windows),
                foreground_checks=sum(e.get("checks", 0) for e in windows.values()),
                reminders=rows, reminded_sessions=len(tails),
                sessions_with_progress_later=sum(r["progress_later"] is True for r in tails.values()),
                charged_after_first_reminder=sum(r["charged_to_session_end"] for r in tails.values()),
                built_in_reports=dict(receipts), built_in_seat_function_pairs=len(pairs),
                suggestions=dict(matches))


def idea_replay(events):
    """Estimate eligibility after each receipt, not delivery to a model or savings.

    The broker emits token receipts and handovers asynchronously. An actual
    reminder also requires a subsequent foreground response, no pending work
    and free downstream capacity. Do not reconstruct unobserved commands.
    """
    from research_runtime.host.progress import Window

    ideas, active, rows = set(), {}, []
    for event in events:
        kind, agent = event["type"], event.get("agent")
        if kind == "trial_started":
            seats = event.get("org", {}).get("seats", {})
            ideas = {a for a, seat in seats.items() if seat["role"] == "idea"}
        if (agent not in ideas or event.get("phase") != "research" or
                kind not in {"session_started", "session_ended", "token_usage", "handover"}):
            continue
        if kind == "session_started":
            active[agent] = Window(0, target=event["token_budget"]), []
        win, marks = active[agent]
        if kind == "handover" and event["kind"] == "ideas":
            win.observe(win.progress + len(event["items"]))
        elif kind == "token_usage":
            usage = event["tokens"]
            win.observe(win.progress, usage["total_tokens"], usage["charged_tokens"])
            if win.check(True)[1]:
                marks.append(dict(request=win.requests, gap=win.idle, delivered=win.progress,
                                  charged=win.charged))
        elif kind == "session_ended":
            rows.append(dict(session=event["session"], requests=win.requests, delivered=win.progress,
                             charged=event["tokens"]["charged_tokens"], eligible_at=marks))
            del active[agent]
    return rows


def returned_hints(trial, sessions):
    """Only count structured fields on the returned tool envelope, never shell output."""
    counts = Counter(commands=0, checkpoints=0, private_hints=0, unavailable=0)
    for session in sessions:
        if session["phase"] != "research":
            continue
        path = trial / "sessions" / session["session"] / "transcript.jsonl"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing foreground transcript")
        with path.open() as lines:
            for line in lines:
                event = json.loads(line)
                item = event.get("item")
                if event.get("type") != "item.completed" or foreground_arguments(item) is None:
                    continue
                counts["commands"] += 1
                blocks = (item.get("result") or {}).get("content", [])
                try:
                    payload = json.loads(blocks[0]["text"])
                    if not isinstance(payload.get("output"), str):
                        raise ValueError("missing command result")
                except (IndexError, KeyError, AttributeError, TypeError, ValueError):
                    counts["unavailable"] += 1
                    continue
                counts["checkpoints"] += bool(payload.get("research_checkpoint"))
                counts["private_hints"] += bool(payload.get("private_reuse"))
                counts["unavailable"] += bool(payload.get("research_notice_unavailable"))
    return dict(counts)


def report(trial, out):
    trial, out = Path(trial), Path(out)
    reuse = private_reuse.audit_trial(trial)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "private_reuse.json", reuse)
    adoption = tool_adoption.report(trial, out / "adoption")
    if not adoption["simulated"] and adoption["organization"] == "functional":
        write_json(out / "idea_replay.json", {
            "evidence": "Threshold replay on metered responses only. Ignores waits, tool boundaries and capacity.",
            "sessions": idea_replay(read_events(trial / "events.jsonl"))})
    data = dict(evidence="Static duplicates and import edges. Built-in names reported at process exit. "
                         "A reminder is issued by the broker. A decision is self-reported. Progress means "
                         "a later distinct stage item or scoring task in that session. Costs include support. "
                         "No execution guarantee, counterfactual savings or causal attribution.",
                private=reuse["totals"], adoption=adoption, **outcomes(read_events(trial / "events.jsonl")))
    data["returned_hints"] = (returned_hints(trial, reuse["sessions"])
                              if data["monitored_sessions"] and not adoption["simulated"] else None)
    write_json(out / "summary.json", data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.trial, args.out), indent=2))
