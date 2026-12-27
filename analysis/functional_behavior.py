"""Reconcile one organization trial offline. No model, scoring or archived code execution.

    python -m analysis.functional_behavior --trial TRIAL_DIR --out REPORT_DIR

Use the historical study's verified meters and event matching. Distinguish process
polls from replies with no observed shell command. Outputs contain only counters,
categorical labels, job/factor IDs and log positions, never private message text.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from itertools import groupby, islice
import json
from pathlib import Path
import re

from analysis import agent_behavior as ab
from orchestrator import foreground_audit as fg
from orchestrator.events import read_events
from orchestrator.org.rules import Rules
from orchestrator.org.template import from_dict
from qrbase.artifacts import write_json

POLL = {"wait", "process_poll"}
TOOLS = re.compile(r"\btools\.(\w+)\s*\(")
COUNT = (*ab.KEYS, "raw_tokens", "charged_tokens")


def operation(calls, row):
    """One label per metered reply. A poll with an edit is not a pure poll."""
    if not calls:
        return "no_tool"
    if len(calls) != 1:
        return "mixed"
    name, text = calls[0]
    foreground = name == fg.NAME
    if foreground and "foreground_unfinished" in row.get("tags", "").split("|"):
        return "foreground_unfinished"
    if name in {"wait", "sleep"}:
        return "wait"
    tools = {"exec_command"} if foreground else set(TOOLS.findall(text))
    if tools == {"write_stdin"}:
        # Be conservative with unrecognised or non-empty stdin.
        rest = re.sub(r"""["']?chars["']?\s*:\s*(?:''|"")""", "", text)
        return "process_poll" if not re.search(r"\bchars\b", rest) else "other"
    label = row["activity"]
    # Job counts remain attached to the individual broker events. A single shell
    # invocation can submit several different jobs for one metered reply.
    if foreground and re.fullmatch(r"qr-batch\s+(?!--help)[^;&|\n]+", text.strip()):
        return "scoring_batch"
    if label in {"rejected", "mixed", "failed_edit", "notes", "factor", "script",
                 "quick", "evaluate", "submit", "poll", "team_read"}:
        return label
    if "apply_patch" in tools and re.search(r"\*\*\* (?:Add|Update) File: [\w./-]+\.json\b", text):
        return "coordination_file"
    if label == "other_write":
        return "other_write"
    if "exec_command" in tools:
        commands = [text.strip()] if foreground else re.findall(r"""\bcmd\s*:\s*['"`]([^\n\\'"`]*)""", text)
        if foreground and re.fullmatch(r"sleep\s+\d+(?:\.\d+)?[smh]?", commands[0]):
            return "wait"
        if foreground and re.match(r"(?:cat|tee)\b[^\n]*\.json\b", commands[0]) and "<<" in commands[0]:
            return "coordination_file"
        if (commands and tools <= {"exec_command", "write_stdin"}
                and all(re.fullmatch(r"qr-wait\s+(?!--help)[^;&|]+", c.strip()) for c in commands)):
            return "job_wait"
        if any(re.search(r"(?:^|[;&|]\s*)qr-(?:handover|vote|direct)\s+(?!--help)", c) for c in commands):
            return "coordinate"
        if commands and all(c.startswith("tail ") for c in commands):
            return "log_read"
        if any(re.search(r"\bqr-(?:quick|evaluate|submit)\s+(?!--help)", c) for c in commands):
            return "scoring_command"
        if label == "analysis":
            return "analysis"
        return "inspect"
    return "other"


def tool_windows(path):
    """Pair response-item tools to their own usage record, including calls with no command item."""
    calls = []
    opener = open
    if path.suffix == ".zst":
        from compression import zstd
        opener = zstd.open
    with opener(path, "rb") as fp:
        for line, raw in enumerate(fp, 1):
            r = json.loads(raw)
            p = r.get("payload") or {}
            if r["type"] == "response_item" and p.get("type") in {"function_call", "custom_tool_call"}:
                command = fg.foreground_command(p)
                calls.append((fg.NAME, command) if command is not None else (p.get("name"), p.get("input") or ""))
            if r["type"] == "token_usage_record":
                yield line, p["usage"], calls
                calls = []


def research_round(event):
    # The broker opens the research round after directors and allocators finish.
    return event["round"] + int(event["phase"] in {"direct", "allocate", "advise"})


def requests(trial, ledger, meta):
    org = meta["org"]
    design = f"{org['template']['name']}-{org['binding']}"
    rows, audit = ab.read_trial(trial, design, None, cached_weight=meta["cached_input_weight"])
    sessions = defaultdict(list)
    for row in rows:
        sessions[row["session"]].append(row)
    for session, batch in sessions.items():
        rollout = trial / "sessions" / session / "rollout.jsonl"
        if not rollout.exists():
            rollout = rollout.with_suffix(".jsonl.zst")
        # The verified parser excludes a possible interrupted, unmetered tail.
        for row, (line, usage, calls) in zip(batch, islice(tool_windows(rollout), len(batch)), strict=True):
            if any(usage[k] != row[k] for k in ab.KEYS):
                raise ValueError(f"Tool and token records differ in {session} line {line}")
            row.update(role=ledger[row["agent"]]["role"], operation=operation(calls, row),
                       raw_tokens=row["input_tokens"] + row["output_tokens"], usage_line=line)
    for row in [*rows, *audit]:
        row["research_round"] = research_round(row)
    return rows, audit


def totals(rows):
    return dict(requests=len(rows), **{k: sum(r[k] for r in rows) for k in COUNT},
                poll_requests=sum(r["operation"] in POLL for r in rows),
                poll_charged=sum(r["charged_tokens"] for r in rows if r["operation"] in POLL),
                job_wait_requests=sum(r["operation"] == "job_wait" for r in rows),
                job_wait_charged=sum(r["charged_tokens"] for r in rows if r["operation"] == "job_wait"))


def groups(rows, *keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys, key), **totals(batch)) for key, batch in sorted(grouped.items())]


def wait_streaks(rows):
    """Adjacent wait-only replies in one session. Adjacency does not establish job ownership."""
    records = []
    for session, batch in groupby(rows, key=lambda r: r["session"]):
        previous = None
        for waiting, replies in groupby(batch, key=lambda r: r["operation"] in POLL):
            items = list(replies)
            first, last = items[0], items[-1]
            if waiting:
                records.append(dict(session=session, agent=first["agent"], role=first["role"],
                                    research_round=first["research_round"], first_request=first["request"],
                                    last_request=last["request"], preceding_operation=previous,
                                    requests=len(items), charged_tokens=sum(r["charged_tokens"] for r in items),
                                    process_polls=sum(r["operation"] == "process_poll" for r in items)))
            previous = last["operation"]
    return records


def factor_paths(events, selection):
    """Trace submissions through novelty, tests and voting, including gate losses."""
    paths, ideas, tests, votes, gate = [], {}, {}, {}, {}
    for e in events:
        kind = e["type"]
        if kind == "org_action" and e["action"] == "submit" and "factor_id" in e:
            ideas[e["round"], e["agent"], e["factor_id"]] = e["target"].get("item")
        if kind == "handover" and e["kind"] == "results":
            tests.update({key: (e["agent"], value, e["seq"]) for key, value in e["results"].items()})
        if kind == "gate_vote":
            votes.update({key: (e["agent"], value, e["seq"]) for key, value in e["votes"].items()})
        if kind == "gate_result":
            gate.update({key: v["result"] for key, v in e["results"].items()})
            gate.update({key: "sent_past_the_gate" for key in e.get("sent_past_the_gate", [])})
        if kind == "submission_scored":
            key, score = e["factor_id"], e.get("score") or {}
            marginal = score.get("marginal") or {}
            paths.append(dict(round=e["round"], factor_id=key, coder=e["agent"], status=e["status"],
                              score_seq=e["seq"], cv_bps=score.get("pnl_bps"),
                              base_bps=marginal.get("team_best_set_cv_pnl_bps"),
                              marginal_bps=marginal.get("marginal_bps")))
    for row in paths:
        key = row["factor_id"]
        tester, test, test_seq = tests.get(key, (None, None, None))
        judge, vote, vote_seq = votes.get(key, (None, None, None))
        row.update(idea=ideas.get((row["round"], row["coder"], key)), tester=tester, test=test, test_seq=test_seq,
                   judge=judge, vote=vote, vote_seq=vote_seq, gate_result=gate.get(key),
                   selected=key in selection["final_set"],
                   selected_without_gate=key in selection.get("without_gate", {}).get("factor_ids", []))
    return paths


def jobs(events, ledger):
    """Repeat means same explicit action, ordered IDs and parameters. No CPU savings assumed."""
    seen, result = {}, []
    seconds = {e["job"]: e["seconds"] for e in events if e["type"] == "job_finished"}
    for e in events:
        kind = e["type"]
        if kind not in {"quick", "evaluate"}:
            continue
        ids = [e["factor_id"]] if kind == "quick" else e["factor_ids"]
        options = e.get("days") if kind == "quick" else e.get("folds")
        key = kind, tuple(ids), json.dumps(options, sort_keys=True)
        result.append(dict(job=e["job"], seq=e["seq"], round=e["round"], agent=e["agent"],
                           role=ledger[e["agent"]]["role"], action=kind, factors=len(ids),
                           ids="|".join(ids), default=options is None, repeat_of=seen.get(key),
                           seconds=seconds.get(e["job"])))
        seen.setdefault(key, e["job"])
    return result


# These counts come from broker events, including work not matched to a model request.
ACTIONS = ("quick", "evaluate", "submit", "read", "rejected", "ideas", "tested", "votes")
REQUEST_METRICS = ("requests", "poll_requests", "poll_charged", "job_wait_requests", "job_wait_charged")
TABLES = ("requests", "sessions", "roles", "seats", "rounds", "activities", "jobs", "factors", "allocations",
          "wait_streaks", "directions")
DECISIONS = ("issued", "renewed", "partial", "fallback", "missing")
DIRECT_METRICS = tuple(f"behavior_direct_{k}" for k in ("phases", *DECISIONS, "budget_stops"))
DATA_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration, ImportError, EOFError,
               AttributeError)
try:
    from compression.zstd import ZstdError
except ImportError:  # Python < 3.14 can still process uncompressed trials.
    pass
else:
    DATA_ERRORS += (ZstdError,)


def seconds(start, end):
    return (datetime.fromisoformat(end["time"]) - datetime.fromisoformat(start["time"])).total_seconds()


def direction_records(events, recipients, rounds_played):
    """Reconstruct binding delivery by supervisor and round. Never export instructions.

    In older trials a standing direction could set org_phase.output even when
    the supervisor gave no directions this round. Advice has no standing effect.
    """
    phases, deliveries, ends = {}, defaultdict(list), defaultdict(list)
    for e in events:
        agent = e.get("agent")
        if agent not in recipients:
            continue
        if e["type"] == "directions" and e.get("binds", True):
            deliveries[e["round"], agent].append(e)
        elif e["type"] == "org_phase" and e["phase"] == "direct":
            phases[e["round"], agent] = e
        elif e["type"] == "session_ended" and e["phase"] == "direct":
            ends[research_round(e), agent].append(e)
    records, standing = [], defaultdict(set)
    for number in range(1, rounds_played + 1):
        for agent, audience in recipients.items():
            key = number, agent
            phase, sessions = phases.get(key, {}), ends[key]
            current = {}
            for event in deliveries[key]:
                # Revisions count once per recipient. A renewal requires an existing instruction.
                for worker in set(event["given"]) & set(audience):
                    if event.get("kind") != "renewed":
                        current[worker] = "issued"
                    elif worker in standing[agent]:
                        current.setdefault(worker, "renewed")
            expected, covered = len(audience), len(current)
            renewed = sum(kind == "renewed" for kind in current.values())
            fallback = len(standing[agent] - current.keys())
            if not covered:
                decision = "fallback" if fallback else "missing"
            elif covered < expected:
                decision = "partial"
            else:
                decision = "renewed" if renewed == expected else "issued"
            standing[agent].update(current)
            last = sessions[-1] if sessions else {}
            audit = dict(decision=decision, covered=covered, expected=expected)
            records.append(dict(
                research_round=number, agent=agent, **audit, issued_seats=covered - renewed,
                renewed_seats=renewed, fallback_seats=fallback, missing_seats=expected - covered - fallback,
                target=phase.get("target"), charged_tokens=phase.get("charged"),
                sessions=len(sessions), skipped=bool(phase.get("skipped")),
                final_status=last.get("status"), budget_stop=last.get("status") == "token_budget",
                budget_sessions=sum(s["status"] == "token_budget" for s in sessions),
                session_end_seq=last.get("seq"), phase_seq=phase.get("seq"),
                direction_seqs="|".join(str(e["seq"]) for e in deliveries[key]),
                reported_output=phase.get("output"), reported_decision=phase.get("decision"),
                reported_covered=phase.get("covered"), reported_expected=phase.get("expected"),
                report_matches=all(phase.get(k) == v for k, v in audit.items()) if "decision" in phase else None))
    return records


def direct_summary(rows):
    counts = Counter(r["decision"] for r in rows)
    totals = {k: sum(r[k] for r in rows) for k in ("expected", "covered", "issued_seats", "renewed_seats",
                                                 "fallback_seats", "missing_seats", "budget_sessions")}
    absent = [r for r in rows if not r["covered"]]
    totals.update(charged_without_delivery=sum(r["charged_tokens"] or 0 for r in absent),
                  output_without_delivery=sum(r["reported_output"] is True for r in absent),
                  report_mismatches=sum(r["report_matches"] is False for r in rows))
    return dict(behavior_direct_phases=len(rows), behavior_direct_budget_stops=sum(r["budget_stop"] for r in rows),
                **{f"behavior_direct_{k}": counts[k] for k in DECISIONS},
                direction_totals=totals)


def session_records(events, seats):
    active, records = {}, []
    for e in events:
        agent, kind = e.get("agent"), e["type"]
        if kind == "session_started":
            if agent in active:
                raise ValueError("Overlapping sessions")
            active[agent] = e, Counter()
        elif kind == "session_ended":
            start, counts = active.pop(agent)
            if any(e[k] != start[k] for k in ("session", "phase", "round")):
                raise ValueError("Session identity mismatch")
            tokens = e["tokens"]
            records.append(dict(agent=agent, role=seats[agent]["role"], round=e["round"],
                                research_round=research_round(e), phase=e["phase"], session=e["session"],
                                status=e["status"], start_seq=start["seq"], end_seq=e["seq"],
                                session_seconds=seconds(start, e), session_limit=start.get("token_budget"),
                                raw_tokens=tokens["total_tokens"], charged_tokens=tokens["charged_tokens"],
                                **{k: tokens.get(k) for k in ab.KEYS}, **{k: counts[k] for k in ACTIONS}))
        elif agent in active:
            counts = active[agent][1]
            if kind in ACTIONS:
                counts[kind] += 1
            if kind == "handover":
                counts["ideas"] += len(e.get("items", []))
                counts["tested"] += len(e.get("results", {}))
            if kind == "gate_vote":
                counts["votes"] += len(e["votes"])
    if active:
        raise ValueError("Open sessions")
    return records


def use_sessions(sessions, verified):
    keys = (*COUNT, *ACTIONS, "session_seconds")
    result = {k: sum(r[k] for r in sessions) if all(r[k] is not None for r in sessions) else None
              for k in keys}
    result.update({k: sum(r[k] for r in sessions) if verified else None for k in REQUEST_METRICS})
    return dict(sessions=len(sessions), **result)


def attach_requests(trial, ledger, meta, sessions):
    rows, audits = requests(trial, ledger, meta)
    counts = {r["session"]: r for r in groups(rows, "session")}
    if len(sessions) != len(counts) or len(audits) != len(sessions):
        raise ValueError("Missing request meters")
    for s, audit in zip(sessions, audits, strict=True):
        batch = counts[s["session"]]
        if (any(s[k] != audit[k] for k in ("session", "agent", "research_round", "phase"))
                or any(s[k] != batch[k] for k in COUNT)):
            raise ValueError("Request and session meters disagree")
    for s, audit in zip(sessions, audits, strict=True):
        s.update(audit)
        s.update(counts[s["session"]])
    return rows


def allocation_records(events):
    """Record the separate offers and returns, including within-round changes."""
    rows, targets = [], defaultdict(dict)
    for e in events:
        kind = e["type"]
        if kind == "org_phase":
            # A matrix manager can both direct and vote in the same round.
            target = targets[e["round"], e["agent"]]
            target["available"] = target.get("available", 0) + e["target"]
            target["settled"] = target.get("settled", 0) + e["charged"]
        elif kind == "round_budgets":
            for agent, value in e["targets"].items():
                targets[e["round"], agent].update(available=value, settled=e["charged"][agent])
        elif kind == "org_round_budgets":
            for agent, value in e["base"].items():
                targets[e["round"], agent].update(base=value, moved=e["moves"].get(agent, 0),
                                                   drawn=e["drawn"].get(agent, 0))
        elif kind in {"rolling_grant", "rolling_settle", "rolling_stop",
                      "adaptive_grant", "adaptive_settle", "adaptive_stop"}:
            stop = kind.endswith("_stop")
            grants = e.get("hard", {}) if kind == "adaptive_grant" else e.get("grants", {})
            agents = grants if kind.endswith("_grant") else e.get("charged", [e.get("agent")])
            for agent in agents:
                target = targets[e["round"], agent]
                grant = grants.get(agent)
                returned = e.get("returned", {}).get(agent)
                if grant is not None:
                    target["granted"] = target.get("granted", 0) + grant
                if returned is not None:
                    target["returned"] = target.get("returned", 0) + returned
                    target["stage_charge"] = target.get("stage_charge", 0) + e["charged"][agent]
                if stop:
                    target["stop_reason"] = e["reason"]
                stage = "research" if kind.startswith("adaptive_") else e.get("stage")
                rows.append(dict(seq=e["seq"], research_round=e["round"], agent=agent, stage=stage,
                                 event=kind, granted=grant, inbox=e.get("inbox", {}).get(agent),
                                 pressure=e.get("pressure", {}).get(e.get("stage")),
                                 charged=e.get("charged", {}).get(agent), returned=returned,
                                 overrun=e.get("overrun", {}).get(agent),
                                 team_remaining=e.get("remaining") if not stop else None,
                                 stop_remaining=e.get("remaining") if stop else None,
                                 completed=e.get("completed"), stalled=e.get("stalled"), reason=e.get("reason")))
    return rows, targets


def summaries(meta, ledger, events, sessions, verified, rounds_played, pool):
    org = meta["org"]
    done = {e["agent"]: e for e in events if e["type"] == "agent_done"}
    seats, rounds, roles = [], [], []
    allocations, targets = allocation_records(events)
    if set(org["seats"]) != set(ledger) or set(ledger) != set(done):
        raise ValueError("Incomplete roster")
    by_seat, by_role = defaultdict(list), defaultdict(list)
    for s in sessions:
        by_seat[s["agent"]].append(s)
        by_role[s["role"]].append(s)
    for agent, seat in org["seats"].items():
        entry, end = ledger[agent], done[agent]
        batch = by_seat[agent]
        spent = use_sessions(batch, verified)
        initial, final = seat["token_budget"], end["token_budget"]
        tokens = entry["tokens"]
        if (spent["sessions"] != tokens["sessions"] or spent["raw_tokens"] != tokens.get("total_tokens", 0)
                or spent["charged_tokens"] != tokens.get("charged_tokens", 0)
                or spent["charged_tokens"] != end["charged_tokens"]
                or spent["charged_tokens"] + entry["unspent_charged_tokens"] != final
                or (verified and any(spent[k] != tokens.get(k, 0) for k in ab.KEYS))):
            raise ValueError("Session and ledger totals disagree")
        seats.append(dict(agent=agent, role=seat["role"], status=entry["status"], budget=initial,
                          final_budget=final, net_change=final - initial, unspent=entry["unspent_charged_tokens"],
                          **spent))
        for number in range(1, rounds_played + 1):
            target = targets[number, agent]
            use = use_sessions([s for s in batch if s["research_round"] == number], verified)
            if target.get("settled", use["charged_tokens"]) != use["charged_tokens"]:
                raise ValueError("Round and session totals disagree")
            if org.get("budget_policy") == "rolling" and target.get("stage_charge", 0) != use["charged_tokens"]:
                raise ValueError("Stage and session totals disagree")
            if org.get("budget_policy") == "adaptive" and seat["kind"] == "worker":
                if (target.get("stage_charge") != use["charged_tokens"]
                        or target["granted"] != use["charged_tokens"] + target["returned"]):
                    raise ValueError("Adaptive grant and session totals disagree")
            rounds.append(dict(research_round=number, agent=agent, role=seat["role"], **use,
                               **{k: target.get(k) for k in ("base", "moved", "available", "drawn",
                                                              "granted", "returned", "stop_reason")}))
    if (sum(row["budget"] for row in seats) != org["team_token_budget"]
            or sum(row["final_budget"] for row in seats) + pool != org["team_token_budget"]
            or sum(r["sessions"] for r in rounds) != len(sessions)):
        raise ValueError("Budget or session reconciliation failed")
    for role in sorted({s["role"] for s in seats}):
        members = [s for s in seats if s["role"] == role]
        roles.append(dict(role=role, budget=sum(s["budget"] for s in members),
                          final_budget=sum(s["final_budget"] for s in members), **use_sessions(by_role[role], verified)))
    return dict(roles=roles, seats=seats, rounds=rounds, allocations=allocations)


def report(trial, summary):
    meta = json.loads((trial / "trial.json").read_text())
    org = meta["org"]
    adapter = meta["adapter"]
    simulated = "Scripted" in adapter or adapter == "FakeAdapter"
    summary.update(adapter=adapter, simulated=simulated, seed=meta["seed"], template=org["template"]["name"],
                   binding=org["binding"], budget_policy=org.get("budget_policy", "fixed"),
                   team_token_budget=org["team_token_budget"], cached_input_weight=meta.get("cached_input_weight"))
    events = list(read_events(trial / "events.jsonl"))
    start = next(e for e in events if e["type"] == "trial_started")
    finish = next((e for e in events if e["type"] == "trial_finished"), None)
    if finish is None:
        # A failed or still running trial can have closed sessions, but no final ledger.
        counts = Counter(e["type"] for e in events)
        summary.update(trial_error="unfinished", observed_events=dict(counts),
                       closed_session_charged=sum(e["tokens"].get("charged_tokens", 0) for e in events
                                                  if e["type"] == "session_ended"))
        return {"allocations": allocation_records(events)[0]}
    rolling = summary["budget_policy"] == "rolling"
    close = next(e for e in events if e["type"] == "rolling_close") if rolling else {}
    rounds_played, pool = close.get("rounds", meta["rounds"]), close.get("remaining", 0)
    ledger = json.loads((trial / "agent_ledger.json").read_text())
    selection = json.loads((trial / "selection.json").read_text())
    sessions = session_records(events, org["seats"])
    rows = []
    status = "event_only"
    if "Codex" in adapter and not simulated:
        try:
            rows = attach_requests(trial, ledger, meta, sessions)
            status = "verified"
        except DATA_ERRORS as exc:
            # Keep event evidence. Never include an exception's potentially private text.
            status = "incomplete"
            summary["telemetry_error"] = type(exc).__name__
    verified = status == "verified"
    if not verified:
        for s in sessions:
            s.update(dict.fromkeys(REQUEST_METRICS))
    tables = summaries(meta, ledger, events, sessions, verified, rounds_played, pool)
    recipients = {}
    if "rights" in org["template"]:
        rules = Rules(from_dict(org["template"]))
        recipients = {a: rules.directs(a) for a in rules.directors}
    tables["directions"] = direction_records(events, recipients, rounds_played)
    streaks = wait_streaks(rows)
    tables.update(requests=rows, sessions=sessions, activities=groups(rows, "operation"), wait_streaks=streaks,
                  jobs=jobs(events, ledger), factors=factor_paths(events, selection))
    usage = use_sessions(sessions, verified)
    charged = usage["charged_tokens"]
    scored = sum(row["status"] == "scored" for row in tables["factors"])
    empty = [s for s in sessions if s["role"] == "idea" and not s["ideas"]]
    summary.update(behavior_status=status, behavior_elapsed_seconds=seconds(start, finish),
                   rounds_planned=meta["rounds"], rounds_played=rounds_played, stop_reason=close.get("reason"),
                   unspent=org["team_token_budget"] - charged, team_pool_remaining=pool if rolling else None,
                   behavior_budget_share=charged / org["team_token_budget"] if not simulated else None,
                   behavior_requests=usage["requests"], behavior_poll_requests=usage["poll_requests"],
                   behavior_poll_charged=usage["poll_charged"],
                   behavior_poll_share=usage["poll_charged"] / charged if verified and charged else None,
                   wait_streaks=len(streaks) if verified else None,
                   max_consecutive_polls=max((s["requests"] for s in streaks), default=0) if verified else None,
                   totals=usage, scored=scored, selected=len(selection["final_set"]),
                   accepted=selection.get("team_pool", {}).get("accepted"),
                   empty_idea_sessions=len(empty), empty_idea_charged=sum(s["charged_tokens"] for s in empty),
                   scored_per_million=1e6 * scored / charged if charged and not simulated else None,
                   repeated_jobs=sum(j["repeat_of"] is not None for j in tables["jobs"]),
                   **direct_summary(tables["directions"]))
    return tables


def write_behavior(trial, out):
    """Write a redacted result and return the flat columns used by the sweep registry."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(schema_version=1, behavior_status="incomplete", behavior_requests=None,
                   behavior_poll_requests=None, behavior_poll_charged=None, behavior_poll_share=None,
                   behavior_budget_share=None, behavior_elapsed_seconds=None, **dict.fromkeys(DIRECT_METRICS))
    try:
        tables = report(Path(trial), summary)
    except DATA_ERRORS as exc:
        summary["trial_error"] = type(exc).__name__
        tables = {}
    for name in TABLES:
        path = out / f"{name}.csv"
        if tables.get(name):
            ab.write(path, tables[name])
        else:
            # A rerun with missing telemetry must not leave an old request table in place.
            path.write_text("")
    write_json(out / "summary.json", summary)
    return {k: v for k, v in summary.items() if k.startswith("behavior_")}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(write_behavior(args.trial, args.out)))
