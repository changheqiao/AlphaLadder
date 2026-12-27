"""Full trajectories of a trial, for learning from paths later (docs/TRAJECTORY.md has the schema).

The trial's own records stay the source of truth and stay append-only: the broker's event log
(events.jsonl), and per session the exact prompt (prompt.txt), the model's raw transcript
(transcript.jsonl), the time each transcript line was read (line-times.jsonl) and, for Codex, its
rollout. `build` compiles them into one JSONL file per run, trajectory.jsonl, with the run header,
every session and agent step, every control decision and message, and the validation outcome of
every submission joined back to the step that made it. It never reads sealed data.

Holdout rewards go in a second append-only file, trajectory.holdout.jsonl, written only by `join`
from a published sealed score, after the run has finished. Both sit in the trial directory beside the
event log, outside every agent workdir; no agent tool reads them.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from qrbase.artifacts import atomic_bytes
from orchestrator import foreground_audit as fg

SCHEMA_VERSION = 1
FILE, HOLDOUT_FILE = "trajectory.jsonl", "trajectory.holdout.jsonl"
PROJECT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("orchestrator", "qrbase", "score", "baselines", "harness")
# The task every trial runs today (Task A). A later task records its own name in trial.json["task"].
DEFAULT_TASK = "last_hour_return: close / price_1500 - 1, long-short pnl_bps"

DECISIONS = {
    # assign: who works on what
    "assign": "assign", "directions_assigned": "assign", "cards_proposed": "assign", "cards_assigned": "assign",
    # accept or reject: vetoes, nominations and the final set
    "review": "accept_reject", "nominate": "accept_reject", "select": "accept_reject",
    "lead_pick": "accept_reject", "final_set": "accept_reject",
    # reallocate or pivot: closing cards and tests, reflections, moving budget between seats
    "card_closed": "reallocate_pivot", "test_closed": "reallocate_pivot", "reflection": "reallocate_pivot",
    "lead_handover": "reallocate_pivot", "seat_budgets": "reallocate_pivot", "round_budgets": "reallocate_pivot",
    # organization templates: directions and advice, the gate's votes and results, the allocator's moves
    "directions": "assign", "gate_vote": "accept_reject", "gate_result": "accept_reject",
    "allocation": "reallocate_pivot", "org_round_budgets": "reallocate_pivot",
    # stages: what each seat was handed is who works on what
    "org_step": "assign",
}
# A handover between stages, by what is handed: ideas for the next stage to write, a pass or fail
# on a factor, work sent back or a line stopped after duplicate checks.
HANDOVERS = {"ideas": "assign", "results": "accept_reject", "back": "reallocate_pivot", "stopped": "reallocate_pivot"}
SKIPPED_LINES = {"stream_event", "rate_limit_event", "item.started", "item.updated", "turn.started"}
SUBMIT_MARKERS = ("qr-submit",)


def dumps(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()


def code_identity():
    """Git commit (with a dirty flag) and a hash of the harness source, taken when a trial starts."""
    digest = hashlib.sha256()
    for directory in CODE_DIRS:
        for path in sorted((PROJECT / directory).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".md", ".json"} and "__pycache__" not in path.parts:
                digest.update(str(path.relative_to(PROJECT)).encode() + b"\0" + path.read_bytes() + b"\0")
    identity = {"source_sha256": digest.hexdigest(), "commit": None, "dirty": None}
    try:
        identity["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True,
                                            text=True, timeout=10, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT,
                                capture_output=True, text=True, timeout=10, check=True).stdout
        identity["dirty"] = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return identity


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(path):
    """(line number, decoded dict) for every line; a line that is not a JSON object decodes to {}."""
    if not path.exists():
        return
    with path.open("rb") as stream:
        for number, line in enumerate(stream, start=1):
            try:
                value = json.loads(line)
            except ValueError:
                value = {}
            yield number, value if isinstance(value, dict) else {}


def role_of(agent, phase):
    if agent == "lead":
        return "manager"
    if phase == "critique":
        return "reviewer"
    return "worker"


# ---------------------------------------------------------------- transcripts to agent steps

def parse_transcript(path, times=None):
    """Agent steps of one session's transcript (Claude stream-json, Codex exec JSON or the fake
    adapter's lines). A model step holds one model response: its output blocks, its tool calls and,
    attached to each call, the tool's result. Context for step k is the session input plus steps < k."""
    times = dict(times or {})
    steps, calls, foreground = [], {}, {}

    def add(line, **fields):
        steps.append({"step": len(steps), "line": line, "time": times.get(line), **fields})
        return steps[-1]

    for line, event in read_jsonl(path):
        kind = event.get("type")
        if line not in times and isinstance(event.get("time"), str):   # the fake adapter stamps its lines
            times[line] = event["time"]
        if kind in {"item.started", "item.completed"}:
            item = event.get("item") or {}
            args = fg.foreground_arguments(item)
            if args is not None:
                key = item.get("id")
                if key not in foreground:
                    call = {"id": key, "name": fg.NAME, "input": args, "result": None}
                    foreground[key] = call
                    add(line, type="model", output=[], tool_calls=[call])
                if kind == "item.completed":
                    foreground[key]["result"] = dict(fg.foreground_result(item), line=line, time=times.get(line))
                continue
        if kind in SKIPPED_LINES or not event:
            continue
        if kind == "assistant":                      # Claude: one line per content block of a message
            message = event.get("message") or {}
            key = message.get("id")
            step = steps[-1] if steps and steps[-1]["type"] == "model" and key and steps[-1].get("message_id") == key \
                else add(line, type="model", message_id=key, model=message.get("model"), output=[], tool_calls=[])
            for block in message.get("content") or []:
                if block.get("type") == "tool_use":
                    call = {"id": block.get("id"), "name": block.get("name"), "input": block.get("input"),
                            "result": None}
                    step["tool_calls"].append(call)
                    calls[call["id"]] = call
                else:
                    step["output"].append(block)
            if message.get("usage"):
                step["tokens"] = message["usage"]
        elif kind == "user":                         # Claude: tool results, or text sent into the session
            content = (event.get("message") or {}).get("content")
            blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
            other = []
            for block in blocks:
                call = calls.get(block.get("tool_use_id")) if block.get("type") == "tool_result" else None
                if call is not None:
                    call["result"] = {"content": block.get("content"), "is_error": bool(block.get("is_error")),
                                      "line": line, "time": times.get(line)}
                else:
                    other.append(block)
            if other:
                add(line, type="user", content=other)
        elif kind == "result":
            add(line, type="session_result", **{key: event.get(key) for key in (
                "subtype", "is_error", "num_turns", "usage", "total_cost_usd", "result", "permission_denials")})
        elif kind == "system":
            add(line, type="system", subtype=event.get("subtype"),
                **{key: event.get(key) for key in ("model", "tools") if key in event})
        elif kind == "item.completed":               # Codex exec
            item = dict(event.get("item") or {})
            if item.get("type") in {"agent_message", "reasoning"}:
                add(line, type="model", output=[item], tool_calls=[])
            else:
                result = {key: item.pop(key) for key in ("aggregated_output", "exit_code", "status", "output")
                          if key in item}
                add(line, type="model", output=[], tool_calls=[{
                    "id": item.get("id"), "name": item.get("type"), "input": item,
                    "result": {**result, "line": line, "time": times.get(line)}}])
        elif kind in {"turn.completed", "turn.failed", "thread.started"}:
            add(line, type=kind, **{key: value for key, value in event.items() if key != "type"})
        elif kind == "qr_tool":                      # the fake adapter
            add(line, type="model", output=[], tool_calls=[{
                "id": None, "name": "qr-" + str((event.get("argv") or [""])[0]), "input": {"argv": event.get("argv")},
                "result": {"content": event.get("response"), "error": event.get("error"),
                           "is_error": "error" in event, "line": line, "time": times.get(line)}}])
        else:
            add(line, type="other", raw=event)
    if foreground:
        _foreground_times(path.with_name("rollout.jsonl"), foreground.values())
    return steps


def _foreground_times(path, calls):
    """The CLI uses different IDs and its line receipt clock is polled. Confirm
    launch order and arguments before using the rollout's execution windows."""
    completed = [call for call in calls if call["result"] is not None]
    windows = []
    for _, row in read_jsonl(path):
        p = row.get("payload") or {}
        if row.get("type") != "event_msg" or p.get("type") != "item_completed":
            continue
        args = fg.foreground_arguments(p.get("item"))
        if args is not None and all(isinstance(p.get(field), int) for field in ("started_at_ms", "completed_at_ms")):
            windows.append((p["started_at_ms"], p["completed_at_ms"], args, p["item"]["id"]))
    windows.sort(key=lambda item: item[0])
    if [call["input"] for call in completed] == [args for _, _, args, _ in windows]:
        for call, (start, end, _, key) in zip(completed, windows, strict=True):
            call.update(started_at_ms=start, completed_at_ms=end, rollout_id=key)


def failed(call):
    if call.get("name") == fg.NAME and call.get("result") is None:
        return True
    result = call.get("result") or {}
    return bool(result.get("is_error") or result.get("error")) or result.get("exit_code") not in (None, 0)


def submit_steps(steps):
    """(step index, result text) of the tool calls that submitted a factor and were not refused, in order."""
    found = []
    for step in steps:
        for call in step.get("tool_calls") or []:
            if (call["name"] == "qr-submit" or any(marker in json.dumps(call["input"]) for marker in SUBMIT_MARKERS)) \
                    and not failed(call):
                found.append((step["step"], json.dumps(call.get("result"), default=str)))
    return found


def submit_step(made, used, factor_id, ordinal):
    """The step that submitted this factor: the first unused submit whose result names the factor id,
    else the submit in the same position among the session's accepted submits."""
    for index, (step, text) in enumerate(made):
        if index not in used and factor_id in text:
            used.add(index)
            return step
    if ordinal < len(made) and ordinal not in used:
        used.add(ordinal)
        return made[ordinal][0]
    return None


# ---------------------------------------------------------------- build

def build(trial):
    """Compile trial/trajectory.jsonl from the trial's records. Safe to rerun: it is a derived view."""
    trial = Path(trial).resolve()
    run_id = trial.name
    meta = json.loads((trial / "trial.json").read_text()) if (trial / "trial.json").exists() else {}
    events = [event for _, event in read_jsonl(trial / "events.jsonl")]
    records = []

    def emit(kind, **fields):
        records.append({"kind": kind, "run": run_id, **fields})

    types = {event.get("type") for event in events}
    status = "finished" if "trial_finished" in types else "failed" if "trial_failed" in types else "aborted"
    code = meta.get("code") or {**code_identity(), "hashed_at": "build"}
    knobs = {key: meta.get(key) for key in (
        "structure", "n", "rounds", "visibility", "division", "fix", "matched_n", "workers", "researcher_budget",
        "lead_manage_budget", "lead_select_budget", "session_token_cap", "cached_input_weight") if key in meta}
    emit("run", schema_version=SCHEMA_VERSION, built_at=datetime.now(timezone.utc).isoformat(), status=status,
         error=next((event.get("error") for event in events if event.get("type") == "trial_failed"), None),
         structure=meta.get("structure"), knobs=knobs, task=meta.get("task", DEFAULT_TASK),
         models={"researcher": meta.get("researcher_model"), "lead": meta.get("lead_model"),
                 "seats": meta.get("seat_models"), "adapter": meta.get("adapter")},
         seed=meta.get("seed"), token_budget=meta.get("token_budget_per_agent"),
         spend_limit_usd=meta.get("spend_limit"), code=code,
         data={"data_id": meta.get("data_id"), "model_id": meta.get("model_id"), "start": meta.get("start"),
               "end": meta.get("end")},
         started=events[0].get("time") if events else None, ended=events[-1].get("time") if events else None)

    # Sessions, in the order they started; each event with an agent belongs to that agent's open session.
    sessions, open_by_agent, counts, owner = {}, {}, {}, {}
    for event in events:
        agent = event.get("agent")
        if event.get("type") == "session_started":
            key = (event["round"], agent, event["phase"])
            counts[key] = counts.get(key, 0) + 1
            label = event.get("session") or f"{event['round']:02}-{agent}-{event['phase']}-{counts[key]}"
            sessions[label] = {"label": label, "agent": agent, "phase": event["phase"], "round": event["round"],
                               "started": event["time"], "start_seq": event["seq"], "end": None}
            open_by_agent[agent] = label
        if agent is not None and agent in open_by_agent:
            owner[event["seq"]] = open_by_agent[agent]
        if event.get("type") == "session_ended" and agent in open_by_agent:
            sessions[open_by_agent.pop(agent)]["end"] = event

    steps_of = {}
    for label, info in sessions.items():
        root = trial / "sessions" / label
        times = {number: value.get("time") for number, value in read_jsonl(root / "line-times.jsonl")}
        steps = parse_transcript(root / "transcript.jsonl", times) if (root / "transcript.jsonl").exists() else []
        steps_of[label] = steps
        ended = info["end"] or {}
        agent = info["agent"]
        model = meta.get("lead_model") if agent == "lead" else (meta.get("seat_models") or {}).get(
            agent, meta.get("researcher_model"))
        files = {name: {"path": f"sessions/{label}/{name}", "sha256": file_sha256(root / name)}
                 for name in ("prompt.txt", "brief.json", "transcript.jsonl", "line-times.jsonl", "rollout.jsonl",
                              "token-usage.jsonl") if (root / name).exists()}
        emit("session", session=label, agent=agent, role=role_of(agent, info["phase"]), phase=info["phase"],
             round=info["round"], model=model, started=info["started"], ended=ended.get("time"),
             status=ended.get("status", "no_end_recorded"), tokens=ended.get("tokens"), cost_usd=ended.get("cost_usd"),
             input={"prompt": (root / "prompt.txt").read_text() if (root / "prompt.txt").exists() else None,
                    "brief": json.loads((root / "brief.json").read_text()) if (root / "brief.json").exists() else None},
             files=files, steps=len(steps))
        for step in steps:
            emit("step", session=label, agent=agent, role=role_of(agent, info["phase"]), round=info["round"], **step)

    def step_at(label, time):
        """The step whose tool call made a harness event: the first call whose result came back at or
        after the event (the call was running when the broker logged it)."""
        if label in foreground_sessions and time:
            when = int(datetime.fromisoformat(time).timestamp() * 1000)
            windows = [(step["step"], call) for step in steps_of[label] for call in step.get("tool_calls", [])
                       if "started_at_ms" in call]
            if windows:
                matches = [i for i, c in windows if c["started_at_ms"] <= when <= c["completed_at_ms"]]
                return matches[0] if len(matches) == 1 else None
        for step in steps_of.get(label, []):
            for call in step.get("tool_calls") or []:
                returned = (call.get("result") or {}).get("time")
                if returned and time and returned >= time:
                    return step["step"]
        return None

    foreground_sessions = {label for label, steps in steps_of.items() for step in steps
                           for call in step.get("tool_calls", []) if call["name"] == fg.NAME}
    # Control decisions and messages.
    library, queues, workers = [], {}, sorted({s["agent"] for s in sessions.values() if s["phase"] == "research"})
    for event in events:
        kind, seq = event.get("type"), event["seq"]
        label = owner.get(seq)
        if kind == "round_closed":
            library.extend(entry["id"] for entry in event.get("factors", []) if entry["id"] not in library)
        if kind == "review_queue":
            queues[event["round"]] = event.get("factor_ids")
        if kind in DECISIONS or kind == "handover":
            payload = {key: value for key, value in event.items() if key not in {"seq", "time", "type"}}
            if kind in {"assign", "cards_assigned", "directions_assigned"}:
                options = {"workers": workers}
            elif kind in {"nominate", "select", "lead_pick", "final_set"}:
                options = {"library_ids": list(library)}
            elif kind == "review":
                options = {"review_queue": queues.get(event.get("round"))}
            else:
                options = None
            decider = event.get("agent") if label else "harness"
            decision = HANDOVERS[event["kind"]] if kind == "handover" else DECISIONS[kind]
            emit("decision", seq=seq, time=event["time"], decision=decision, event=kind, decider=decider,
                 round=event.get("round"), payload=payload, options=options,
                 inputs={"session": label, "step": step_at(label, event["time"])} if label else None)
        if kind == "post":
            emit("message", seq=seq, time=event["time"], channel="board", sender=event.get("agent"),
                 receiver="team", round=event.get("round"), delivered_round=(event.get("round") or 0) + 1,
                 kind_of_post=event.get("kind"), content=event.get("text"), session=label)
        elif kind == "assign":
            for agent, direction in (event.get("assignments") or {}).items():
                emit("message", seq=seq, time=event["time"], channel="assignment", sender=event.get("agent", "harness"),
                     receiver=agent, round=event.get("round"), delivered_round=event.get("round"), content=direction,
                     session=label)
        elif kind == "cards_assigned":
            cards = {card.get("id"): card for card in event.get("cards") or [] if isinstance(card, dict)}
            for agent, keys in (event.get("assignment") or {}).items():
                emit("message", seq=seq, time=event["time"], channel="cards", sender="lead", receiver=agent,
                     round=event.get("round"), delivered_round=event.get("round"),
                     content=[cards.get(key, key) for key in keys], session=None)
        elif kind == "review":
            emit("message", seq=seq, time=event["time"], channel="review", sender=event.get("agent", "reviewer"),
                 receiver="team", round=event.get("round"), delivered_round=(event.get("round") or 0) + 1,
                 content=event.get("reviews"), session=label)

    # Validation outcome of every submission, joined back to the session and step that made it.
    scored = {event.get("job"): event for event in events if event.get("type") == "submission_scored"}
    ledgered = {(rec["id"], rec["agent"], rec["round"]): rec for event in events
                if event.get("type") == "ledger_records" for rec in event.get("records", [])}
    final = next((event.get("factor_ids") for event in reversed(events) if event.get("type") == "final_set"), None) or []
    seen, submit_count, used = set(), {}, {}
    for event in events:
        if event.get("type") != "submit":
            continue
        key, label = event["factor_id"], owner.get(event["seq"])
        ordinal = submit_count.get(label, 0)
        submit_count[label] = ordinal + 1
        if label in foreground_sessions:
            # A single foreground script can submit several distinct factors.
            source_step = step_at(label, event.get("time"))
        else:
            made = submit_steps(steps_of.get(label, []))
            source_step = submit_step(made, used.setdefault(label, set()), key, ordinal)
        outcome = scored.get(event.get("job")) or {}
        ledger = ledgered.get((key, event.get("agent"), event.get("round"))) or {}
        reasons = [reason for reason, hit in (
            ("near_copy_gate", ledger.get("status") == "refused_near_copy"),
            ("same_round_duplicate", "same_round_duplicate_of" in ledger),
            ("identical_to_earlier_submission", key in seen)) if hit]
        seen.add(key)
        emit("signal", seq=event["seq"], time=event["time"], factor_id=key, name=event.get("name"),
             agent=event.get("agent"), round=event.get("round"), session=label,
             step=source_step,
             validation={"status": outcome.get("status", "not_closed"), "score": outcome.get("score"),
                         "reason": outcome.get("reason"), "verdict": ledger.get("verdict")},
             duplicate=bool(reasons), duplicate_reasons=reasons,
             accepted=outcome.get("status") == "scored", in_final_set=key in final)

    finished = next((event for event in reversed(events) if event.get("type") == "trial_finished"), {})
    built = next((event for event in reversed(events) if event.get("type") == "selection_built"), {})
    emit("run_outcome", status=status, final_set=final, spent_usd=finished.get("spent_usd"),
         selection={key: value for key, value in built.items() if key not in {"seq", "type"}} or None,
         ledger={key: finished.get(key) for key in ("evaluate_calls", "submissions", "distinct_factors",
                                                    "attempts", "quick_checks") if key in finished},
         holdout="joined separately after sealing; see trajectory.holdout.jsonl")

    for number, record in enumerate(records, start=1):
        record["seq_in_file"] = number
    atomic_bytes(trial / FILE, b"".join(dumps(record) + b"\n" for record in records))
    return trial / FILE


# ---------------------------------------------------------------- holdout join

def join(trial, scores, *, rehearsal=False):
    """Append a run's sealed holdout score, and each of its factors' scores, to trajectory.holdout.jsonl.

    `scores` is the file qr-score published (score/score_oos.py). The run must have finished and its
    trajectory must exist; a rehearsal score is refused unless `rehearsal` is set, and each published
    score joins once. This only reads a score that the sealed release has already published."""
    trial, scores = Path(trial).resolve(), Path(scores)
    path = trial / FILE
    if not path.exists():
        raise ValueError("Build the trajectory first (qr-trajectory build)")
    header = json.loads(path.open("rb").readline())
    if header.get("status") != "finished":
        raise ValueError(f"The run did not finish ({header.get('status')}); there is no sealed score to join")
    published = json.loads(scores.read_text())
    if published.get("rehearsal") and not rehearsal:
        raise ValueError("This is a rehearsal score; pass --rehearsal to join it, marked as such")
    run = (published.get("runs") or {}).get(trial.name)
    if run is None:
        raise ValueError(f"The score file has no run named {trial.name}")
    sha = published.get("manifest_sha256")
    target = trial / HOLDOUT_FILE
    if target.exists() and any(value.get("manifest_sha256") == sha for _, value in read_jsonl(target)):
        raise ValueError("This published score is already joined")
    signals = {}
    for _, record in read_jsonl(path):
        if record.get("kind") == "signal":
            signals.setdefault(record["factor_id"], []).append(record["seq_in_file"])
    base = {"run": trial.name, "manifest_sha256": sha, "rehearsal": bool(published.get("rehearsal")),
            "scores_file_sha256": file_sha256(scores), "joined_at": datetime.now(timezone.utc).isoformat()}

    def summary(score):
        return None if score is None else {key: value for key, value in score.items() if key != "daily"}
    lines = [{"kind": "holdout_run", **base, "final_set": run.get("final_set"), "score": summary(run.get("score")),
              "pool_score": summary(run.get("pool_score"))}]
    factors = published.get("factors") or {}
    for key in sorted(signals):
        if key in factors:
            lines.append({"kind": "holdout_signal", **base, "factor_id": key, "signal_records": signals[key],
                          "score": summary(factors[key])})
    with target.open("ab") as stream:
        stream.write(b"".join(dumps(line) + b"\n" for line in lines))
    return target


def load(trial):
    """Every trajectory record of a run: the build, then any holdout records joined after sealing."""
    trial = Path(trial)
    for name in (FILE, HOLDOUT_FILE):
        for _, record in read_jsonl(trial / name):
            yield record


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qr-trajectory")
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build", help="(Re)build trajectory.jsonl for finished, failed or killed trials")
    make.add_argument("trials", nargs="+", type=Path)
    attach = commands.add_parser("join", help="Append a published sealed score to trajectory.holdout.jsonl")
    attach.add_argument("trial", type=Path)
    attach.add_argument("--scores", required=True, type=Path)
    attach.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            for trial in args.trials:
                print(build(trial))
        else:
            print(join(args.trial, args.scores, rehearsal=args.rehearsal))
        return 0
    except (KeyError, ValueError, OSError) as exc:
        print(f"qr trajectory: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
