"""Receipt-only postflight for the paid, rolling Functional V3 cell."""
from collections import Counter
from contextlib import nullcontext
import csv
import json
from pathlib import Path

from orchestrator import trajectory
from orchestrator.events import read_events
from orchestrator.org.review import review_cell
from orchestrator.token_sweep import session_spend
from qrbase.artifacts import write_json


CELL = "functional-hard-s1605851573"
CAP = 12_000_000


def _load(path):
    return json.loads(path.read_bytes())


def _dispatch(directory, seats, spend, behavior):
    """Match sessions by identity. Counts alone cannot detect duplicated handoffs."""
    started, ended, dispatched = {}, {}, set()
    counts, charges = Counter(), Counter()
    roles = {}
    closes, extensions = [], []
    for event in read_events(directory / "events.jsonl"):
        kind = event["type"]
        if kind == "rolling_close":
            closes.append((event["rounds"], event["remaining"], event["reason"]))
        elif kind == "rolling_extend":
            extensions.append(event["round"])
        if kind not in {"session_started", "session_ended", "context_dispatch"}:
            continue
        label = event["session"]
        identity = (event["agent"], event["phase"], event["round"])
        if kind == "session_started":
            if label in started:
                raise ValueError("duplicate session")
            started[label] = identity
        elif kind == "session_ended":
            if label in ended or started.get(label) != identity:
                raise ValueError("inconsistent session end")
            ended[label] = event["tokens"]["charged_tokens"]
        else:
            agent, phase, _ = identity
            seat_role = seats[agent]["role"]
            role = "support" if phase == "support" else seat_role
            if (label not in ended or label in dispatched or started.get(label) != identity
                    or (phase == "support" and seat_role != "code")
                    or role != event["role"] or min(event["brief_chars"], event["prompt_chars"]) <= 0):
                raise ValueError("invalid context_dispatch")
            dispatched.add(label)
            counts[agent] += 1
            charges[agent] += ended[label]
            roles.setdefault(role, Counter()).update(sessions=1, brief_chars=event["brief_chars"],
                                                     prompt_chars=event["prompt_chars"], charged_tokens=ended[label])
    metered = {p.parent.name for p in (directory / "sessions").glob("*/token-usage.jsonl")}
    if (not (set(started) == set(ended) == dispatched == metered) or len(dispatched) != spend["sessions"]
            or sum(ended.values()) != spend["charged_tokens"]):
        raise ValueError("incomplete context_dispatch or session metering")
    for agent, seat in seats.items():
        if counts[agent] != seat["tokens"]["sessions"] or charges[agent] != seat["tokens"]["charged_tokens"]:
            raise ValueError(f"context_dispatch billing mismatch for {agent}")
    played = behavior["rounds_played"]
    if (closes != [(played, behavior["team_pool_remaining"], behavior["stop_reason"])]
            or extensions != list(range(behavior["rounds_planned"] + 1, played + 1))):
        raise ValueError("rolling event reconciliation")
    return dict(sessions=len(dispatched), roles=roles)


def _audit(root, directory, report, attention):
    from functional_v3.host import source_sha

    def check(ok, reason):
        if not ok:
            attention.append(reason)

    plan, progress, ledger = (_load(root / name) for name in ("plan.json", "progress.json", "ledger.json"))
    with (root / "registry.csv").open(newline="") as stream:
        row, = csv.DictReader(stream)
    check(plan["order"] == [CELL] and progress["complete"] is True and progress["active"] is None
          and progress["completed"] == [CELL] and progress["stopped"] is None
          and progress["failed"] == {} and progress["notes"] == {}
          and progress["attempts"] == {CELL: [dict(trial=CELL, status="ok")]}
          and row["experiment"] == root.name and row["trial"] == CELL and row["template"] == "functional"
          and row["binding"] == "hard" and row["status"] == "ok", "incomplete or unclean sweep")
    check(plan["rehearsal"] is None and plan["provider"] == "codex" and plan["model"] == "gpt-6.2-sol"
          and plan["budget_policy"] == row["budget_policy"] == "rolling"
          and plan["roll_until_spent"] and plan["developer_tools"] and plan["shared_runtime"], "unexpected plan")
    trial, seats = (_load(directory / name) for name in ("summary.json", "agent_ledger.json"))
    behavior = _load(directory / "behavior/summary.json")
    played, pool = behavior["rounds_played"], behavior["team_pool_remaining"]
    spend = session_spend(root)
    charged, budget = spend["charged_tokens"], plan["templates"]["functional"]["team_token_budget"]
    # The common gate reconciles a fixed roster budget. Rolling returns released
    # tokens to a separate pool, so only budget - pool belongs to the roster.
    # Preserve every original receipt and check the full budget independently.
    config = {**plan["templates"]["functional"], "team_token_budget": budget - pool}
    roster = {**plan, "rounds": played, "templates": {"functional": config}}
    base = review_cell(directory, roster, spend, progress["notes"], final=True, digest=progress["manifest_sha256"])
    attention.extend(base.pop("attention"))
    report.update(base)
    report.update(unused_tokens=budget - charged, team_pool_remaining=pool, team_token_budget=budget,
                  rounds_planned=plan["rounds"], rounds_played=played, stop_reason=behavior["stop_reason"],
                  spend=spend, manifest_sha256=progress["manifest_sha256"], source_sha256=trial["code"]["source_sha256"])
    check(trial["code"]["source_sha256"] == source_sha(), "V3 source changed")
    check(ledger["prior_experiments"] == plan["prior_spend"] == dict(charged_tokens=0, raw_tokens=0, sessions=0)
          and ledger["this_experiment"] == spend and ledger["charged_tokens_total"] == charged
          and ledger["spend_cap"] == plan["spend_cap_charged_tokens"] == budget == CAP
          and 0 < charged <= budget and 0 <= pool == behavior["unspent"] == budget - charged
          and budget == behavior["team_token_budget"] == int(row["team_token_budget"]), "rolling budget or ledger")
    check(spend["raw_tokens"] == int(row["total_tokens"]) == sum(s["tokens"]["total_tokens"] for s in seats.values())
          and spend["sessions"] == sum(s["tokens"]["sessions"] for s in seats.values())
          and all(behavior["totals"][key] == value for key, value in spend.items()), "session totals")
    check(plan["rounds"] == behavior["rounds_planned"] == 2 <= played == int(row["actual_rounds"])
          and behavior["stop_reason"] in {"insufficient_for_full_round", "no_new_scored_factor", "session_limit"}
          and all(len(s["round_charged_tokens"]) == played
                  and sum(s["round_charged_tokens"]) == s["tokens"]["charged_tokens"] for s in seats.values()),
          "rolling rounds")
    report["context_dispatch"] = _dispatch(directory, seats, spend, behavior)


def review(root: Path) -> list[str]:
    """Write one redacted handoff. Missing receipts require review and never trigger a rerun."""
    from functional_v3.host import installed

    root = Path(root)
    directory = root / "trials" / CELL
    if not directory.is_dir() or directory.resolve().parent != (root.resolve() / "trials"):
        return ["missing or unexpected Functional V3 trial directory"]
    attention, report = [], dict(trial=CELL, simulated=False)
    try:
        # A later standalone review must use the same source tree as the launcher.
        with nullcontext() if "functional_v3" in trajectory.CODE_DIRS else installed():
            _audit(root, directory, report, attention)
    except Exception as exc:
        attention.append(f"cannot verify receipts ({type(exc).__name__}: {exc})"[:400])
    report.update(checks_passed=not attention, attention=attention)
    write_json(directory / "review.json", report)
    return attention
