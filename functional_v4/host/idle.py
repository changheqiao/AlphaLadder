"""Write explicit idle counters and prove any validation vacancy from the original receipts.

Only V4 opts in. The shared reviewer and historical ledgers are left intact.
"""
import csv
import json

from orchestrator.events import read_events
from orchestrator.org.review import review_cell as native_review
from orchestrator.scheduler import GOOD_STATUSES
from qrbase.artifacts import json_bytes


SEAT_WARNING = "seat missing or overdrawn"
ZERO = dict(sessions=0, charged_tokens=0, total_tokens=0)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


class IdleLedgerMixin:
    """The rolling scheduler declares idle seats after all work has settled."""

    def _finish_token_team(self, broker, state, direction_keys, idle=()):
        # Do not manufacture counters for a failed or incompletely metered session.
        state = state.copy()
        for agent in idle:
            row = state[agent]
            if (row["last"] is None and row["error"] is None and row["sessions"] == 0
                    and not row["totals"] and not row["cost"] and not any(row["round_charged"])
                    and self._budget(agent) == 0):
                state[agent] = dict(row, totals=dict(total_tokens=0, charged_tokens=0))
        return super()._finish_token_team(broker, state, direction_keys, idle=idle)


def _round(events, judges, idle):
    """Prove that the seat could not have received work, including a second look."""
    def one(kind, stage=None):
        found = [e for e in events if e["type"] == kind and (stage is None or e.get("stage") == stage)]
        _require(len(found) == 1, f"missing or repeated {stage or ''} {kind}")
        return found[0]

    scored = one("org_step_closed", "code")
    route = one("v4_review_queue")
    step = one("org_step", "validation")
    closed = one("org_step_closed", "validation")
    queue, result = one("gate_queue"), one("gate_result")
    budgets = one("round_budgets")
    _require(scored["seq"] < route["seq"] < step["seq"] < closed["seq"] < queue["seq"] < result["seq"],
             "validation stages out of order")
    candidates = route["reconsider"] + route["passed"]
    classified = candidates + route["excluded"]
    _require(not route["missing"] and not route["deferred"] and len(classified) == len(set(classified))
             and sorted(classified) == sorted(scored["scored"]), "unaccounted test results")
    boxes = step["inbox"]
    _require(set(boxes) == set(judges) and step["returned"] == {a: [] for a in judges}
             and not step["beyond_cap"] and not queue["beyond_cap"] and not queue["sent_past_the_gate"]
             and all(not boxes[a] for a in idle), "work assigned, skipped or lost")
    # The broker deals the joint queue in turn, starting at the first seat each round.
    _require(boxes == {a: candidates[i::len(judges)] for i, a in enumerate(judges)}
             and sorted(queue["factor_ids"]) == sorted(candidates)
             and queue.get("judges", {}) == {k: [a] for a in judges for k in boxes[a]},
             "inconsistent validator assignments")
    # Even a completely empty stage receives an explicit empty grant and settlement.
    transfers = [e for e in events if e["type"] in ("rolling_grant", "rolling_settle")
                 and e.get("stage") == "validation"]
    _require(transfers and len(transfers) % 2 == 0, "missing validation transfer")
    active = {a: len(box) for a, box in boxes.items() if box}
    granted, charged = dict.fromkeys(judges, 0), dict.fromkeys(judges, 0)
    for i in range(0, len(transfers), 2):
        start, end = transfers[i:i+2]
        _require(start["type"] == "rolling_grant" and end["type"] == "rolling_settle"
                 and step["seq"] < start["seq"] < end["seq"] < closed["seq"]
                 and start["inbox"] == active and start["grants"].keys() == end["charged"].keys()
                 == end["returned"].keys() and start["grants"].keys() <= active.keys()
                 and (i or start["grants"].keys() == active.keys()), "invalid validation grant")
        for a, amount in start["grants"].items():
            cost = end["charged"][a]
            _require(0 <= cost <= amount and end["returned"][a] == amount - cost, "bad validation settlement")
            granted[a] += amount
            charged[a] += cost
    _require(all(granted[a] == budgets["targets"].get(a) and charged[a] == budgets["charged"].get(a) for a in judges),
             "inconsistent validator budget")

    # A missing ballot for an active peer can never be excused by the empty seat.
    votes = {}
    for e in events:
        if e["type"] != "gate_vote":
            continue
        a = e["agent"]
        _require(step["seq"] < e["seq"] < closed["seq"] and a in boxes and e["votes"]
                 and e["votes"].keys() == e["reasons"].keys() and e["votes"].keys() <= set(boxes[a])
                 and all(v in ("approve", "reject") for v in e["votes"].values())
                 and all(isinstance(r, str) and r.strip() for r in e["reasons"].values()), "invalid vote")
        votes.update(e["votes"])  # the broker permits an explicit revision by the same judge
    _require(set(votes) == set(candidates) and not result["never_reviewed"] and not result["sent_past_the_gate"]
             and sorted(result["approved"]) == sorted(k for k, v in votes.items() if v == "approve")
             and sorted(result["rejected"]) == sorted(k for k, v in votes.items() if v == "reject")
             and result["results"] == {
                 k: dict(result="approved" if v == "approve" else "rejected", reviewed=True,
                         approvals=int(v == "approve"), rejections=int(v == "reject")) for k, v in votes.items()
             }, "incomplete validation")


def _prove(directory, plan, ledger, idle):
    trial = json.loads((directory / "summary.json").read_bytes())
    config = plan["templates"]["functional"]
    roster = trial["org"]["seats"]
    judges = sorted(a for a, seat in roster.items() if seat["role"] == "validation")
    _require(trial["org"]["binding"] == "hard" and trial["org"]["budget_policy"] == "rolling"
             and set(ledger) == set(roster) == set(config["seat_token_budgets"])
             and json_bytes(trial["agents"]) == json_bytes(ledger)
             and len(judges) == 2 and set(idle) < set(judges), "ineligible roster or role")
    for a, row in ledger.items():
        _require(row["role"] == roster[a]["role"] and row["unspent_charged_tokens"] == 0
                 and (a in idle or (row["status"] in GOOD_STATUSES and row["tokens"]["sessions"] > 0)),
                 f"missing, failed or overdrawn seat {a}")

    rounds = plan["rounds"]  # caller supplies actual rounds and the roster's settled budget
    events = list(read_events(directory / "events.jsonl"))
    _require(rounds >= 2 and [e["round"] for e in events if e["type"] == "gate_result"] == list(range(1, rounds + 1)),
             "missing round")
    with (directory / "behavior/seats.csv").open(newline="") as stream:
        seats = list(csv.DictReader(stream))
    for a in idle:
        row = ledger[a]
        _require(json_bytes(row["tokens"]) == json_bytes(ZERO) and not row["factor_ids"]
                 and row["round_charged_tokens"] == [0] * rounds and row["accepted_factors"] == 0
                 and row["estimated_usd"] == 0, f"inconsistent idle ledger {a}")
        activity = [e for e in events if e.get("agent") == a]
        _require(len(activity) == 1 and activity[0]["type"] == "agent_done" and activity[0]["status"] == "idle"
                 and activity[0]["round_charged_tokens"] == [0] * rounds
                 and all(activity[0][k] == 0 for k in (*ZERO, "token_budget"))
                 and not any((directory / "sessions").glob(f"*-{a}-*")), f"activity on idle seat {a}")
        rows = [r for r in seats if r["agent"] == a]
        _require(len(rows) == 1 and rows[0]["role"] == "validation" and rows[0]["status"] == "idle"
                 and all(rows[0][k] == "0" for k in ("sessions", "requests", "raw_tokens", "charged_tokens",
                                                       "votes", "final_budget", "unspent")), "idle behavior mismatch")
    for e in events:
        if e["type"] in ("rolling_grant", "rolling_settle"):
            _require(not any(set(e.get(k, {})) & set(idle) for k in ("grants", "inbox", "charged", "returned"))
                     and not e.get("overrun"), "unexpected grant or overdraw")
    for number in range(1, rounds + 1):
        _round([e for e in events if e.get("round") == number], judges, idle)


def review_cell(directory, plan, delta, notes, *, final, digest):
    """Apply only the V4 idle exception. Keep every other native alert and the original finding."""
    ledger = json.loads((directory / "agent_ledger.json").read_bytes())
    for a, row in ledger.items():
        _require(all(type(row["tokens"].get(k)) is int and row["tokens"][k] >= 0 for k in ZERO),
                 f"missing or invalid token counters for {a}")
    native = native_review(directory, plan, delta, notes, final=final, digest=digest)
    report = dict(native, native_attention=list(native["attention"]), idle_seats=[])
    idle = sorted(a for a, row in ledger.items() if row["status"] == "idle")
    if idle:
        _require(native["attention"].count(SEAT_WARNING) == 1, "unexpected native idle verdict")
        _prove(directory, plan, ledger, idle)
        attention = [reason for reason in native["attention"] if reason != SEAT_WARNING]
        report.update(idle_seats=idle, attention=attention, checks_passed=not attention)
    return report
