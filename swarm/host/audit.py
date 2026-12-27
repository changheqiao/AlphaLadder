"""Replay the swarm's creation, messages and shared budget from development receipts.

An invitation is not a management relationship. A message returned in a brief or
tool response does not establish that the recipient acted on it. Keep these edges
separate and leave free text in the original event log, indexed here by sequence.
"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from orchestrator.events import read_events
from orchestrator.org.rules import Rules
from orchestrator.org.template import from_dict
from orchestrator.scheduler import CONTINUE_MIN_TOKENS, GOOD_STATUSES
from orchestrator.token_sweep import reserve
from qrbase.artifacts import write_json


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Invalid receipt: {path.name}")
    return json.loads(path.read_bytes())


def natural(n):
    return type(n) is int and n >= 0


class Replay:
    def __init__(self, trial, meta):
        self.trial = trial
        org = meta["org"]
        rules = Rules(from_dict(org["template"]))
        self.seats = set(org["seats"])
        self.cap = org["team_token_budget"]
        self.reserve = math.ceil(reserve(meta["cached_input_weight"]))
        self.simulated = "Scripted" in meta["adapter"] or meta["adapter"] == "FakeAdapter"
        require(meta["division"] == "open" and meta["rounds"] == 2 and org["binding"] == "hard"
                and rules.template.name == "swarm" and self.seats == set(rules.workers)
                and not rules.managers and not rules.gate_seats and not rules.stages
                and rules.template.rights["accept"] == rules.template.rights["select"] == "program"
                and len({s.role for s in rules.seats.values()}) == 1
                and all(not s.groups for s in rules.seats.values())
                and len(self.seats) == meta["n"] and "r01" in self.seats
                and natural(self.cap) and self.cap > 0, "Expected equal, unassigned Swarm seats")
        self.number = self.spent = self.peak_reserved = self.peak_active = 0
        self.open = self.closed = False
        self.limit = None
        self.offered = set()
        self.pending, self.done, self.depth = {}, {}, {}
        self.labels, self.grants = set(), set()
        self.sessions, self.spawns = [], []
        self.messages, self.submits, self.scores = {}, {}, {}
        self.parents, self.invitations = {}, {}
        self.by_round, self.by_agent = defaultdict(Counter), defaultdict(Counter)

    def count(self, e, **metrics):
        self.by_round[str(e["round"])].update(metrics)
        self.by_agent[e["agent"]].update(metrics)

    def actor(self, e):
        grant = self.pending.get(e["agent"])
        require(self.open and e["round"] == self.number and grant and "session" in grant
                and "end_seq" not in grant and e.get("session", grant["session"]) == grant["session"],
                "Action outside an active Swarm session")
        return grant

    def grant(self, e):
        a, key = e["agent"], e["grant_id"]
        hard, target = e["hard"], e["target"]
        require(self.open and self.limit is not None and e["round"] == self.number
                and a in self.depth and a not in self.pending
                and natural(key) and key not in self.grants, "Duplicate or unspawned Swarm grant")
        require(natural(hard) and natural(target) and CONTINUE_MIN_TOKENS <= target <= self.quantum
                and e["reserve"] == self.reserve
                and hard == target + self.reserve, "Invalid work target or response reserve")
        self.grants.add(key)
        self.offered.add(a)
        self.pending[a] = dict(grant_id=key, agent=a, round=self.number, grant_seq=e["seq"],
                               hard=hard, target=target)
        reserved = sum(g["hard"] for g in self.pending.values())
        protected = (len(self.seats) - len(self.offered)) * (self.reserve + CONTINUE_MIN_TOKENS)
        require(self.spent + reserved + protected <= self.limit <= self.cap
                and e["unreserved"] == self.cap - self.spent - reserved, "Swarm overcommitted the shared budget")
        self.peak_reserved = max(self.peak_reserved, reserved)

    def session(self, e):
        a, label = e["agent"], e["session"]
        require(e["phase"] == "research", "Unexpected Swarm session phase")
        if e["type"] == "session_started":
            grant = self.pending.get(a)
            require(grant and "session" not in grant and label not in self.labels and isinstance(label, str)
                    and label not in ("", ".", "..") and Path(label).name == label
                    and e["round"] == self.number and e["token_budget"] == grant["target"],
                    "Unfunded, duplicate or mismatched Swarm session")
            folder = self.trial / "sessions" / label
            prompt = folder / "prompt.txt"
            require(not folder.parent.is_symlink() and not folder.is_symlink() and prompt.is_file()
                    and not prompt.is_symlink(), "Invalid Swarm session path")
            brief = read(folder / "brief.json")
            view = brief["swarm"]
            require(json.loads(prompt.read_text().rsplit("\n\n", 1)[-1]) == brief
                    and view["agent"] == a and view["parent"] == self.parents.get(a)
                    and view["invitation"] == self.invitations.get(a)
                    and brief.get("direction") is None and brief["session_token_budget"] == grant["target"],
                    "Swarm invitation, direction or brief differs")
            self.labels.add(label)
            grant.update(session=label, start_seq=e["seq"])
            active = sum("session" in g and "end_seq" not in g for g in self.pending.values())
            self.peak_active = max(self.peak_active, active)
        else:
            grant = self.actor(e)
            tokens = e["tokens"]
            raw = tokens.get("total_tokens", 0)
            cost = tokens.get("charged_tokens", raw if self.simulated else None)
            require(natural(raw) and natural(cost) and cost <= raw and cost <= grant["hard"]
                    and (self.simulated or cost > 0), "Invalid Swarm session charge")
            grant.update(raw_tokens=raw, charged_tokens=cost, end_seq=e["seq"], status=e["status"])
            self.count(e, sessions=1, raw_tokens=raw, charged_tokens=cost)

    def settle(self, e):
        grant = self.pending.pop(e["agent"], None)
        require(grant and "end_seq" in grant and e["round"] == grant["round"]
                and natural(e["grant_id"]) and e["grant_id"] == grant["grant_id"]
                and natural(e["charged"]) and e["charged"] == grant["charged_tokens"]
                and e["returned"] == grant["hard"] - e["charged"], "Unmatched Swarm settlement")
        self.spent += grant["charged_tokens"]
        require(e["unreserved"] == self.cap - self.spent - sum(g["hard"] for g in self.pending.values()),
                "Incorrect Swarm settlement balance")
        grant.update(returned=e["returned"], settle_seq=e["seq"])
        self.sessions.append(grant)

    def collaboration(self, e):
        self.actor(e)
        a, kind = e["agent"], e["type"]
        if kind == "swarm_spawn":
            child = e["child"]
            require(child in self.seats and child not in self.depth
                    and isinstance(e["invitation"], str) and e["invitation"].strip(),
                    "Duplicate or unknown Swarm child")
            self.depth[child] = self.depth[a] + 1
            self.parents[child] = a
            self.invitations[child] = e["invitation"]
            self.spawns.append(dict(parent=a, child=child, depth=self.depth[child], seq=e["seq"],
                                    round=e["round"], invitation_chars=len(e["invitation"])))
            self.count(e, spawned=1)
        elif kind == "swarm_message":
            key, dest, broadcast = e["message_id"], e["recipients"], e["broadcast"]
            require(natural(key) and key == len(self.messages) + 1 and isinstance(dest, list) and dest
                    and len(set(dest)) == len(dest) and set(dest) <= self.depth.keys() - {a}
                    and isinstance(broadcast, bool) and (set(dest) == self.depth.keys() - {a}
                                                         if broadcast else len(dest) == 1)
                    and isinstance(e["text"], str) and e["text"].strip(), "Invalid Swarm message")
            self.messages[key] = dict(message_id=key, sender=a, recipients=dest, broadcast=broadcast,
                                      seq=e["seq"], round=e["round"], chars=len(e["text"]), returned_at={})
            self.count(e, sent=1, broadcasts=int(broadcast), addressed=len(dest))
        elif kind == "swarm_read":
            keys = e["message_ids"]
            require(isinstance(keys, list) and keys, "Invalid Swarm read")
            for key in keys:
                msg = self.messages.get(key)
                require(natural(key) and msg and a in msg["recipients"] and a not in msg["returned_at"],
                        "Missing, misdirected or repeated Swarm delivery")
                msg["returned_at"][a] = e["seq"]
            self.count(e, received=len(keys))
        else:
            self.count(e, rests=1)

    def observe(self, e):
        kind, a, n = e["type"], e.get("agent"), e.get("round")
        if kind == "swarm_start":
            require(not self.depth and n == 1 and a == "r01" and e["capacity"] == len(self.seats)
                    and e["team_cap"] == self.cap, "Invalid Swarm root or budget")
            self.depth[a] = 0
        elif kind == "round_opened":
            require(not self.open and n == self.number + 1 <= 2, "Invalid Swarm round opening")
            self.number, self.open = n, True
        elif kind == "swarm_window":
            self.quantum = self.cap // (2 * len(self.seats))
            require(self.open and n == self.number and self.limit is None and self.depth
                    and e["opening"] == self.spent and e["quantum"] == self.quantum
                    and e["limit"] == self.spent + (self.cap - self.spent) // (3 - n),
                    "Incorrect Swarm budget window")
            self.limit = e["limit"]
            self.offered.clear()
        elif kind == "round_closed":
            require(self.open and self.number == n and not self.pending
                    and self.limit is not None, "Incomplete Swarm round")
            self.open = False
            self.limit = None
        elif kind == "swarm_grant":
            self.grant(e)
        elif kind in ("session_started", "session_ended"):
            self.session(e)
        elif kind == "swarm_settle":
            self.settle(e)
        elif kind in ("swarm_spawn", "swarm_message", "swarm_read", "swarm_rest"):
            self.collaboration(e)
        elif kind in ("job_queued", "read", "post", "nominate", "submit", "evaluate", "quick"):
            self.actor(e)
            self.count(e, **{kind: 1})
            if kind == "submit":
                require(e["job"] not in self.submits, "Duplicate submission receipt")
                self.submits[e["job"]] = e
        elif kind == "submission_scored":
            sub = self.submits.get(e["job"])
            require(sub and e["job"] not in self.scores and e["status"] in ("refused", "scored")
                    and all(e[k] == sub[k] for k in ("factor_id", "agent", "round")), "Submission mismatch")
            self.scores[e["job"]] = e["status"]
            self.count(e, **{e["status"]: 1})
        elif kind == "swarm_close":
            require(not self.closed and n == self.number == 2 and not self.open and not self.pending
                    and e["charged"] == self.spent and e["remaining"] == self.cap - self.spent,
                    "Incorrect Swarm closure or remaining budget")
            self.closed = True
        elif kind == "agent_done":
            require(self.closed and a not in self.done and a in self.seats, "Unexpected seat closure")
            self.done[a] = e
        elif kind in ("directions", "gate_vote", "gate_queue", "gate_result", "org_phase", "allocation", "handover"):
            raise ValueError("Unexpected imposed Swarm role or decision")

    def reconcile(self, ledger, summary):
        require(self.closed and self.depth and self.seats == set(ledger) == set(self.done)
                and summary["agents"] == ledger, "Missing Swarm roster or closure")
        raw, allocated = 0, 0
        for a, row in ledger.items():
            end, tokens, counts = self.done[a], row["tokens"], self.by_agent[a]
            charges = [sum(s["charged_tokens"] for s in self.sessions if s["agent"] == a and s["round"] == n)
                       for n in (1, 2)]
            require((row["status"] in GOOD_STATUSES if counts["sessions"] else row["status"] == "idle")
                    and row["status"] == end["status"] and charges == row["round_charged_tokens"]
                    and charges == end["round_charged_tokens"]
                    and tokens["sessions"] == end["sessions"] == counts["sessions"]
                    and tokens.get("total_tokens", 0) == end["total_tokens"] == counts["raw_tokens"]
                    and tokens.get("charged_tokens", 0) == end["charged_tokens"] == counts["charged_tokens"]
                    and end["token_budget"] - counts["charged_tokens"] == row["unspent_charged_tokens"] >= 0,
                    "Swarm seat ledger mismatch")
            raw += counts["raw_tokens"]
            allocated += end["token_budget"]
        require(raw == summary["total_tokens"] and self.spent == summary["charged_tokens"] and allocated == self.cap,
                "Swarm team ledger mismatch")
        return raw

    def selected(self, summary):
        # Count each selection once, at the first successful submission in event order.
        owners = {}
        require(self.scores.keys() == self.submits.keys(), "Missing submission scores")
        for job, sub in self.submits.items():
            if self.scores[job] == "scored":
                owners.setdefault(sub["factor_id"], sub)
        choice, ids = summary["selection"], summary["final_set"]
        pool = choice["team_pool"]
        require(choice["rule"] == "team_union" and pool["accepted"] == len(owners)
                and ids and len(ids) == len(set(ids)) and set(ids) <= set(pool["factor_ids"]) <= owners.keys(),
                "Invalid Swarm team selection")
        for fid in ids:
            self.count(owners[fid], selected=1)
        return [dict(factor_id=k, agent=owners[k]["agent"], round=owners[k]["round"],
                     submit_seq=owners[k]["seq"]) for k in ids]


def report(trial, out):
    """Replay one completed trial. Return a diagnostic when the requested team never assembled."""
    trial, out = Path(trial), Path(out)
    path = trial / "events.jsonl"
    require(path.is_file() and not path.is_symlink() and out.resolve() != trial.resolve(), "Invalid replay path")
    meta, summary = read(trial / "trial.json"), read(trial / "summary.json")
    replay = Replay(trial, meta)
    started = finished = False
    for e in read_events(path):
        if e["type"] == "watchdog_started" and e["seq"] == 1:
            continue
        if e["type"] == "trial_started":
            require(not started and all(e[k] == summary[k] == v for k, v in meta.items()), "Trial identity mismatch")
            started = True
            continue
        require(started and not finished and e["type"] != "trial_failed", "Event outside successful Swarm trial")
        if e["type"] == "trial_finished":
            finished = True
        else:
            replay.observe(e)
    require(finished, "Unfinished Swarm trial")
    raw = replay.reconcile(read(trial / "agent_ledger.json"), summary)
    selected = replay.selected(summary)
    absent = sorted(replay.seats - replay.depth.keys())
    idle = sorted(a for a in replay.seats if not replay.by_agent[a]["sessions"])
    verified = not absent and not idle
    messages = list(replay.messages.values())
    direct = {(m["sender"], m["recipients"][0]) for m in messages if not m["broadcast"]}
    result = dict(status="verified" if verified else "incomplete", verified=verified, template="swarm",
                  simulated=replay.simulated, capacity=len(replay.seats), root="r01", rounds=replay.number,
                  sessions=len(replay.sessions), raw_tokens=raw, charged_tokens=replay.spent,
                  team_token_budget=replay.cap, remaining=replay.cap - replay.spent,
                  peak_reserved=replay.peak_reserved, peak_active=replay.peak_active,
                  missing_spawn=absent, missing_sessions=idle, spawned=len(replay.spawns),
                  spawners=len(set(replay.parents.values())), max_depth=max(replay.depth.values()),
                  messages=len(messages), direct_edges=len(direct),
                  non_parent_direct_edges=sum(replay.parents.get(a) != b and replay.parents.get(b) != a
                                              for a, b in direct),
                  broadcasts=sum(m["broadcast"] for m in messages),
                  addressed=sum(len(m["recipients"]) for m in messages),
                  returned=sum(len(m["returned_at"]) for m in messages),
                  by_agent=dict(replay.by_agent), by_round=dict(replay.by_round), selected=selected)
    write_json(out / "sessions.json", replay.sessions)
    write_json(out / "network.json", dict(spawns=replay.spawns, messages=messages))
    write_json(out / "summary.json", result)
    return result
