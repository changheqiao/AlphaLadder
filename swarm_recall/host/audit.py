"""Check host recalls independently of the scheduler, on top of the original Swarm replay."""
from collections import Counter
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from orchestrator.events import read_events
from orchestrator.scheduler import CONTINUE_MIN_TOKENS, MAX_TOKEN_SESSIONS
from orchestrator.token_sweep import reserve
from qrbase.artifacts import json_bytes, write_json
from swarm.host.audit import read, report as swarm_report, require

from .team import INSTRUCTION


WORK = ("quick", "submit", "evaluate")


class RecallReplay:
    """Each interval ends at the next recall or round close. Activity indicates timing, not cause."""

    def __init__(self, trial, meta, sessions, selected):
        self.trial = trial
        self.sessions = {s["grant_id"]: s for s in sessions}
        self.selected = {s["submit_seq"]: s["factor_id"] for s in selected}
        self.seats = set(meta["org"]["seats"])
        self.cap = meta["org"]["team_token_budget"]
        self.reserve = math.ceil(reserve(meta["cached_input_weight"]))
        self.counts = Counter()
        self.running, self.resting, self.voluntary = set(), set(), set()
        self.number = self.spent = self.serial = 0
        self.wake = self.notice = self.current = None
        self.recalls = []

    def idle_cycles(self):
        if self.current is None or any(self.current["activity"][k] for k in WORK):
            return 0
        return self.current["idle_cycles"] + 1

    def eligible(self):
        return (self.number and not self.running and self.voluntary == self.seats
                and self.limit - self.spent >= CONTINUE_MIN_TOKENS + self.reserve
                and self.counts["r01"] < MAX_TOKEN_SESSIONS and self.idle_cycles() < 2)

    def recall(self, e):
        require(self.eligible(), "Ineligible Swarm recall")
        remaining = self.limit - self.spent
        self.cycle += 1
        self.notice = dict(agent="r01", grant_id=self.serial + 1, cycle=self.cycle, team_cap=self.cap,
                           settled=self.spent, team_remaining=self.cap - self.spent, window_remaining=remaining,
                           target=min(self.quantum, remaining - self.reserve), reserve=self.reserve,
                           resting=sorted(self.resting), idle_cycles=self.idle_cycles(), **self.work)
        fields = {k: v for k, v in e.items() if k not in ("round", "type", "time", "seq")}
        require(json_bytes(fields) == json_bytes(self.notice), "Incorrect Swarm recall snapshot")
        activity = dict(sessions=0, agents=[], root_direct=[], root_broadcasts=[], peer_wakes=[],
                        raw_tokens=0, charged_tokens=0, selected=[], **dict.fromkeys(WORK, 0))
        self.current = dict(seq=e["seq"], round=self.number, activity=activity, **self.notice)
        self.recalls.append(self.current)
        self.wake = "r01"

    def grant(self, e):
        a = e["agent"]
        self.serial += 1
        require(e["grant_id"] == self.serial and a not in self.resting and self.counts[a] < MAX_TOKEN_SESSIONS,
                "Invalid Swarm grant sequence or sleeping member")
        self.running.add(a)
        # The original replay checked this session label, path and the exact JSON in prompt.txt.
        session = self.sessions[self.serial]
        view = read(self.trial / "sessions" / session["session"] / "brief.json")["swarm"]
        if self.notice is not None:
            require(all(e[k] == self.notice[k] for k in ("agent", "grant_id", "target", "reserve"))
                    and json_bytes(view.get("recall")) == json_bytes(dict(self.notice, instruction=INSTRUCTION)),
                    "Swarm recall grant or delivered brief differs")
            self.current.update(grant_seq=e["seq"], session=session["session"])
            self.notice = None
        else:
            require("recall" not in view, "Unexpected Swarm recall in ordinary brief")
        if self.current:
            activity = self.current["activity"]
            if a not in activity["agents"]:
                activity["agents"].append(a)
            activity["sessions"] += 1
            for k in ("raw_tokens", "charged_tokens"):
                activity[k] += session[k]

    def message(self, e):
        if self.current and e["agent"] == "r01":
            key = "root_broadcasts" if e["broadcast"] else "root_direct"
            self.current["activity"][key].append(e["message_id"])
        if not e["broadcast"]:
            target, = e["recipients"]
            if target in self.resting and self.counts[target] < MAX_TOKEN_SESSIONS:
                self.wake = target
                if self.current:
                    self.current["activity"]["peer_wakes"].append(
                        dict(sender=e["agent"], recipient=target, message_id=e["message_id"]))

    def observe(self, e):
        kind, a = e["type"], e.get("agent")
        if self.wake is not None:
            require(kind == "swarm_wake" and a == self.wake, "Missing or misdirected Swarm wake")
        elif self.notice is not None:
            require(kind == "swarm_grant", "Missing Swarm recall grant")
        if kind == "swarm_window":
            self.number, self.limit, self.quantum = e["round"], e["limit"], e["quantum"]
            self.resting.clear()
            self.voluntary.clear()
            self.work = dict.fromkeys(WORK, 0)
            self.cycle = 0
        elif kind == "round_closed":
            require(not self.eligible(), "Swarm window closed with a recall due")
            self.number = 0
            self.current = None
        elif kind in WORK:
            self.work[kind] += 1
            if self.current:
                self.current["activity"][kind] += 1
                if e["seq"] in self.selected:
                    self.current["activity"]["selected"].append(self.selected[e["seq"]])
        elif kind.startswith("swarm_") and kind not in ("swarm_start", "swarm_close"):
            require(self.number and self.number == e["round"], "Swarm event outside recall window")
            if kind == "swarm_recall":
                self.recall(e)
            elif kind == "swarm_grant":
                self.grant(e)
            elif kind == "swarm_settle":
                self.running.remove(a)
                self.spent += e["charged"]
                self.counts[a] += 1
            elif kind == "swarm_rest":
                self.resting.add(a)
                self.voluntary.add(a)
            elif kind == "swarm_stop":
                require(a in self.seats and a not in self.running and self.counts[a]
                        and e["reason"] in ("session_limit", "no_new_evaluation"), "Invalid Swarm forced rest")
                self.resting.add(a)
            elif kind == "swarm_message":
                self.message(e)
            elif kind == "swarm_wake":
                require(self.wake == a and a in self.resting, "Unjustified Swarm wake")
                self.resting.remove(a)
                self.voluntary.discard(a)
                self.wake = None


def report(trial, out):
    """Publish only after both the unmodified Swarm checks and the recall replay succeed."""
    trial, out = Path(trial), Path(out)
    require(out.resolve() != trial.resolve(), "Invalid replay path")
    meta = read(trial / "trial.json")
    require(meta["org"].get("swarm", {}).get("recall") == "all-rest-v1", "Missing Swarm recall policy")
    with TemporaryDirectory(prefix="swarm-original-") as folder:
        result = swarm_report(trial, Path(folder))
        sessions = read(Path(folder) / "sessions.json")
        network = read(Path(folder) / "network.json")
    replay = RecallReplay(trial, meta, sessions, result["selected"])
    for e in read_events(trial / "events.jsonl"):
        replay.observe(e)
    result.update(recall_count=len(replay.recalls),
                  post_recall_charged_tokens=sum(r["activity"]["charged_tokens"] for r in replay.recalls))
    write_json(out / "sessions.json", sessions)
    write_json(out / "network.json", network)
    write_json(out / "recalls.json", replay.recalls)
    write_json(out / "summary.json", result)
    return result
