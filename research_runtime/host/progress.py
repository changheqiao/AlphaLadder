"""Count distinct metered model responses. Only the existing broker defines progress."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from orchestrator.org.broker import OrgBroker
from research_runtime.client import DECISIONS, EVIDENCE, REASONS, STATS

EARLIEST = 6
LONG_GAP = 12
SPEND_PERCENT = 10


@dataclass
class Window:
    progress: int
    target: int | None = None
    charged: int = 0
    last_delivery_cost: int = 0
    raw: int = 0
    requests: int = 0
    idle: int = 0
    next_check: int | None = EARLIEST
    scans_at: int = 0
    checks: int = 0
    pending: int | None = None
    skips: set = field(default_factory=set)

    def observe(self, progress, raw=None, charged=None):
        if charged is not None:
            self.charged = charged
        if raw is not None and raw > self.raw:
            self.raw = raw
            self.requests += 1
            self.idle += 1
        if progress > self.progress:
            self.progress = progress
            self.last_delivery_cost = self.charged
            self.idle = 0
            self.next_check = EARLIEST
            self.pending = None

    def check(self, eligible):
        self.checks += 1
        scan = self.requests >= self.scans_at + (EARLIEST if self.scans_at else 3)
        if scan:
            self.scans_at = self.requests
        spent = self.charged - self.last_delivery_cost
        material = self.target is None or spent * 100 >= SPEND_PERCENT * self.target
        active = self.target is None or self.charged < self.target
        if (eligible and active and self.next_check is not None and self.idle >= self.next_check
                and (material or self.idle >= LONG_GAP)):
            # At most one follow-up per gap, twelve more distinct responses later.
            self.next_check = self.idle + LONG_GAP if self.next_check == EARLIEST else None
            self.pending = self.requests
            return scan, True
        return scan, False


class ResearchBroker(OrgBroker):
    """Advisory signals only. Never charge, grant, count as activity, or change the gate."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.windows = {}
        self.skips = defaultdict(Counter)
        self.calls = Counter()
        self._idea_refs = {}

    def _handover(self, session, data):
        # Broker.call holds the session lock through validation, apply and log.
        # The base pipeline strips optional fields from the actual work items.
        ideas = data.get("ideas")
        if not (self.pipeline and session.researcher and isinstance(ideas, list)
                and any(isinstance(row, dict) and "feedback_refs" in row for row in ideas)):
            return super()._handover(session, data)
        available = {entry["item"] for entry in self._my_ideas(session.agent)}
        refs = {}
        for index, idea in enumerate(ideas):
            if not isinstance(idea, dict) or "feedback_refs" not in idea:
                continue
            ids = idea["feedback_refs"]
            if (not isinstance(ids, list) or len(ids) > len(available)
                    or not all(isinstance(i, str) and i in available for i in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("feedback_refs must be distinct item IDs from your my_ideas")
            refs[index] = ids
        self._idea_refs = refs
        try:
            return super()._handover(session, data)
        finally:
            self._idea_refs = {}

    def log(self, event_type, **fields):
        if event_type == "handover" and fields["kind"] == "ideas":
            items = fields["items"]
            fields["idea_families"] = {k: self.pipeline.items[k]["family"] for k in items}
            if self._idea_refs:
                # A citation is observable. Reading and learning are not implied.
                fields["feedback_refs"] = {items[i]: ids for i, ids in self._idea_refs.items()}
        super().log(event_type, **fields)

    def _progress(self, agent):
        return self.step_progress(agent) if self.pipeline else self.research_progress(agent)

    def open_session(self, agent, phase, *args, **kwargs):
        with self.lock:
            token = super().open_session(agent, phase, *args, **kwargs)
            if phase == "research":
                self.windows[token] = Window(self._progress(agent), self.sessions[token].token_budget)
            return token

    def update_tokens(self, token, usage):
        with self.lock:
            super().update_tokens(token, usage)
            if token in self.windows:
                s = self.sessions[token]
                self.windows[token].observe(self._progress(s.agent), usage["total_tokens"], s.used_tokens)

    def close_session(self, token, result):
        with self.lock:
            win = self.windows.pop(token, None)
            if win:
                s = self.sessions[token]
                win.observe(self._progress(s.agent))
                self.log("research_window", session=s.label, requests=win.requests, checks=win.checks,
                         progress=win.progress, idle=win.idle, **self._actor(s))
            super().close_session(token, result)

    def _research(self, token, session, action, data):
        if token not in self.windows:
            raise ValueError("Research session required")
        win = self.windows[token]
        agent = session.agent
        win.observe(self._progress(agent))
        fields = dict(session=session.label, request=win.requests, **self._actor(session))
        if action == "research_check" and not data:
            eligible = not (self.paused or self.outstanding(agent)) and (
                not self.pipeline or self.step_work_left(agent))
            scan, due = win.check(eligible)
            reply = {"scan": scan}
            if due:
                unit = "distinct stage item handled" if self.pipeline else "distinct scoring task admitted"
                reply["reminder"] = (
                    f"{win.idle} metered responses without another {unit}. "
                    "Reassess in your private NOTES.md. What did you rule out, what test could change "
                    "the decision, and when will you stop? Keep negative findings. Continue, pivot "
                    "within your assignment or stop. Never submit weak work to reset this reminder."
                )
                self.log("research_reminder", idle=win.idle, progress=win.progress, target=win.target,
                         charged_since_delivery=win.charged - win.last_delivery_cost,
                         charged=session.used_tokens, **fields)
            return reply
        if action == "research_checkpoint" and set(data) == {"decision", "evidence"}:
            if win.pending is None or data["decision"] not in DECISIONS or data["evidence"] not in EVIDENCE:
                raise ValueError("Expected one decision for an outstanding reminder")
            self.log("research_decision", reminder_request=win.pending, **data, **fields)
            win.pending = None
        elif action == "research_skip" and set(data) == {"name", "reason"} and self.toolbox:
            name, reason = data["name"], data["reason"]
            tool = next((t for t in self.toolbox.brief(agent)["tools"] if t["name"] == name), None)
            if not tool or reason not in REASONS or name in win.skips:
                raise ValueError("Report a listed tool and a permitted reason once per session")
            win.skips.add(name)
            self.skips[name][reason] += 1
            self.log("tool_skipped", name=name, sha256=tool["sha256"], reason=reason, **fields)
        elif action == "stats_called" and set(data) == {"names"}:
            names = data["names"]
            if (not isinstance(names, list) or not 0 < len(names) <= len(STATS) or
                    any(n not in STATS for n in names) or len(set(names)) != len(names)):
                raise ValueError("Expected known helper names only")
            self.calls.update(names)
            self.log("stats_called", names=names, **fields)
        else:
            raise ValueError("Unsupported research acknowledgement")
        return {"recorded": True}

    def _call(self, token, session, action, data):
        if action in {"research_check", "research_checkpoint", "research_skip", "stats_called"}:
            return self._research(token, session, action, data)
        result = super()._call(token, session, action, data)
        if token in self.windows:
            self.windows[token].observe(self._progress(session.agent))
            if action == "budget" and not data:
                result["research_runtime"] = True
        return result
