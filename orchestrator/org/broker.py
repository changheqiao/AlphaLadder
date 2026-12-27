"""The broker of a team run from an organization template.

The team is AlphaLadder's L3 design (shared library, board, ledger, duplicate check, team-union
selection) with the template laid over it:

- information rules decide what each seat is shown and where its posts go;
- a gate, when a role holds `accept`, decides which scored factors join the team's library;
- directions, when a role holds `direct` or gives advice, reach the workers' briefs;
- an allocation, when a role holds `allocate`, moves round budget between groups;
- stages, when the template has a pipeline, work one after another inside a round, each on what
  the stage before handed it.

All of this is the template's machinery and runs the same under both bindings. What a seat is shown
unasked (its brief, the team digest, marginal scores, nearest factors, the duplicate check) follows
the template under both. The bindings differ in one thing: an action that `Rules.breach` names is
refused under hard binding and carried out under soft binding. Every such action, breach or not, is
logged as an `org_action` event with the target the rule function saw, so the checker can replay it.

The library that the event log replays stays what it is in L3: every factor the program scored and
kept. A gate is a filter over it, as the reviewer's vetoes are in L4, so the replay audit holds.
"""
import math

from orchestrator import ledger
from orchestrator.broker import BOARD_CAP, DIGEST_POSTS, DIGEST_SOURCES, DIGEST_TOP, LIBRARY_CAP, Broker
from orchestrator.org.rules import BINDINGS, TEAM
from orchestrator.tools import NOTE_CHARS
from qrbase.artifacts import write_json
from qrbase.cv import factor_correlation

# A gate seat's queue for one round: the round's scored factors, best single-factor CV first. What
# does not fit is never reviewed.
GATE_QUEUE_CAP, REASON_CHARS, DIRECTIVE_CHARS = 40, NOTE_CHARS, 2000
VOTES = ("approve", "reject")
PHASES = ("direct", "allocate", "gate")
# Stages: ideas per seat per round (per handover under rolling budgets), the most a seat is
# handed in one step, and the length of a title and of a note.
IDEAS_PER_ROUND, INBOX_CAP, TITLE_CHARS, MY_IDEAS_CAP = 12, GATE_QUEUE_CAP, 100, 24
RESULTS = ("pass", "fail")
EMPTY_BASE = {"factor_ids": [], "cv_pnl_bps": None, "cv_se_bps": None}
REFUSALS = {
    "toolbox.disabled": "shared developer tools are disabled",
    "toolbox.author": "only an assigned developer can author shared tools during support",
    "read.library": "reading the whole team's library is outside your seat",
    "read.ledger": "reading the whole team's ledger is outside your seat",
    "read.board": "reading the whole team's board is outside your seat",
    "post.board": "your seat does not post to that board",
    "accept.gate": "a factor of your seat goes through the gate",       # in a team with stages: through the stages
    "direct.assignment": "your seat submits under the direction it was given (--directive ID)",
    "allocate.round": "your seat is cut off at its allocation for the round",
    "handover.back": "in this team a stage passes work forward only",
}


class OrgRefusal(ValueError):
    """An action refused under hard binding because the template forbids it."""


def constants():
    return {"gate_queue_cap": GATE_QUEUE_CAP, "reason_chars": REASON_CHARS, "directive_chars": DIRECTIVE_CHARS,
            "votes": list(VOTES), "bindings": list(BINDINGS), "ideas_per_round": IDEAS_PER_ROUND,
            "inbox_cap": INBOX_CAP, "note_chars": NOTE_CHARS}


class GateBook:
    """Which scored factors have joined the team's library. `votes` mode: a factor joins with at
    least `needed` approvals. `veto` mode: it joins unless a seat rejects it."""

    def __init__(self, seats, mode, needed):
        self.seats, self.mode, self.needed = tuple(seats), mode, needed
        self.queues, self.overflow, self.skipped = {}, {}, {}
        self.votes = {}            # round -> seat -> factor id -> {"vote", "reason"}
        self.results = {}          # round -> factor id -> {"result", "reviewed", "approvals", "rejections"}
        self.known, self.passed, self.rejected = set(), set(), set()
        self.judges = {}           # factor id -> the seats that decide on it

    def queue(self, number, records, direct=(), judges=None):
        """A round's scored factors wait for the gate, except those sent past it, which join at
        once. `judges(record)` names the seats that decide on a factor; without it every seat
        does. A seat's queue holds at most GATE_QUEUE_CAP factors, best first."""
        fresh, sent, owners = [], [], {}
        for record in sorted((r for r in records if r["status"] == "accepted"),
                             key=lambda r: (-(r.get("pnl_bps") or 0.0), r["id"])):
            key = record["id"]
            if key in direct:                  # sent past the gate: it joins, whatever was decided before
                sent += [key] if key not in sent else []
            elif key not in self.known and key not in fresh:
                fresh.append(key)
                owners[key] = self.seats if judges is None else tuple(judges(record))
        self.known.update(fresh)
        self.send_past(number, sent)
        load, queued, over = dict.fromkeys(self.seats, 0), [], []
        for key in fresh:
            if key in sent:
                continue
            seats = owners[key]
            if seats and all(load[seat] < GATE_QUEUE_CAP for seat in seats):
                queued.append(key)
                for seat in seats:
                    load[seat] += 1
            else:
                over.append(key)
        self.queues[number], self.overflow[number] = queued, over
        self.judges.update({key: owners[key] for key in queued + over})
        return queued

    def send_past(self, number, keys):
        """Factors of a round that join without the gate."""
        sent = list(dict.fromkeys(keys))
        self.known.update(sent)
        self.skipped[number] = sent
        self.passed.update(sent)
        self.rejected.difference_update(sent)
        self.queues.setdefault(number, [])
        self.overflow.setdefault(number, [])

    def reopen(self, key):
        """A factor the gate sent back may come before it again."""
        self.known.discard(key)

    def queue_of(self, seat, number):
        """The factors of a round's queue that one seat decides on."""
        return [key for key in self.queues.get(number, []) if seat in self.judges.get(key, self.seats)]

    def vote(self, seat, number, data):
        if number not in self.queues or number in self.results:
            raise ValueError("There is no closed round waiting for your vote")
        queue = self.queue_of(seat, number)
        votes = data.get("votes")
        if not isinstance(votes, dict) or not votes or set(votes) - set(queue):
            extra = sorted(set(votes) - set(queue)) if isinstance(votes, dict) else []
            raise ValueError("Give votes as {FACTOR_ID: {\"vote\": ..., \"reason\": ...}} for factors in your queue"
                             + (f"; not in the queue: {', '.join(extra)}" if extra else ""))
        for key, note in votes.items():
            if not isinstance(note, dict) or note.get("vote") not in VOTES:
                raise ValueError(f"{key}: vote must be one of {', '.join(VOTES)}")
            reason = note.get("reason")
            if not isinstance(reason, str) or not 0 < len(reason.strip()) <= REASON_CHARS:
                raise ValueError(f"{key}: give a reason of 1 to {REASON_CHARS} characters")
        mine = self.votes.setdefault(number, {}).setdefault(seat, {})
        mine.update({key: {"vote": note["vote"], "reason": note["reason"].strip()} for key, note in sorted(votes.items())})
        return dict(mine)

    def voted_all(self, seat, number):
        mine = self.votes.get(number, {}).get(seat, {})
        return all(key in mine for key in self.queue_of(seat, number))

    def close(self, number):
        """Count the round's votes. A factor nobody voted on has no approval and no rejection, so it
        stays out under `votes` and joins under `veto`."""
        result = {}
        for key in self.queues.get(number, []) + self.overflow.get(number, []):
            notes = [votes[key]["vote"] for votes in self.votes.get(number, {}).values() if key in votes]
            yes, no = notes.count("approve"), notes.count("reject")
            needed = min(self.needed, len(self.judges.get(key, self.seats)))
            joined = yes >= needed if self.mode == "votes" else no == 0
            result[key] = {"result": "approved" if joined else "rejected", "reviewed": bool(notes),
                           "approvals": yes, "rejections": no}
            (self.passed if joined else self.rejected).add(key)
        self.results[number] = result
        return result

    def state(self, key):
        return "joined" if key in self.passed else ("rejected" if key in self.rejected else "waiting")

    def stats(self):
        results = [item for round_results in self.results.values() for item in round_results.values()]
        return {"mode": self.mode, "needed": self.needed, "seats": len(self.seats),
                "decided": len(results), "approved": sum(r["result"] == "approved" for r in results),
                "rejected": sum(r["result"] == "rejected" for r in results),
                "never_reviewed": sum(not r["reviewed"] for r in results),
                "sent_past_the_gate": sum(len(keys) for keys in self.skipped.values()),
                "beyond_queue_cap": sum(len(keys) for keys in self.overflow.values())}


class DirectiveBook:
    """Directions from the seats that hold `direct`, and advice from the seat that advises. A
    direction stands until the seat that gave it gives another; advice is for one round."""

    def __init__(self, workers):
        self.workers = tuple(workers)
        self.directions = {}       # worker -> giver -> {"id", "round", "from", "text"}
        self.advice = {}           # round -> worker -> [{"round", "from", "text"}]
        self.issued = {}           # round -> set of givers that issued for it
        self.renewals = set()      # (round, giver, recipient) explicitly reaffirmed

    def issue(self, giver, role, number, data, binds, workers=None):
        """`workers` are the seats the giver speaks to (its own group's, for a lead of a group)."""
        workers = self.workers if workers is None else tuple(workers)
        everyone, seats = data.get("all"), data.get("seats")
        if (everyone is None) == (seats is None):
            raise ValueError('Give either {"all": TEXT} or {"seats": {SEAT: TEXT}}')
        texts = {worker: everyone for worker in workers} if seats is None else seats
        if not isinstance(texts, dict) or not texts or set(texts) - set(workers):
            raise ValueError(f"seats maps worker seats ({', '.join(workers)}) to their directions")
        if not all(isinstance(text, str) and 0 < len(text.strip()) <= DIRECTIVE_CHARS for text in texts.values()):
            raise ValueError(f"A direction is 1 to {DIRECTIVE_CHARS} characters of text")
        if binds:
            for worker, text in texts.items():
                key = f"d{number}-{giver}" if seats is None else f"d{number}-{giver}-{worker}"
                self.directions.setdefault(worker, {})[giver] = {"id": key, "round": number, "from": role,
                                                                 "text": text.strip()}
        else:
            entries = self.advice.setdefault(number, {})
            for worker in self.workers:                      # a later call in the phase replaces the earlier one
                entries[worker] = [item for item in entries.get(worker, []) if item["giver"] != giver]
            for worker, text in texts.items():
                entries[worker].append({"round": number, "from": role, "giver": giver, "text": text.strip()})
        self.issued.setdefault(number, set()).add(giver)
        return {worker: text.strip() for worker, text in sorted(texts.items())}

    def held(self, worker):
        """The directions a worker holds now, by the seat that gave them."""
        return [dict(item) for _, item in sorted(self.directions.get(worker, {}).items())]

    def held_by(self, worker):
        """The same, as {the seat that gave it: the direction}, in the order of `held`."""
        return {giver: dict(item) for giver, item in sorted(self.directions.get(worker, {}).items())}

    def advice_for(self, worker, number):
        return [{key: value for key, value in item.items() if key != "giver"}
                for item in self.advice.get(number, {}).get(worker, [])]

    def standing(self, giver):
        return any(giver in given for given in self.directions.values())

    def delivery(self, giver, number, workers):
        """A standing direction is useful for fallback but never proves a new decision."""
        held = {w: self.directions.get(w, {}).get(giver) for w in workers}
        pending = [w for w, item in held.items() if not item or item["round"] != number]
        covered = len(held) - len(pending)
        if not covered:
            decision = "fallback" if any(held.values()) else "missing"
        elif pending:
            decision = "partial"
        else:
            decision = "renewed" if all((number, giver, w) in self.renewals for w in held) else "issued"
        return dict(decision=decision, covered=covered, expected=len(held), pending_seats=pending,
                    can_renew=bool(pending) and all(held[w] for w in pending))


class Pipeline:
    """Work passed along the stages of a team, e.g. idea, code, test, validation.

    The stages work one after another inside a round. When a stage's step opens it is handed what
    reached it since its last step: work the stage before passed on, dealt to the stage's seats in
    turn, and work that was sent back, returned to the seat that had passed it on. What a
    seat is handed is fixed for the step, so two seats of one stage never see each other's work
    of the same step. What a seat does not take up in its step goes no further.

    Three things move. An idea (the first stage writes it) goes to the stage that writes factors.
    A factor the program scored goes to the stage after that one, whoever submitted it, when the
    step in which it was submitted closes. A stage between that one and the last files a result
    on each factor, and a pass moves it on. The last stage holds the gate (`GateBook`)."""

    def __init__(self, rules, *, rolling=False):
        self.stages, self.submit = rules.stages, rules.submit_stage
        self.seats = {stage: rules.stage_seats(stage) for stage in self.stages}
        self.stage_of = {agent: stage for stage, seats in self.seats.items() for agent in seats}
        self.rolling = rolling
        self.items = {}            # idea ID -> {"id", "round", "agent", "title", "hypothesis", "family", "note", "factors"}
        self.work = {}             # factor ID -> {"id", "item", "agent", "round", "notes"}
        self.arrivals = {stage: [] for stage in self.stages}
        self.inbox = {agent: [] for agent in self.stage_of}
        self.open = None           # the stage whose step is open
        self.made, self.filed = {}, {}     # (seat, round) -> ideas handed over; -> {factor ID: result}
        self.taken = {}            # (seat, round) -> items implemented, stopped or sent back
        self.stopped = {}          # (seat, round) -> {idea ID: reason and verified quick checks}
        self.tally = {}            # round -> {what happened: how often}, for the lead

    def _count(self, number, what, by=1):
        row = self.tally.setdefault(number, {})
        row[what] = row.get(what, 0) + by

    def after(self, stage):
        position = self.stages.index(stage)
        return self.stages[position + 1] if position + 1 < len(self.stages) else None

    def before(self, stage):
        position = self.stages.index(stage)
        return self.stages[position - 1] if position else None

    def filters(self):
        """The stages that pass or fail factors: after the one that writes them, before the last."""
        return self.stages[self.stages.index(self.submit) + 1:-1]

    def downstream_capacity(self, stage):
        """How many items can reach every later stage, even if every test passes?"""
        later = self.stages[self.stages.index(stage) + 1:]
        return min(GATE_QUEUE_CAP * len(self.seats[self.stages[-1]]),
                   *(INBOX_CAP * len(self.seats[name]) for name in later))

    def output_limit(self, agent, occupied=0):
        """Reserve space in seat order so that faster seats cannot take another seat's slots."""
        stage = self.stage_of[agent]
        seats = self.seats[stage]
        share, extra = divmod(max(0, self.downstream_capacity(stage) - occupied), len(seats))
        return share + (seats.index(agent) < extra)

    def idea_slots(self, agent, number):
        limit = self.output_limit(agent) if self.rolling else IDEAS_PER_ROUND
        return limit - self.made.get((agent, number), 0)

    # ---- a stage's step ------------------------------------------------------------------------

    def open_step(self, stage, score):
        """Deal what reached `stage` since its last step, to its seats in turn: factors best
        first (`score(ID)`), ideas seat by seat in the order written, so that each seat of the
        stage gets work from every seat of the stage before. Returns the entries beyond what a
        seat takes in one step."""
        seats = self.seats[stage]
        # Seats of one stage work at the same time, so what they passed on arrived in no fixed
        # order. Everything is put in a fixed order here: a run does not depend on which seat
        # was quicker.
        arrived = sorted(self.arrivals[stage], key=lambda entry: (entry["id"], entry["from"]))
        self.arrivals[stage] = []
        forward, seen = [], set()
        for entry in arrived:
            if entry["kind"] != "returned" and entry["id"] not in seen:
                seen.add(entry["id"])
                forward.append(entry)
        forward.sort(key=lambda entry: entry["order"] if entry["kind"] == "idea" else (-score(entry["id"]), entry["id"]))
        boxes, over = {seat: [] for seat in seats}, []
        for position, entry in enumerate(forward):
            box = boxes[seats[position % len(seats)]]
            (box if len(box) < INBOX_CAP else over).append(entry)
        for entry in arrived:
            if entry["kind"] == "returned":
                boxes[entry["to"]].append(entry)
        self.inbox.update(boxes)
        self.open = stage
        return over

    def close_step(self):
        self.open = None

    def factors(self, agent):
        """Factor IDs in a seat's inbox, handed on to it or sent back to it."""
        return [entry["id"] for entry in self.inbox[agent]
                if entry["kind"] == "factor" or (entry["kind"] == "returned" and entry["what"] == "factor")]

    def handed_item(self, agent, key):
        """An idea a seat may write a factor for: one handed to it for this step, or the idea of
        a factor sent back to it."""
        for entry in self.inbox[agent]:
            if entry["kind"] == "idea" and entry["id"] == key:
                return self.items[key]
            if entry["kind"] == "returned" and (entry["id"] == key or entry.get("item") == key) and key in self.items:
                return self.items[key]
        raise ValueError("--item names no idea handed to you: "
                         + (", ".join(entry["id"] for entry in self.inbox[agent] if entry["kind"] == "idea")
                            or "you were handed none"))

    def check_screen_item(self, agent, item, number):
        """An unhandled idea assigned to this code seat in this round, never a returned factor."""
        if not self.rolling or self.open != self.submit or self.stage_of.get(agent) != self.submit:
            raise ValueError("Only rolling code seats in their open step can record duplicate checks")
        if not any(entry["kind"] == "idea" and entry["id"] == item for entry in self.inbox[agent]):
            raise ValueError("Name an idea handed to you in this step")
        if self.items[item]["round"] != number or item in self.taken.get((agent, number), ()):
            raise ValueError(f"{item}: only an unhandled idea from this round can be stopped")

    def submitted(self, agent, factor, item, number):
        work = self.work.setdefault(factor, {"id": factor, "item": item, "agent": agent, "round": number, "notes": []})
        if work["round"] == number and work["agent"] is not None and agent < work["agent"]:
            # The same factor from two seats in one step: the record names the first seat in
            # seat order, whichever of the two submitted first.
            work.update(agent=agent, item=item)
        if item is not None:
            self.taken.setdefault((agent, number), set()).add(item)
            if factor not in self.items[item]["factors"]:      # in the order written: an idea is with one seat at a time
                self.items[item]["factors"].append(factor)

    def work_left(self, agent, number, voted=()):
        """Whether a seat still has work of its stage in the open step. The first stage has, until
        it has handed over the most a round allows. Any other seat has while something it was
        handed is untouched: an idea neither implemented nor stopped, a factor with no result (or,
        at the last stage, no vote, `voted`), and neither sent back."""
        if self.stage_of[agent] == self.stages[0]:
            return self.idea_slots(agent, number) > 0
        done = self.taken.get((agent, number), set()) | set(self.filed.get((agent, number), {})) | set(voted)
        return any(entry["id"] not in done for entry in self.inbox[agent] if entry["kind"] != "returned")

    def arrive(self, factor, agent, number):
        """A factor the program scored goes to the stage after the one that writes factors."""
        self.arrivals[self.after(self.submit)].append({"kind": "factor", "id": factor, "from": agent})
        self._count(number, "factors_scored")

    # ---- handing over ----------------------------------------------------------------------------

    def check(self, agent, kind, payload, number):
        """A handover as the seat wrote it, checked against its stage and its inbox."""
        stage = self.stage_of[agent]
        if self.open != stage:
            raise ValueError("Your stage's step is not open")
        if kind == "ideas":
            if stage != self.stages[0]:
                raise ValueError(f"Ideas come from the {self.stages[0]} stage; your stage is {stage}")
            if not isinstance(payload, list) or not payload or not all(isinstance(idea, dict) for idea in payload):
                raise ValueError('Give {"ideas": [{"title": ..., "hypothesis": ..., "family": ..., "note": ...}]}')
            made = self.made.get((agent, number), 0)
            if self.rolling:
                if len(payload) > IDEAS_PER_ROUND:
                    raise ValueError(f"At most {IDEAS_PER_ROUND} ideas per handover")
                left = self.idea_slots(agent, number)
                if len(payload) > left:
                    raise ValueError(f"Downstream capacity: {left} idea slots remaining for you this round")
            elif made + len(payload) > IDEAS_PER_ROUND:
                raise ValueError(f"At most {IDEAS_PER_ROUND} ideas a round; you have handed over {made}")
            ideas = []
            for idea in payload:
                title, note = idea.get("title"), idea.get("note", "")
                if not isinstance(title, str) or not 0 < len(title.strip()) <= TITLE_CHARS:
                    raise ValueError(f"An idea needs a title of 1 to {TITLE_CHARS} characters")
                if not isinstance(note, str) or len(note) > NOTE_CHARS:
                    raise ValueError(f"An idea's note is text of up to {NOTE_CHARS} characters")
                hypothesis, family = ledger.check_fields(idea)
                ideas.append({"title": title.strip(), "hypothesis": hypothesis, "family": family, "note": note.strip()})
            if self.rolling:
                def signature(row):
                    return row["title"], row["hypothesis"], row["family"], row["note"]

                seen = {signature(row) for row in self.items.values() if row["agent"] == agent}
                for idea in ideas:
                    if signature(idea) in seen:
                        raise ValueError(f"Duplicate idea from your seat: {idea['title']}")
                    seen.add(signature(idea))
            return ideas
        if kind == "stopped":
            if not isinstance(payload, dict) or not payload:
                raise ValueError('Give {"stopped": {ITEM_ID: {"jobs": [PRIMARY, FALLBACK], "reason": ...}}}')
            for item, note in payload.items():
                self.check_screen_item(agent, item, number)
                if not isinstance(note, dict) or set(note) != {"jobs", "reason"}:
                    raise ValueError(f"{item}: give jobs and reason only")
                jobs, reason = note["jobs"], note["reason"]
                if (not isinstance(jobs, list) or len(jobs) != 2 or not all(isinstance(j, str) and j for j in jobs)
                        or jobs[0] == jobs[1]):
                    raise ValueError(f"{item}: give two distinct quick jobs for the primary and fallback")
                if not isinstance(reason, str) or not 0 < len(reason.strip()) <= NOTE_CHARS:
                    raise ValueError(f"{item}: give a reason of 1 to {NOTE_CHARS} characters")
            return payload
        box = {entry["id"]: entry for entry in self.inbox[agent] if entry["kind"] != "returned"}
        if kind == "results":
            if stage not in self.filters():
                raise ValueError(f"Results come from the {' and '.join(self.filters()) or 'testing'} stage; "
                                 f"your stage is {stage}")
            allowed = set(self.factors(agent))
            if not isinstance(payload, dict) or not payload or set(payload) - allowed:
                extra = sorted(set(payload) - allowed) if isinstance(payload, dict) else []
                raise ValueError('Give {"results": {FACTOR_ID: {"result": "pass" or "fail", "note": ...}}} for '
                                 "factors you were handed" + (f"; not handed to you: {', '.join(extra)}" if extra else ""))
            for key, note in payload.items():
                if not isinstance(note, dict) or note.get("result") not in RESULTS:
                    raise ValueError(f"{key}: result must be one of {', '.join(RESULTS)}")
                text = note.get("note")
                if not isinstance(text, str) or not 0 < len(text.strip()) <= NOTE_CHARS:
                    raise ValueError(f"{key}: give a note of 1 to {NOTE_CHARS} characters")
            return {key: {"result": note["result"], "note": note["note"].strip()} for key, note in sorted(payload.items())}
        if self.before(stage) is None:
            raise ValueError(f"The {stage} stage is the first: there is no stage before it to send work back to")
        if not isinstance(payload, dict) or not payload or set(payload) - set(box):
            raise ValueError('Give {"back": {ID: "why"}} for ideas or factors you were handed in this step')
        if set(payload).intersection(self.stopped.get((agent, number), {})):
            raise ValueError("A stopped idea cannot also be sent back")
        if not all(isinstance(text, str) and 0 < len(text.strip()) <= NOTE_CHARS for text in payload.values()):
            raise ValueError(f"Say why in 1 to {NOTE_CHARS} characters")
        return {key: text.strip() for key, text in sorted(payload.items())}

    def _unreturn(self, agent, key):
        """Take back a seat's earlier sending back of the same thing."""
        for stage, entries in self.arrivals.items():
            self.arrivals[stage] = [old for old in entries
                                    if not (old["kind"] == "returned" and old["id"] == key and old["from"] == agent)]

    def _withdraw(self, agent, factor, number):
        """Take back what a seat filed on a factor earlier in the same step."""
        if self.filed.get((agent, number), {}).pop(factor, None) is None:
            return
        stage = self.stage_of[agent]
        self.arrivals[self.after(stage)] = [entry for entry in self.arrivals[self.after(stage)]
                                            if not (entry["id"] == factor and entry["from"] == agent)]
        self.work[factor]["notes"] = [note for note in self.work[factor]["notes"]
                                      if not (note["stage"] == stage and note["round"] == number and note["by"] == agent)]

    def apply(self, agent, kind, checked, number):
        stage = self.stage_of[agent]
        if kind == "ideas":
            made, keys = self.made.get((agent, number), 0), []
            for offset, idea in enumerate(checked):
                key = f"i{number}-{agent}-{made + offset + 1}"
                self.items[key] = {"id": key, "round": number, "agent": agent, **idea, "factors": []}
                self.arrivals[self.after(stage)].append(
                    {"kind": "idea", "id": key, "from": agent, "order": (number, agent, made + offset + 1)})
                keys.append(key)
            self.made[(agent, number)] = made + len(checked)
            self._count(number, "ideas", len(checked))
            return {"items": keys}
        if kind == "stopped":
            self.stopped.setdefault((agent, number), {}).update(checked)
            self.taken.setdefault((agent, number), set()).update(checked)
            self._count(number, "ideas_stopped", len(checked))
            return {"stopped": checked}
        if kind == "results":
            for key, note in checked.items():
                self._withdraw(agent, key, number)       # a later result on the same factor replaces the earlier one
                self._unreturn(agent, key)
                work = self.work.setdefault(key, {"id": key, "item": None, "agent": None, "round": number, "notes": []})
                work["notes"].append({"stage": stage, "round": number, "by": agent, **note})
                self.filed.setdefault((agent, number), {})[key] = note["result"]
                if note["result"] == "pass":
                    self.arrivals[self.after(stage)].append({"kind": "factor", "id": key, "from": agent})
            return {"results": {key: note["result"] for key, note in checked.items()}}
        sent, box = {}, {entry["id"]: entry for entry in self.inbox[agent] if entry["kind"] != "returned"}
        for key, text in checked.items():
            entry = box[key]
            self._withdraw(agent, key, number)
            back = {"kind": "returned", "what": entry["kind"], "id": key, "to": entry["from"], "from": agent,
                    "from_stage": stage, "note": text}
            if entry["kind"] == "factor":
                back["item"] = self.work.get(key, {}).get("item")
            # It goes back to the seat that passed it on, at that seat's next step: a seat of the
            # stage before, or the seat that submitted the factor if that was a seat of another stage.
            self._unreturn(agent, key)
            self.arrivals[self.stage_of[entry["from"]]].append(back)
            self.taken.setdefault((agent, number), set()).add(key)
            sent[key] = entry["from"]
        self._count(number, "sent_back", len(sent))
        return {"back": sent}

    def stats(self):
        totals = {}
        for row in self.tally.values():
            for what, count in row.items():
                totals[what] = totals.get(what, 0) + count
        return {"stages": list(self.stages), "ideas": len(self.items),
                "ideas_taken_up": sum(bool(item["factors"]) for item in self.items.values()),
                **({"ideas_stopped": totals.get("ideas_stopped", 0)} if self.rolling else {}),
                "factors_scored": totals.get("factors_scored", 0), "sent_back": totals.get("sent_back", 0),
                "results": {stage: {result: sum(note["stage"] == stage and note["result"] == result
                                                for work in self.work.values() for note in work["notes"])
                                    for result in RESULTS} for stage in self.filters()}}


class OrgBroker(Broker):
    def __init__(self, *args, rules, binding, budget_policy="fixed", shared_runtime=False, **kwargs):
        if binding not in BINDINGS:
            raise ValueError(f"Unknown binding {binding!r}; choose from {BINDINGS}")
        if budget_policy not in ("fixed", "rolling", "adaptive"):
            raise ValueError(f"Unknown budget policy {budget_policy!r}")
        self.budget_policy = budget_policy
        self.shared_runtime = shared_runtime or budget_policy == "adaptive"
        self.capacity_waiters = set()
        self.scoring_work = {}
        self.work_limits = {}
        super().__init__(*args, **kwargs)
        if not self.ledgered or self.visibility != "shared_ledger":
            raise ValueError("An organization template runs on the shared_ledger design")
        if tuple(rules.workers) != self.researchers:
            raise ValueError("The template's worker seats are the trial's researchers")
        self.rules, self.binding = rules, binding
        template = rules.template
        self.gate = None
        if rules.gate_role is not None:
            self.gate = GateBook(rules.gate_seats, rules.gate_mode, int(template.knob.get("votes_needed", 1)))
        self.directives = DirectiveBook(rules.workers) if rules.directors or rules.advisors else None
        self.pipeline = Pipeline(rules, rolling=budget_policy == "rolling") if rules.stages else None
        self.item_checks = {}                        # (seat, round, idea) -> {quick job: factor ID}
        self.step_jobs = []                          # submissions of the open step that go on to the next stage
        self.line_counts = {}                        # (worker, round) -> {a lead's role: submissions under its direction}
        # Where gate seats lead groups, a factor is decided by the lead of its author's group.
        self._judges = ((lambda record: rules.judges(record["agent"]))
                        if any(rules.seats[agent].groups for agent in rules.gate_seats) else None)
        self.bases, self.base_history = {}, []
        self.plan, self.moves = None, {}            # the allocator's view of the coming round; its moves by round
        self.round_targets, self.draw_room, self.drawn = {}, {}, {}
        self._call_scope = "template"
        self.counts = {}                             # (action, outcome) -> number of org_action events
        self.toolbox = None
        if template.knob.get("developer_tools"):
            from orchestrator.org.tool_library import ToolLibrary
            if template.name != "functional" or budget_policy != "rolling" or binding != "hard":
                raise ValueError("Developer tools require rolling Functional hard")
            self.toolbox = ToolLibrary()
            self.support_agent = None
            self.tool_maximum = self.tool_budget = 0
            self.tool_waiters = set()
            self.can_pause = False
            self._save_tools()

    def _save_tools(self):
        write_json(self.directory / "tool_library.json", self.toolbox.export())

    def close_session(self, token, result):
        with self.lock:
            session = self.sessions[token]
            self.capacity_waiters.discard(token)
            if self.toolbox and session.phase == "support":
                for name in self.toolbox.release(session.agent):
                    self.log("tool_release", name=name, **self._actor(session))
                self._save_tools()
            super().close_session(token, result)

    def _tool_call(self, session, data):
        if not self.toolbox:
            raise ValueError("This trial has no shared tool library")
        agent, role = session.agent, self._role(session.agent)
        op = data.get("op")
        if not isinstance(op, str):
            raise ValueError("Expected a toolbox operation")
        target = {"op": op, "phase": session.phase}
        rule = self._check(session, "toolbox", target)
        number = self.round + int(session.phase == "direct")
        result = self.toolbox.call(agent, role, number, data)
        if op == "request" and session.researcher and self.can_pause and result["status"] == "pending":
            self.tool_waiters.add(agent)
        if op != "list":
            self._act(session)
            self._save_tools()
        self.log("toolbox", agent=agent, role=role, round=number, phase=session.phase, op=op,
                 name=data.get("name"), sha256=result.get("sha256"),
                 feedback=data.get("text") if op == "feedback" else None)
        self._done(session, "toolbox", target, rule)
        return result

    # ---- seats ---------------------------------------------------------------------------------

    def _seat_phase(self, agent, phase):
        if phase == "support":
            return self.toolbox is not None and agent == self.support_agent and self._role(agent) == "code"
        if phase == "gate":
            return agent in self.rules.gate_seats
        if phase == "allocate":
            return agent == self.rules.allocator
        if phase == "direct":
            return agent in self.rules.directors or agent in self.rules.advisors
        return False

    def _role(self, agent):
        return self.rules.seats[agent].role

    # ---- the rule function, applied ------------------------------------------------------------

    def _check(self, session, action, target, why=None):
        """Before an action: under hard binding a breach is logged and refused here. `why` gives,
        for a rule that covers several cases, the words of the case at hand."""
        rule = self.rules.breach(session.agent, action, target)
        if rule is not None and self.binding == "hard":
            self._log_action(session, action, target, rule, "refused")
            raise OrgRefusal(f"Refused: {(why or {}).get(rule) or REFUSALS[rule]} (rule {rule})")
        return rule

    def _done(self, session, action, target, rule, **fields):
        """After an action took effect: logged as within the template, or as a breach (soft)."""
        self._log_action(session, action, target, rule, "within" if rule is None else "breach", **fields)

    def _log_action(self, session, action, target, rule, outcome, **fields):
        self.counts[(action, outcome)] = self.counts.get((action, outcome), 0) + 1
        self.log("org_action", action=action, target=target, rule=rule, outcome=outcome,
                 role=self._role(session.agent), **fields, **self._actor(session))

    # ---- what a seat reads ---------------------------------------------------------------------

    def _scoped(self, library, agent, scope="template"):
        """The entries of a library a seat reads: those of the seats its role reads that have
        joined the team's library, and its own work whatever the gate said. `team` is the whole
        library as the program keeps it, the view of a seat in the flat team."""
        if scope == TEAM:
            return library
        authors = self.rules.authors(agent, "library")
        passed = None if self.gate is None else self.gate.passed
        if authors is None and passed is None:
            return library
        own = (None, "own") in self.rules.template.read[self.rules.seats[agent].role]
        seen = {}
        for key, entry in library.items():
            writers = {item["agent"] for item in entry["submissions"]}
            if (own and agent in writers) or ((authors is None or writers & authors)
                                             and (passed is None or key in passed)):
                # `max_abs_corr` is measured against the whole team's library, so a seat that
                # reads only part of the library is not shown it.
                seen[key] = entry if authors is None else {**entry, "max_abs_corr": None}
        return seen

    def scope_library(self, agent):
        """What has joined the library within a seat's reading: the factors its best set is drawn from."""
        authors = self.rules.authors(agent, "library")
        return {key: entry for key, entry in self.library.items()
                if (self.gate is None or key in self.gate.passed)
                and (authors is None or {item["agent"] for item in entry["submissions"]} & authors)}

    def eligible(self):
        """The team's library: what the final set is selected from."""
        return self.library if self.gate is None else {
            key: entry for key, entry in self.library.items() if key in self.gate.passed}

    def _visible(self, session):
        seen = self._scoped(session.visible, session.agent, self._call_scope)
        if session.phase == "gate" and self.gate is not None:
            waiting = {key: self.library[key] for key in self.gate.queue_of(session.agent, self.round)
                       if key in self.library}
            seen = {**seen, **waiting}
        if self.pipeline is not None and session.researcher:
            seen = {**seen, **self._handed(session.agent)}
        return seen

    def _scored(self, key):
        """A factor of the open round that the program has scored: its submission and its score."""
        for job, info in self.pending:
            future = self.jobs[job][1]
            if info["id"] == key and future.done() and future.exception() is None:
                return info, future.result()
        return None

    def _score_of(self, key):
        if key in self.library:
            return self.library[key]["pnl_bps"]
        scored = self._scored(key)
        return scored[1]["pnl_bps"] if scored is not None else 0.0

    def _handed(self, agent):
        """The factors a stage's seat was handed for its step, as library entries: the program's
        own entry for a factor of an earlier round, one built from its score for a factor of this
        round. The seat may evaluate them and build on them like factors it reads."""
        found = {}
        for key in self.pipeline.factors(agent):
            if key in self.library:
                found[key] = {**self.library[key], "max_abs_corr": None}
                continue
            scored = self._scored(key)
            if scored is not None:
                info, score = scored
                found[key] = {**info, **{name: score[name] for name in ("pnl_bps", "se_bps", "ic")},
                              "max_abs_corr": None, "submissions": [info]}
        return found

    def _snapshot_for(self, agent):
        # Pushed information always follows the template, whatever scope a call asks for.
        return self._scoped(self.round_library, agent)

    def _base_for(self, agent):
        if agent not in self.rules.seats:
            return self.team_base
        key = self.rules.scope_key(agent)
        return self.team_base if key == TEAM else self.bases.get(key, EMPTY_BASE)

    def _posts_for(self, agent, posts):
        channels = self.rules.channels_read(agent, self._call_scope)
        if channels is None:
            return posts
        return [post for post in posts if post.get("channel", TEAM) in channels]

    def _records_for(self, agent, records):
        authors = self.rules.authors(agent, "ledger", self._call_scope)
        if authors is None:
            return records
        return [record for record in records if record["agent"] in authors]

    def public_entry(self, entry, viewer):
        row = super().public_entry(entry, viewer)
        if self.gate is not None:
            row["gate"] = self.gate.state(entry["id"])
        return row

    def team_view(self, agent):
        with self.lock:                              # no call's scope is in force while this reads
            return super().team_view(agent)

    def _library(self, session, *, top=None, include_source=False):
        if session.researcher:
            return super()._library(session, top=top, include_source=include_source)
        entries = []
        for key, entry in self._visible(session).items():
            row = self.public_entry(entry, session.agent)
            if include_source:
                row["source"] = self.sources[key]
            entries.append(row)
        entries.sort(key=lambda row: (-row["pnl_bps"], row["id"]))
        return entries[:min(top or LIBRARY_CAP, LIBRARY_CAP)]

    def set_scope_base(self, key, ids, score, number):
        """A best set, for round `number`, for the seats that share one reading of the library.
        The whole team's is the `team_base` of L3, logged as it is there."""
        if key == TEAM:
            self.set_team_base(ids, score)
            with self.lock:
                self.base_history.append(score and score["pnl_bps"])
            return
        with self.lock:
            self.bases[key] = {"factor_ids": list(ids), "cv_pnl_bps": score and score["pnl_bps"],
                               "cv_se_bps": score and score["se_bps"]}
            self.log("scope_base", round=number, scope=key, **self.bases[key])

    # ---- tool calls ----------------------------------------------------------------------------

    def _capacity(self, token, session):
        """A hint only. Admission still runs under the broker lock at submission."""
        paused, blocked = bool(self.paused), session.agent in self.blocked_agents
        slots = self.max_outstanding - len(self.outstanding(session.agent))
        if self.queue_cap is not None:
            slots = min(slots, self.queue_cap - len(self.outstanding()))
        result = dict(available=0 if paused or blocked else max(0, slots), paused=paused, blocked=blocked)
        if result["available"]:
            self.capacity_waiters.discard(token)
        elif token not in self.capacity_waiters:
            self.capacity_waiters.add(token)
            self.log("queue_backpressure", **self._actor(session), **result)
        return result

    def work_balance(self, agent, used):
        """Report spendable work only, including any draw granted in this round."""
        start, target = self.work_limits[agent]
        if agent in self.researchers:
            target = self.round_targets[agent]
        return target, max(0, target - (used - start))

    def research_progress(self, agent):
        """Distinct scoring tasks accepted this round, excluding reads and repeated polls."""
        with self.lock:
            return len(self.scoring_work.get((self.round, agent), ()))

    def _call(self, token, session, action, data):
        if action == "toolbox":
            return self._tool_call(session, data)
        if session.phase == "support" and (action != "budget" or data.get("draw") is not None):
            raise ValueError("Developer support only permits toolbox operations and checking the budget")
        if action == "capacity" and self.shared_runtime:
            return self._capacity(token, session)
        scope = data.get("scope") or "template"
        if scope not in ("template", TEAM):
            raise ValueError("--scope takes template or team")
        read = None
        if action in {"library", "ledger", "board", "evaluate", "select"} or (action == "submit" and data.get("builds_on")):
            read = {"record": action if action in {"library", "ledger", "board"} else "library",
                    "scope": scope, "via": action}
        rule = self._check(session, "read", read) if read is not None else None
        self._call_scope = scope
        try:
            if action == "submit":
                result = self._org_submit(token, session, data)
            elif action == "post":
                result = self._org_post(token, session, data)
            elif action == "board" and not session.researcher:
                posts = self.public_posts(self._posts_for(session.agent, session.board), session.agent)[:BOARD_CAP]
                self.log("read", view="board", **self._actor(session))
                result = {"posts": posts}
            elif action == "vote":
                result = self._vote(session, data)
            elif action == "handover":
                result = self._handover(session, data)
            elif action == "allocate":
                result = self._allocate(session, data)
            elif action == "direct":
                result = self._direct(session, data)
            elif action == "budget" and data.get("draw") is not None:
                result = self._draw(session, data)
            else:
                result = super()._call(token, session, action, data)
                if action == "budget" and self.budget_policy == "rolling" and "remaining_tokens" in result:
                    result.setdefault("agent_remaining_tokens", result["remaining_tokens"])
                    result["note"] = ("agent_remaining_tokens covers this stage in this round across sessions, "
                                      "including this session. It excludes future rounds. remaining_tokens covers "
                                      "only this session.")
                if action == "budget" and self.budget_policy == "adaptive" and "remaining_tokens" in result:
                    # The hard meter also has a response cushion. Do not present it as spendable.
                    limit, left = self.work_balance(session.agent, session.agent_used_before + session.used_tokens)
                    result.update(agent_token_budget=limit, agent_remaining_tokens=left,
                                  note="Agent counts cover this round or management phase across sessions. "
                                       "Session counts cover this session only. Both exclude response reserves.")
        finally:
            self._call_scope = "template"
        if read is not None:
            self._done(session, "read", read, rule)
        if self.shared_runtime and action in {"quick", "submit", "evaluate"} and "job" in result:
            self.capacity_waiters.discard(token)
            if self.budget_policy == "adaptive" and session.researcher:
                key = ((action, tuple(sorted(data["ids"])), str(data.get("folds"))) if action == "evaluate"
                       else (action, result["factor_id"], data.get("days") if action == "quick" else None))
                self.scoring_work.setdefault((self.round, session.agent), set()).add(key)
        return result

    def _quick(self, token, data):
        """Bind optional code-stage evidence at enqueue time, before a result is known."""
        item = data.get("item")
        if item is None:
            return super()._quick(token, data)
        if self.pipeline is None:
            raise ValueError("A quick check with --item requires a rolling code seat")
        session = self.sessions[token]
        self.pipeline.check_screen_item(session.agent, item, self.round)
        result = super()._quick(token, data)
        checks = self.item_checks.setdefault((session.agent, self.round, item), {})
        checks[result["job"]] = result["factor_id"]
        self.log("quick_item", item=item, **result, **self._actor(session))
        return {**result, "item": item}

    def _org_submit(self, token, session, data):
        if not session.researcher:
            raise ValueError("Your seat does not submit factors")
        agent, rules = session.agent, self.rules
        target, why, line = {"gate": "none", "directive": "none"}, {}, None
        if data.get("skip_gate"):
            if self.gate is None:
                raise ValueError("This team has no gate: every factor goes straight to the program's checks")
            target["gate"] = "skipped"
        elif self.gate is not None:
            target["gate"] = "queued"
        named = data.get("directive")
        held = self.directives.held_by(agent) if self.directives is not None else {}
        givers = {item["id"]: giver for giver, item in held.items()}
        if named is not None and named not in givers:
            raise ValueError("--directive names no direction you hold: " + (", ".join(givers) or "you hold none"))
        item = data.get("item")
        if self.pipeline is not None:
            # A seat's assignment is its stage's work on what it was handed. The stage that writes
            # factors works on an idea handed to it; a submission by any other seat, or without
            # such an idea, is work of the seat's own choosing.
            stage = rules.stage(agent)
            if item is not None:
                idea = self.pipeline.handed_item(agent, item)
                if item in self.pipeline.stopped.get((agent, self.round), {}):
                    raise ValueError(f"{item}: a stopped idea cannot also be submitted")
                data = {**data, "hypothesis": data.get("hypothesis") or idea["hypothesis"],
                        "family": data.get("family") or idea["family"]}
            handed = stage == rules.submit_stage and item is not None
            target.update(pipeline="handed" if handed else "outside", item=item)
            if not handed:
                why["direct.assignment"] = (
                    "your seat writes factors for the ideas it was handed (--item ID)" if stage == rules.submit_stage
                    else f"writing a factor is the {rules.submit_stage} stage's work; your stage is {stage}")
        elif item is not None:
            raise ValueError("This team has no stages: --item names nothing")
        elif held:
            target["directive"] = "followed" if named is not None else "ignored"
            if named is not None and len(held) > 1:
                # Two leads: each one's direction takes its share of the seat's submissions in a round.
                line = self._role(givers[named])
                counts = self.line_counts.get((agent, self.round), {})
                share = rules.line_weights(tuple(held))[line]
                target.update(line=line, line_count=counts.get(line, 0), count=sum(counts.values()), line_weight=share)
                if counts.get(line, 0) + 1 > math.ceil(share * (sum(counts.values()) + 1) - 1e-9):
                    why["direct.assignment"] = (
                        f"your submissions under the {line.replace('_', ' ')}'s direction would run ahead of its "
                        f"share of your round ({share:.0%}, rounded up); submit under your other direction")
        rule = self._check(session, "submit", target, why)
        if self.pipeline is not None and self.pipeline.rolling and target["gate"] != "skipped":
            if not self._factor_slots(agent):
                raise ValueError("Downstream capacity: no factor slots remaining for you this step")
        result = super()._call(token, session, "submit", data)
        job, info = self.pending[-1]
        if target["gate"] == "skipped":
            info["route"] = "direct"
        if named is not None:
            info["directive"] = named
        if line is not None:
            counts = self.line_counts.setdefault((agent, self.round), {})
            counts[line] = counts.get(line, 0) + 1
        if self.pipeline is not None:
            if item is not None:
                info["item"] = item
            self.pipeline.submitted(agent, info["id"], item, self.round)
            if target["gate"] != "skipped":
                self.step_jobs.append((job, info))
                if self.pipeline.rolling and stage == rules.submit_stage:
                    result["factor_slots_remaining"] = self._factor_slots(agent)
        self._done(session, "submit", target, rule, factor_id=result["factor_id"])
        return result

    def _org_post(self, token, session, data):
        if not session.researcher:
            raise ValueError("Only workers post to a board")
        channel = self.rules.channel(session.agent, data.get("to"))
        target = {"channel": channel}
        rule = self._check(session, "post", target)
        result = super()._call(token, session, "post", data)
        if channel != TEAM:
            self.pending_posts[-1]["channel"] = channel
        self._done(session, "post", target, rule)
        return result

    def _vote(self, session, data):
        # A manager seat votes after the round closes; a stage that holds the gate votes in its step.
        in_step = (self.pipeline is not None and session.researcher
                   and self.pipeline.open == self.rules.stage(session.agent))
        if self.gate is None or session.agent not in self.rules.gate_seats or not (session.phase == "gate" or in_step):
            raise ValueError("Only the seats that hold the gate vote, " + (
                "in their stage's step" if self.pipeline is not None else "after a round closes"))
        mine = self.gate.vote(session.agent, self.round, data)
        self._act(session)
        self.log("gate_vote", votes={key: data["votes"][key]["vote"] for key in sorted(data["votes"])},
                 reasons={key: mine[key]["reason"] for key in sorted(data["votes"])}, **self._actor(session))
        left = [key for key in self.gate.queue_of(session.agent, self.round) if key not in mine]
        return {"accepted": True, "voted_on": len(mine), "left_in_queue": left}

    # ---- stages --------------------------------------------------------------------------------

    def _factor_slots(self, agent):
        """Reserve a downstream slot when a submission is admitted, before it finishes scoring.
        Under soft binding, submissions from outside the code stage can also be in this queue."""
        pipe = self.pipeline
        waiting = pipe.arrivals[pipe.after(pipe.submit)]
        occupied = sum(entry["kind"] == "factor" for entry in waiting)
        if pipe.stage_of[agent] == pipe.submit:
            own = sum(info["agent"] == agent for _, info in self.step_jobs)
            return max(0, pipe.output_limit(agent, occupied) - own)
        return max(0, pipe.downstream_capacity(pipe.submit) - occupied - len(self.step_jobs))

    def open_step(self, stage, number):
        """A stage's step of the round opens: its seats are handed what reached the stage since
        its last step. The last stage's share is its gate queue, one seat to a factor. Returns
        the seats that have something to work on and room to hand it over."""
        with self.lock:
            pipe = self.pipeline
            over = pipe.open_step(stage, self._score_of)
            seats = pipe.seats[stage]
            if stage == pipe.stages[-1]:
                records, dealt = [], {}
                for seat in seats:
                    for entry in pipe.inbox[seat]:
                        if entry["kind"] == "factor":
                            records.append({"id": entry["id"], "status": "accepted", "agent": entry["from"],
                                            "pnl_bps": self._score_of(entry["id"])})
                            dealt[entry["id"]] = (seat,)
                queue = set(self.gate.queue(number, records, (), judges=lambda record: dealt[record["id"]]))
                for seat in seats:                   # a factor the gate decided before is not judged again
                    pipe.inbox[seat] = [entry for entry in pipe.inbox[seat]
                                        if entry["kind"] == "returned" or entry["id"] in queue]
            self.log("org_step", round=number, stage=stage,
                     inbox={seat: [entry["id"] for entry in pipe.inbox[seat] if entry["kind"] != "returned"]
                            for seat in seats},
                     returned={seat: [entry["id"] for entry in pipe.inbox[seat] if entry["kind"] == "returned"]
                               for seat in seats},
                     beyond_cap=[entry["id"] for entry in over])
            return tuple(seat for seat in seats if (pipe.inbox[seat] or stage == pipe.stages[0])
                         and not (pipe.rolling and self.step_at_capacity(seat)))

    def step_at_capacity(self, agent):
        """Does the next stage lack space for anything else this seat could hand over?"""
        with self.lock:
            pipe, stage = self.pipeline, self.rules.stage(agent)
            if stage == pipe.stages[0]:
                return not pipe.idea_slots(agent, self.round)
            return stage == pipe.submit and pipe.rolling and not self._factor_slots(agent)

    def step_work_left(self, agent):
        """Whether a stage's seat has work of its stage left in the open step (`Pipeline.work_left`)."""
        with self.lock:
            if self.pipeline.rolling and self.step_at_capacity(agent):
                return False
            voted = self.gate.votes.get(self.round, {}).get(agent, {}) if agent in self.rules.gate_seats else ()
            return self.pipeline.work_left(agent, self.round, voted)

    def step_progress(self, agent):
        """Count distinct items handled by a seat, independent of tool calls and revisions."""
        with self.lock:
            pipe, key = self.pipeline, (agent, self.round)
            stage = pipe.stage_of[agent]
            if stage == pipe.stages[0]:
                return pipe.made.get(key, 0)
            if stage == pipe.stages[-1]:
                return len(self.gate.votes.get(self.round, {}).get(agent, {}))
            return len(pipe.taken.get(key, set()) | set(pipe.filed.get(key, {})))

    def close_step(self, stage, number):
        """The step closes. The factors submitted in it wait for their scores, and the scored
        ones are handed to the stage after the one that writes factors, whoever submitted them:
        they reach it at its next step, in this round if that step is still to come."""
        with self.lock:
            jobs, self.step_jobs = self.step_jobs, []
        for job, _ in jobs:
            self.jobs[job][1].exception()            # wait; a failed score is dealt with when the round closes
        with self.lock:
            scored = []
            for job, info in sorted(jobs, key=lambda pair: (pair[1]["agent"], pair[1]["id"], pair[1]["name"])):
                if self.jobs[job][1].exception() is None and info["id"] not in scored:
                    self.pipeline.arrive(info["id"], info["agent"], number)
                    scored.append(info["id"])
            self.pipeline.close_step()
            self.log("org_step_closed", round=number, stage=stage, scored=scored)

    def _stop_evidence(self, agent, payload):
        """Build the entire batch from broker-owned quick results before committing any stop.
        A resumed session may cite its seat's earlier checks without obtaining general job access."""
        previous = self.pipeline.stopped.get((agent, self.round), {})
        used = {check["factor_id"] for note in previous.values() for check in note["evidence"]}
        checked = {}
        for item, note in payload.items():
            checks = self.item_checks.get((agent, self.round, item), {})
            evidence = []
            for job in note["jobs"]:
                if job not in checks:
                    raise ValueError(f"{item}: cite your own qr-quick --item {item} jobs from this round")
                factor = checks[job]
                if factor in used:
                    raise ValueError(f"{item}: give distinct implementations and do not reuse stopped factors")
                future = self.jobs[job][1]
                if not future.done():
                    raise ValueError(f"{item}: quick job {job} is still pending")
                if future.cancelled() or future.exception() is not None:
                    raise ValueError(f"{item}: quick job {job} did not succeed")
                score = future.result()
                corr = score.get("max_abs_corr_seen")
                if type(corr) not in (int, float) or not ledger.GATE_CORR < corr <= 1:
                    raise ValueError(f"{item}: quick job {job} needs max_abs_corr_seen > {ledger.GATE_CORR}")
                used.add(factor)
                evidence.append({"job": job, "factor_id": factor, "max_abs_corr_seen": corr, "days": score.get("days")})
            checked[item] = {"reason": note["reason"].strip(), "evidence": evidence}
        return checked

    def _handover(self, session, data):
        if self.pipeline is None:
            raise ValueError("This team has no stages: there is nothing to hand over")
        if not session.researcher:
            raise ValueError("Only a stage's seats hand work over, in their step of a round")
        kinds = [kind for kind in ("ideas", "results", "back", "stopped") if data.get(kind) is not None]
        if len(kinds) != 1:
            if self.pipeline.rolling:
                raise ValueError("Give exactly one handover kind: ideas, results, back or stopped")
            raise ValueError('Give one of {"ideas": [...]}, {"results": {...}} or {"back": {...}}')
        kind, agent = kinds[0], session.agent
        checked = self.pipeline.check(agent, kind, data[kind], self.round)
        if kind == "stopped":
            checked = self._stop_evidence(agent, checked)
        target = {"kind": kind}
        rule = self._check(session, "handover", target)
        done = self.pipeline.apply(agent, kind, checked, self.round)
        if kind == "back" and agent in self.rules.gate_seats:
            for key in done["back"]:
                self.gate.reopen(key)                # it may come before the gate again
        self._act(session)
        self.log("handover", kind=kind, **done, **self._actor(session))
        self._done(session, "handover", target, rule)
        if self.pipeline.rolling and kind == "ideas":
            done["idea_slots_remaining"] = self.pipeline.idea_slots(agent, self.round)
        return {"accepted": True, **done}

    def _record_of(self, key):
        """A factor's ledger record: the one on file, or one written from its score while its
        round is still open."""
        for record in reversed(self.trials):
            if record["id"] == key and record["status"] == "accepted":
                return record
        scored = self._scored(key)
        return ledger.record(scored[0], score=scored[1]) if scored is not None else None

    def _inbox_view(self, agent):
        """A stage seat's inbox as its brief shows it."""
        pipe, rows = self.pipeline, []
        for entry in pipe.inbox[agent]:
            if entry["kind"] == "returned":
                row = {"sent_back_by": entry["from_stage"], "note": entry["note"]}
                if entry["what"] == "idea":
                    idea = pipe.items[entry["id"]]
                    row.update(item=idea["id"], title=idea["title"], hypothesis=idea["hypothesis"], family=idea["family"])
                else:
                    row.update(factor_id=entry["id"], item=entry.get("item"))
                rows.append(row)
            elif entry["kind"] == "idea":
                idea = pipe.items[entry["id"]]
                rows.append({key: idea[key] for key in ("title", "hypothesis", "family", "note")} | {"item": idea["id"]})
            else:
                record, work = self._record_of(entry["id"]), pipe.work.get(entry["id"], {})
                row = ledger.public(record, agent) if record is not None else {"id": entry["id"]}
                row["source"] = self.sources[entry["id"]]
                idea = pipe.items.get(work.get("item"))
                if idea is not None:
                    row["idea"] = {key: idea[key] for key in ("title", "hypothesis", "note")}
                row["stages"] = [{key: note[key] for key in ("stage", "result", "note")} for note in work.get("notes", [])]
                rows.append(row)
        return rows

    def _my_ideas(self, agent):
        """What became of a seat's ideas in closed rounds, newest first: which were written as
        factors, how those scored and how far they went. No code."""
        pipe, rows = self.pipeline, []
        mine = sorted((item for item in pipe.items.values() if item["agent"] == agent and item["round"] < self.round),
                      key=lambda item: (-item["round"], item["id"]))
        for item in mine[:MY_IDEAS_CAP]:
            factors = []
            for key in item["factors"]:
                entry = self.library.get(key)
                factors.append({"factor_id": key, "pnl_bps": entry and entry["pnl_bps"], "se_bps": entry and entry["se_bps"],
                                "stages": [{name: note[name] for name in ("stage", "result", "note")}
                                           for note in pipe.work[key]["notes"]],
                                # the last stage's decision, if the factor got that far
                                "gate": self.gate.state(key) if self.gate is not None and key in self.gate.known
                                else None})
            rows.append({"item": item["id"], "round": item["round"], "title": item["title"],
                         "taken_up": bool(item["factors"]), "factors": factors})
        return rows

    def close_gate(self, number):
        """After the gate seats' phase: count the votes, and write each factor's result into its
        ledger record, where the team reads it from the next round."""
        with self.lock:
            result = self.gate.close(number)
            notes = {key: [votes[key] for _, votes in sorted(self.gate.votes.get(number, {}).items()) if key in votes]
                     for key in result}
            for record in self.trials:
                if record["status"] != "accepted" or (record["round"] != number and self.pipeline is None):
                    continue
                if record["id"] in result:
                    record["gate"] = {**result[record["id"]], "votes": notes[record["id"]]}
                elif record["round"] == number and record["id"] in self.gate.skipped.get(number, []):
                    record["gate"] = {"result": "sent_past_the_gate"}
            self.log("gate_result", round=number, results=result,
                     approved=sorted(key for key, item in result.items() if item["result"] == "approved"),
                     rejected=sorted(key for key, item in result.items() if item["result"] == "rejected"),
                     never_reviewed=sorted(key for key, item in result.items() if not item["reviewed"]),
                     sent_past_the_gate=list(self.gate.skipped.get(number, [])))
            return result

    def plan_allocation(self, number, groups, max_move):
        """What the allocator may do before round `number`: each group's members and the round
        budget it gets if nothing moves, and the most that may be taken from groups in all."""
        with self.lock:
            self.plan = {"round": number, "groups": groups, "max_move": int(max_move)}

    def _allocate(self, session, data):
        if session.agent != self.rules.allocator or session.phase != "allocate" or self.plan is None:
            raise ValueError("Only the seat that holds allocate moves budget, before a round opens")
        moves, groups = data.get("moves"), self.plan["groups"]
        if not isinstance(moves, dict) or set(moves) - set(groups) or not all(type(v) is int for v in moves.values()):
            raise ValueError(f"moves maps groups ({', '.join(groups)}) to whole tokens, plus or minus")
        if sum(moves.values()) != 0:
            raise ValueError("The moves must add up to zero: budget only changes hands")
        taken = -sum(value for value in moves.values() if value < 0)
        if taken > self.plan["max_move"]:
            raise ValueError(f"You may move at most {self.plan['max_move']} tokens this round; these moves take {taken}")
        for group, value in moves.items():
            if groups[group]["round_budget"] + value < 0:
                raise ValueError(f"{group} has only {groups[group]['round_budget']} tokens this round")
        number = self.plan["round"]
        self.moves[number] = {group: value for group, value in sorted(moves.items()) if value}
        self._act(session)
        self.log("allocation", round=number, moves=self.moves[number], moved=taken,
                 max_move=self.plan["max_move"], agent=session.agent, phase=session.phase)
        return {"accepted": True, "moved_tokens": taken}

    def seat_moves(self, number, base):
        """The allocator's moves for round `number`, seat by seat. A group's gain is split equally
        over its seats; a cut is split in proportion to each seat's share of the round (`base`), so
        no seat is cut below zero."""
        with self.lock:
            moves = {}
            for group, value in self.moves.get(number, {}).items():
                members = self.plan["groups"][group]["members"]
                if value > 0:
                    each, rest = divmod(value, len(members))
                    moves.update({agent: each + (position < rest) for position, agent in enumerate(members)})
                    continue
                total, short = sum(base[agent] for agent in members), -value
                cuts = {agent: short * base[agent] // total for agent in members}
                short -= sum(cuts.values())
                for agent in members:              # the few tokens lost to rounding, where there is room
                    extra = min(short, base[agent] - cuts[agent])
                    cuts[agent] += extra
                    short -= extra
                moves.update({agent: -cut for agent, cut in cuts.items()})
            return moves

    def open_allocations(self, targets, room):
        """When a round opens: each worker's allocation (the scheduler's own dict, which a granted
        draw raises) and how far a draw could go."""
        with self.lock:
            self.round_targets, self.draw_room, self.drawn = targets, dict(room), {}

    def _draw(self, session, data):
        """A worker asks for its round back as it was before the allocator's move. There is room
        only where the move took at least a session's worth of tokens that the seat's own later
        rounds can cover; the whole room is granted at once, and it buys the seat a further session
        in this round."""
        if data["draw"] is not True or not session.researcher:
            raise ValueError("--draw is a worker's request, inside a round")
        room = self.draw_room.get(session.agent, 0) - self.drawn.get(session.agent, 0)
        if room <= 0:
            raise ValueError("There is nothing to draw on: no move took a session's worth of tokens from your "
                             "round that your later rounds could cover")
        target = {"room": room}
        rule = self._check(session, "draw", target)
        self.drawn[session.agent] = self.drawn.get(session.agent, 0) + room
        self.round_targets[session.agent] += room
        self._done(session, "draw", target, rule, granted=room)
        return {"granted_tokens": room,
                "note": "Added to this round: you continue in a fresh session after this one reaches its budget. "
                        "The tokens come out of your own later rounds."}

    def may_change_direction(self):
        """With the knob `pivot = "no_gain"`, a standing direction may change only after a round in
        which the team's best set did not improve."""
        if self.rules.template.knob.get("pivot") != "no_gain" or len(self.base_history) < 2:
            return True
        before, after = self.base_history[-2], self.base_history[-1]
        return after is None or (before is not None and after <= before)

    def _direct(self, session, data):
        agent = session.agent
        binds = agent in self.rules.directors
        if session.phase != "direct" or not (binds or agent in self.rules.advisors):
            raise ValueError("Only a seat that directs or advises gives directions, before a round opens")
        number = self.round + 1
        if binds and self.rules.template.knob.get("pivot") is not None:
            if data.get("all") is None:
                raise ValueError('This seat sets one direction for everyone: {"all": TEXT}')
            if self.directives.standing(agent) and not self.may_change_direction():
                raise ValueError("The direction stands: the team's best set improved in the last round")
        workers = self.rules.directs(agent)
        rolling = self.budget_policy == "rolling" and binds
        tool_target = data.get("tool_budget")
        if "tool_budget" in data:
            if not self.toolbox:
                raise ValueError("Tool budgets are disabled")
            if type(tool_target) is not int or not 0 <= tool_target <= self.tool_maximum:
                raise ValueError(f"tool_budget must be an integer from 0 to {self.tool_maximum}")
            data = {k: v for k, v in data.items() if k != "tool_budget"}
        extra = {}
        if "renew" in data:
            if not rolling or data.get("renew") is not True or "seats" in data or "all" in data:
                raise ValueError("Renew only standing directions, separately from a new assignment")
            status = self.directives.delivery(agent, number, workers)
            reason = data.get("reason")
            if not status["can_renew"]:
                raise ValueError("Every outstanding seat must have a standing direction to renew")
            if not isinstance(reason, str) or not 0 < len(reason.strip()) <= NOTE_CHARS:
                raise ValueError(f"Explain the decision to renew in 1 to {NOTE_CHARS} characters")
            extra = dict(kind="renewed", reason=reason.strip())
            data = {"seats": {w: self.directives.held_by(w)[agent]["text"] for w in status["pending_seats"]}}
        given = self.directives.issue(agent, self._role(agent), number, data, binds, workers)
        if tool_target is not None:
            self.tool_budget = tool_target
            self.log("tool_budget", round=number, agent=agent, target=tool_target, maximum=self.tool_maximum)
        if rolling:
            for worker in given:
                key = (number, agent, worker)
                if extra:
                    self.directives.renewals.add(key)
                else:
                    self.directives.renewals.discard(key)
        self._act(session)
        self.log("directions", round=number, binds=binds, given=given, agent=session.agent, phase=session.phase, **extra)
        return {"accepted": True, "seats": sorted(given),
                **(self.directives.delivery(agent, number, workers) if rolling else {})}

    # ---- rounds --------------------------------------------------------------------------------

    def _mark_round_duplicates(self, records):
        """Near-copies inside one round are marked as the duplicate check at submission compares:
        a seat's record against the factors of the seats whose library it reads, in the fixed
        record order. A pod's record never names another pod's factor. Where every seat reads the
        whole library this is L3's rule unchanged."""
        kept = []
        for entry in records:
            if entry["status"] != "accepted":
                continue
            values = self.evaluator.values(self.sources[entry["id"]])
            authors = self.rules.authors(entry["agent"], "library")
            for other, other_values, writer in kept:
                if (authors is None or writer in authors) and abs(
                        factor_correlation(values, other_values)) > ledger.GATE_CORR:
                    entry["same_round_duplicate_of"] = other
                    entry["verdict"] = "failed"
                    break
            else:
                kept.append((entry["id"], values, entry["agent"]))

    def finish_round(self):
        direct = {info["id"] for _, info in self.pending if info.get("route") == "direct"}
        super().finish_round()
        if self.gate is not None:
            records = [record for record in self.trials if record["round"] == self.round]
            if self.pipeline is None:
                queue = self.gate.queue(self.round, records, direct, self._judges)
            else:
                # The last stage voted on its queue inside the round; what was sent past it joins now.
                self.gate.send_past(self.round, [record["id"] for record in sorted(
                    (r for r in records if r["status"] == "accepted" and r["id"] in direct),
                    key=lambda r: (-(r.get("pnl_bps") or 0.0), r["id"]))])
                queue = self.gate.queues[self.round]
            judged = queue + self.gate.overflow[self.round]
            judges = ({"judges": {key: list(self.gate.judges[key]) for key in judged}}
                      if any(self.gate.judges[key] != self.gate.seats for key in judged) else {})
            self.log("gate_queue", round=self.round, factor_ids=queue,
                     sent_past_the_gate=list(self.gate.skipped[self.round]),
                     beyond_cap=list(self.gate.overflow[self.round]), **judges)
        if self.pipeline is not None:
            # Each factor's record carries its idea and what the stages said of it, for the seats
            # that read the record from the next round on.
            for record in self.trials:
                work = self.pipeline.work.get(record["id"])
                if work is None:
                    continue
                if work["item"] is not None:
                    record["item"] = work["item"]
                if work["notes"]:
                    record["stages"] = [{key: note[key] for key in ("stage", "round", "result", "note")}
                                        for note in work["notes"]]

    # ---- briefs --------------------------------------------------------------------------------

    def seat_brief(self, agent):
        """What a worker's brief says about its seat (`org`)."""
        with self.lock:
            seat = self.rules.seats[agent]
            brief = {"template": self.rules.template.name, "seat": seat.role}
            if self.toolbox:
                brief["toolbox"] = {**self.toolbox.brief(agent), "support_left": self.tool_budget,
                                    "can_pause": self.can_pause}
            if seat.groups:
                brief["groups"] = dict(seat.groups)
            if self.directives is not None:
                held = self.directives.held(agent)
                if self.rules.directors:
                    brief["directive"] = held[0] if len(held) == 1 else (held or None)
                    if len(held) > 1:
                        # Two leads: each direction's share of the seat's submissions in a round.
                        by_giver = self.directives.held_by(agent)
                        shares = self.rules.line_weights(tuple(by_giver))
                        counts = self.line_counts.get((agent, self.round), {})
                        brief["direction_shares"] = {
                            item["id"]: {"share": shares[self._role(giver)],
                                         "submitted_this_round": counts.get(self._role(giver), 0)}
                            for giver, item in by_giver.items()}
                advice = self.directives.advice_for(agent, self.round)
                if self.rules.advisors:
                    brief["advice"] = advice
            if self.pipeline is not None:
                pipe, stage = self.pipeline, self.rules.stage(agent)
                brief["stage"] = {"name": stage, "number": pipe.stages.index(stage) + 1, "stages": list(pipe.stages)}
                brief["inbox"] = self._inbox_view(agent)
                if pipe.rolling:
                    brief["budget_policy"] = self.budget_policy
                if stage == pipe.stages[0]:
                    brief["my_ideas"] = self._my_ideas(agent)
                    brief["ideas_handed_over_this_round"] = pipe.made.get((agent, self.round), 0)
                    if pipe.rolling:
                        brief["ideas_this_round"] = [{"id": row["id"], "title": row["title"]}
                                                     for row in pipe.items.values()
                                                     if row["agent"] == agent and row["round"] == self.round]
                        brief["idea_slots_remaining"] = pipe.idea_slots(agent, self.round)
                        brief["ideas_per_handover"] = IDEAS_PER_ROUND
                elif pipe.rolling and stage == pipe.submit:
                    brief["items_taken_this_round"] = sorted(pipe.taken.get((agent, self.round), ()))
                    brief["stopped_this_round"] = dict(pipe.stopped.get((agent, self.round), {}))
                    brief["factor_slots_remaining"] = self._factor_slots(agent)
                elif stage in pipe.filters():
                    brief["results_filed_this_round"] = dict(pipe.filed.get((agent, self.round), {}))
                elif stage == pipe.stages[-1]:
                    brief["my_votes"] = dict(self.gate.votes.get(self.round, {}).get(agent, {}))
            return brief

    def manager_brief(self, agent, phase):
        """What a manager seat is shown when its phase opens: what its role reads, and what its
        job needs (the gate's queue, the groups' scores, the workers and their directions)."""
        with self.lock:
            rules, seat = self.rules, self.rules.seats[agent]
            brief = {"phase": phase, "org": {"template": rules.template.name, "seat": seat.role},
                     "rounds_closed": self.round}
            if rules.reads(agent, "library") is not None:
                seen = self._scoped(self.library, agent)
                rows = []
                for position, entry in enumerate(sorted(seen.values(), key=lambda e: (-e["pnl_bps"], e["id"]))[:DIGEST_TOP]):
                    row = self.public_entry(entry, agent)
                    if position < DIGEST_SOURCES:
                        row["source"] = self.sources[entry["id"]]
                    rows.append(row)
                brief["library"] = {"factors": rows, "accepted": len(seen), "best_set": dict(self._base_for(agent))}
            if rules.reads(agent, "ledger") is not None:
                brief["ledger"] = ledger.digest(self._records_for(agent, self.trials), agent)
            if rules.reads(agent, "board") is not None:
                brief["board"] = self.public_posts(self._posts_for(agent, self.board), agent)[:DIGEST_POSTS]
            if phase == "gate":
                records = {r["id"]: r for r in self.trials if r["round"] == self.round and r["status"] == "accepted"}
                queue = []
                for key in self.gate.queue_of(agent, self.round):
                    item = ledger.public(records[key], agent)
                    item["source"] = self.sources[key]
                    queue.append(item)
                brief.update(round_judged=self.round, queue=queue, mode=self.gate.mode,
                             votes_needed=self.gate.needed if self.gate.mode == "votes" else None,
                             my_votes=dict(self.gate.votes.get(self.round, {}).get(agent, {})))
            if phase == "allocate":
                kind = next(kind for spec in rules.template.seats for kind, _ in spec.groups)
                brief.update({f"{kind}s": {group: {key: value for key, value in info.items() if key != "members"}
                                           for group, info in self.plan["groups"].items()},
                              "for_round": self.plan["round"], "max_move_tokens": self.plan["max_move"],
                              "moves_so_far": {str(number): moves for number, moves in sorted(self.moves.items())}})
            if phase == "direct":
                mine = rules.directs(agent)
                brief.update(for_round=self.round + 1, workers=list(mine),
                             binds=agent in rules.directors,
                             standing={worker: [item for giver, item in self.directives.held_by(worker).items()
                                                if giver == agent]
                                       for worker in mine} if agent in rules.directors else None,
                             may_change_direction=self.may_change_direction())
                if self.pipeline is not None:
                    brief["stages"] = {stage: list(seats) for stage, seats in self.pipeline.seats.items()}
                    brief["pipeline"] = self._pipeline_view()
            return brief

    def _pipeline_view(self):
        """What each stage passed on in the closed rounds, for the seat that directs the stages."""
        pipe, rows = self.pipeline, {}
        for number in range(1, self.round + 1):
            items = [item for item in pipe.items.values() if item["round"] == number]
            notes = [note for work in pipe.work.values() for note in work["notes"] if note["round"] == number]
            row = {"ideas": len(items), "ideas_taken_up": sum(bool(item["factors"]) for item in items),
                   "factors_scored": pipe.tally.get(number, {}).get("factors_scored", 0)}
            if pipe.rolling:
                row["ideas_stopped"] = pipe.tally.get(number, {}).get("ideas_stopped", 0)
            for stage in pipe.filters():
                for result in RESULTS:
                    row[f"{stage}_{result}"] = sum(note["stage"] == stage and note["result"] == result for note in notes)
            decided = self.gate.results.get(number, {}) if self.gate is not None else {}
            row["joined"] = sum(item["result"] == "approved" for item in decided.values())
            row["sent_back"] = pipe.tally.get(number, {}).get("sent_back", 0)
            rows[str(number)] = row
        return rows

    def org_stats(self):
        with self.lock:
            actions = {}
            for (action, outcome), count in sorted(self.counts.items()):
                actions.setdefault(action, {})[outcome] = count
            stats = {"template": self.rules.template.name, "binding": self.binding, "actions": actions}
            if self.gate is not None:
                stats["gate"] = self.gate.stats()
            if self.moves:
                stats["allocation"] = {str(number): moves for number, moves in sorted(self.moves.items())}
            if self.pipeline is not None:
                stats["pipeline"] = self.pipeline.stats()
            return stats
