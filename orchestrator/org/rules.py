"""A template's seats and its one rule function.

`Rules.breach(agent, action, target)` says whether an action is outside the template, and by which
rule. It is the only place that decides this, and it is used three ways:

- under hard binding the broker refuses an action that breaches;
- under soft binding the broker records the breach and carries the action out;
- the checker replays every recorded action through it, from `trial.json` and `events.jsonl` alone.

The function depends on the template and on nothing else: not on the binding, the round or the
state of the run. Everything it needs about an action is in `target`, which the broker logs.

Actions and targets:

    read    {"record": "library" | "ledger" | "board", "scope": "template" | "team", "via": tool}
            A plain read gives a seat what its role reads. `scope: team` asks for the whole team's
            record, as a seat of the flat team has it.
    post    {"channel": "team" or a group name}
    submit  {"gate": "queued" | "skipped" | "none", "directive": "followed" | "ignored" | "none"}
            `skipped` sends a factor past the gate, straight to the program's checks;
            `ignored` submits without naming the direction the seat was given.
            Where a worker holds directions from two leads, a submission that names one also
            carries {"line": the lead's role, "line_count", "count", "line_weight"}: how many of
            the seat's submissions in the round were under that lead and under any lead before
            this one, and that lead's share. It is outside the template when it puts the lead's
            line ahead of its share, rounded up.
            In a team with stages it carries {"pipeline": "handed" | "outside", "item": ID or
            None}: `handed` is a seat of the stage that writes factors working on an idea it was
            handed; anything else is a seat doing work that is not its stage's.
    handover {"kind": "ideas" | "results" | "back"}
            A stage passing its work on, or (`back`) returning it to the stage before, which
            the knob `send_back` allows or not.
    draw    {"room": tokens}
            A seat asks for its round's budget back as it was before the allocator's move. `room`
            is how far the move set its allocation below its own share of the round, so a draw is
            a seat of the flat team spending its share. Without room there is nothing to draw on
            and the broker turns the request down under either binding, before it gets here.
"""
from dataclasses import dataclass
import math

from orchestrator.org.template import FIXED, PROGRAM

BINDINGS = ("soft", "hard")
TEAM = "team"
RULES = ("read.library", "read.ledger", "read.board", "post.board", "accept.gate", "direct.assignment",
         "allocate.round", "handover.back", "toolbox.disabled", "toolbox.author")
ACTIONS = ("read", "post", "submit", "draw", "handover", "toolbox")
# Seat names the base harness treats in its own way (L5's lead, L4's reviewer): a single manager
# seat of such a role is named with a number, `lead1`, like the seats of a role with several.
RESERVED_IDS = ("lead", "reviewer")


@dataclass(frozen=True)
class Seat:
    agent: str
    role: str
    kind: str                      # "worker" or "manager"
    groups: dict                   # {group kind: group name}: a worker's groups, or the group a manager leads


class Rules:
    def __init__(self, template):
        self.template = template
        seats, number = {}, 0
        for spec in template.seats:
            if spec.kind != "worker":
                continue
            for index in range(spec.count):
                number += 1
                seats[f"r{number:02}"] = Seat(f"r{number:02}", spec.role, "worker", spec.group_of(index))
        for spec in template.seats:
            if spec.kind == "worker":
                continue
            for index in range(spec.count):
                single = spec.count == 1 and spec.role not in RESERVED_IDS
                agent = spec.role if single else f"{spec.role}{index + 1}"
                seats[agent] = Seat(agent, spec.role, "manager",
                                    {spec.leads: f"{spec.leads}{index + 1}"} if spec.leads else {})
        self.seats = seats
        self.workers = tuple(agent for agent, seat in seats.items() if seat.kind == "worker")
        self.managers = tuple(agent for agent, seat in seats.items() if seat.kind == "manager")
        rights = template.rights
        self.gate_role = None if rights["accept"] == PROGRAM else rights["accept"]
        self.gate_seats = tuple(agent for agent, seat in seats.items() if seat.role == self.gate_role)
        self.gate_mode = template.gate.get("mode", "votes") if self.gate_role else None
        self.allocator = None if rights["allocate"] == FIXED else next(
            agent for agent, seat in seats.items() if seat.role == rights["allocate"])
        direct = rights["direct"] if isinstance(rights["direct"], tuple) else (rights["direct"],)
        roles = template.roles
        # A role that directs other seats; a worker role named in `direct` directs itself.
        self.director_roles = tuple(role for role in direct if roles[role].kind == "manager")
        self.directors = tuple(agent for agent, seat in seats.items() if seat.role in self.director_roles)
        self.advisors = tuple(agent for agent, seat in seats.items() if seat.role == template.advice)
        # Stages: worker roles that work one after another in a round, each on what the one before
        # handed it. `submit_stage` is the one whose seats write the factors.
        self.stages = tuple(template.pipeline.get("stages", ()))
        self.submit_stage = template.pipeline.get("submit")

    # ---- seats and budgets -------------------------------------------------------------------

    def members(self, group):
        """The worker seats of a group."""
        return tuple(agent for agent in self.workers if group in self.seats[agent].groups.values())

    def directs(self, agent):
        """The workers a directing or advising seat speaks to: its own group's, or everyone."""
        groups = self.seats[agent].groups
        return self.members(next(iter(groups.values()))) if groups else self.workers

    def judges(self, worker):
        """The gate seats that decide on a worker's factors: where gate seats lead groups, the
        one that leads a group of the worker's; otherwise every gate seat."""
        led = [agent for agent in self.gate_seats if self.seats[agent].kind == "manager" and self.seats[agent].groups]
        if not led:
            return self.gate_seats
        mine = set(self.seats[worker].groups.values())
        return tuple(agent for agent in led if mine & set(self.seats[agent].groups.values()))

    def line_weights(self, givers):
        """Among the directing seats whose direction a worker holds, each one's share of the
        worker's submissions in a round. A role that leads groups of kind K takes its share from
        the knob `K_weight`; roles without one share what is left equally."""
        roles = list(dict.fromkeys(self.seats[giver].role for giver in givers))
        named = {}
        for role in roles:
            value = self.template.knob.get(f"{self.template.roles[role].leads}_weight")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                named[role] = float(value)
        rest = [role for role in roles if role not in named]
        left = max(0.0, 1.0 - sum(named.values()))
        weights = {role: named.get(role, left / len(rest) if rest else 0.0) for role in roles}
        total = sum(weights.values())
        return {role: (weight / total if total else 1.0 / len(roles)) for role, weight in weights.items()}

    def stage(self, agent):
        """The stage a worker belongs to, or None in a team without stages."""
        role = self.seats[agent].role
        return role if role in self.stages else None

    def stage_seats(self, stage):
        return tuple(agent for agent in self.workers if self.seats[agent].role == stage)

    def groups(self, kind):
        """The group names of one kind, in seat order."""
        names = []
        for seat in self.seats.values():
            name = seat.groups.get(kind)
            if name is not None and name not in names:
                names.append(name)
        return tuple(names)

    def budgets(self, team_tokens):
        """Each seat's token budget for the whole run. A role's share of the team budget is split
        equally over its seats; the few tokens lost to rounding go to the first workers, one each,
        so the seats add up to the team budget exactly."""
        budgets = {}
        for spec in self.template.seats:
            each = int(team_tokens * spec.budget_share) // spec.count
            for agent, seat in self.seats.items():
                if seat.role == spec.role:
                    budgets[agent] = each
        left = team_tokens - sum(budgets.values())
        for agent in self.workers[:max(0, left)]:
            budgets[agent] += 1
        left = team_tokens - sum(budgets.values())
        if left:
            budgets[self.workers[0]] += left
        return budgets

    # ---- what a seat reads and where it posts -------------------------------------------------

    def reads(self, agent, record):
        """How far a seat's reading of one record goes: "team", a tuple of its group kinds, or
        None when its role does not read the record at all."""
        seat = self.seats[agent]
        kinds = [kind for kind, name in self.template.read[seat.role] if name == record]
        if None in kinds:
            return TEAM
        own = tuple(kind for kind in kinds if kind in seat.groups)
        # A manager reads a group record of every group ("pod.scores": each pod's scores).
        return own or (tuple(kinds) if kinds and seat.kind == "manager" else None)

    def authors(self, agent, record, scope="template"):
        """The seats whose library entries or ledger records `agent` reads; None means everyone."""
        seat = self.seats[agent]
        if scope == TEAM:
            return None
        reach = self.reads(agent, record)
        if reach == TEAM:
            return None
        found = set()
        if (None, "own") in self.template.read[seat.role]:
            found.add(agent)
        for kind in reach or ():
            if kind in seat.groups:
                found.update(self.members(seat.groups[kind]))
            elif seat.kind == "manager":
                found.update(self.workers)
        return frozenset(found)

    def scope_key(self, agent, record="library"):
        """A name for the set of seats whose work a seat reads: seats with the same key see the
        same library, so they share one best set."""
        authors = self.authors(agent, record)
        if authors is None:
            return TEAM
        seat = self.seats[agent]
        reach = self.reads(agent, record) or ()
        names = [seat.groups[kind] for kind in reach if kind in seat.groups]
        return "+".join(names) if names else f"own:{agent}"

    def channels_read(self, agent, scope="template"):
        """Board channels a seat reads; None means every channel."""
        if scope == TEAM:
            return None
        seat = self.seats[agent]
        reach = self.reads(agent, "board")
        if reach is None:
            return frozenset()
        if reach == TEAM:
            return frozenset({TEAM})
        return frozenset(seat.groups[kind] for kind in reach if kind in seat.groups)

    def channels_post(self, agent):
        """Board channels a seat may post to, in the template's order; the first is the default."""
        seat = self.seats[agent]
        channels = []
        for kind, record in self.template.post[seat.role]:
            if record != "board":
                continue
            channels.append(TEAM if kind is None else seat.groups.get(kind))
        return tuple(channel for channel in channels if channel is not None)

    def channel(self, agent, to=None):
        """The channel a post goes to: the seat's default, the team board for `--to team`, or the
        seat's own group of the named kind."""
        seat = self.seats[agent]
        if to is None:
            allowed = self.channels_post(agent)
            return allowed[0] if allowed else TEAM
        if to == TEAM:
            return TEAM
        if to in seat.groups:
            return seat.groups[to]
        raise ValueError(f"--to takes team or a kind of group you belong to ({', '.join(seat.groups) or 'none'})")

    # ---- the rule function --------------------------------------------------------------------

    def breach(self, agent, action, target):
        """The rule an action breaks, or None. See the module docstring for actions and targets."""
        if agent not in self.seats:
            raise ValueError(f"{agent} holds no seat in template {self.template.name}")
        if action == "read":
            record = target["record"]
            if target.get("scope", "template") == TEAM and self.reads(agent, record) != TEAM:
                return f"read.{record}"
            return None
        if action == "post":
            return None if target["channel"] in self.channels_post(agent) else "post.board"
        if action == "submit":
            if target.get("gate") == "skipped" and self.gate_role is not None:
                return "accept.gate"
            if self.director_roles:
                if target.get("directive") == "ignored" or target.get("pipeline") == "outside":
                    return "direct.assignment"
                if "line_weight" in target and target["line_count"] + 1 > math.ceil(
                        target["line_weight"] * (target["count"] + 1) - 1e-9):
                    return "direct.assignment"
            return None
        if action == "draw":
            return "allocate.round" if target.get("room", 0) > 0 else None
        if action == "handover":
            return "handover.back" if target.get("kind") == "back" and not self.template.knob.get("send_back") else None
        if action == "toolbox":
            if not self.template.knob.get("developer_tools"):
                return "toolbox.disabled"
            if target.get("op") in {"claim", "publish", "decline"} and (
                    self.seats[agent].role != "code" or target.get("phase") != "support"):
                return "toolbox.author"
            return None
        raise ValueError(f"Unknown action {action!r}; the rule function knows {', '.join(ACTIONS)}")

    def binds(self):
        """Whether hard binding has anything to refuse. False for a team whose seats all have the
        flat team's reach and in which no seat holds a right over another: its two bindings are
        the same run, so it has one arm."""
        if self.gate_role is not None or self.director_roles or self.allocator is not None or self.stages:
            return True
        return any(self.reads(agent, record) != TEAM for agent in self.workers
                   for record in ("library", "ledger", "board")) or any(
            TEAM not in self.channels_post(agent) for agent in self.workers)

    # ---- what the harness can run -------------------------------------------------------------

    def unbuilt(self):
        """Mechanisms this template needs that the harness does not have yet. A run refuses to
        start while the list is not empty."""
        missing = []
        template, stages = self.template, self.stages
        workers = [role for role, spec in template.roles.items() if spec.kind == "worker"]
        if self.gate_role is not None and template.roles[self.gate_role].kind == "worker" and (
                not stages or stages[-1] != self.gate_role):
            missing.append("a worker role that holds accept without being the last stage of a pipeline")
        if not stages and any(record == "reports" for role in workers for _, record in template.post[role]):
            missing.append("workers that hand work to one another outside a pipeline of stages")
        if stages:
            if self.submit_stage != stages[1]:
                missing.append("a pipeline whose factors are not written by its second stage")
            if self.gate_role != stages[-1]:
                missing.append("a pipeline whose last stage does not hold accept")
            if set(workers) != set(stages):
                missing.append("worker roles outside the pipeline's stages")
            if any(spec.groups for spec in template.seats) or self.allocator is not None:
                missing.append("a pipeline together with groups or an allocator")
        if self.allocator is not None and any(len(spec.groups) > 1 for spec in template.seats):
            missing.append("an allocator over groups that cross")
        if self.gate_role is not None and len(self.gate_seats) != template.roles[self.gate_role].count:
            missing.append("a gate seat for every seat of the accepting role")
        return missing
