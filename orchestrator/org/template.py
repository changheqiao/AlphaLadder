"""Read and check an organization template (TOML).

    [template]   name, workers
    [[seat]]     role, count, budget_share; optional group (a kind of group, e.g. "pod"; or two
                 kinds that cross, e.g. ["function", "division"]), group_size (default 2; one per
                 kind), kind ("worker" or "manager") and, for a manager role, leads (a kind of
                 group: the role has one seat for each group of that kind, in order, and each seat
                 reads, directs and judges its own group)
    [information] <role>.read and <role>.post: lists of records, each optionally limited to a group
                 kind, e.g. "library" (the whole team's) or "pod.library" (the seat's own pod's)
    [rights]     direct, accept, allocate, select: a role, or "program" (accept, select) or
                 "fixed" (allocate)
    [gate]       optional, when a role holds accept: mode "votes" (default) or "veto"
    [advice]     optional: role whose directions reach the workers and do not bind
    [pipeline]   optional: stages (worker roles in the order work passes through them) and submit
                 (the stage whose seats write the factors)
    [knob]       the template's one knob and any fixed settings of its machinery

The loader checks everything it can from the file alone, so a template that loads describes a team
the rest of the package can reason about. Whether the harness can run it is a separate question,
answered by `rules.Rules.unbuilt`.
"""
from dataclasses import dataclass, field
import hashlib
from importlib.resources import files
import tomllib

# Records a role can be given to read. "own" is a seat's own attempts; "reports" are messages
# addressed to the seat; "scores" are development scores without factor code; "submissions" are the
# round's scored factors waiting at the gate.
RECORDS = ("own", "library", "ledger", "board", "scores", "submissions", "reports")
POSTABLE = ("board", "reports")
RIGHTS = ("direct", "accept", "allocate", "select")
PROGRAM, FIXED = "program", "fixed"
GATE_MODES = ("votes", "veto")
DEFAULT_GROUP_SIZE = 2
NAMES = ("flat", "functional", "divisional", "pods", "committee", "matrix", "lab", "red_team", "startup")


class TemplateError(ValueError):
    pass


@dataclass(frozen=True)
class SeatSpec:
    role: str
    count: int
    budget_share: float
    kind: str                      # "worker" or "manager"
    groups: tuple = ()             # ((group kind, seats per group), ...): how its seats are split
    leads: str | None = None       # a manager role: the kind of group each of its seats leads

    def group_of(self, index):
        """{group kind: group name} for the role's seat number `index` (from 0). The first kind
        cuts the seats into blocks in order; a second kind crosses the first, so that every group
        of one kind holds seats from every group of the other."""
        names = {}
        if self.groups:
            first, size = self.groups[0]
            names[first] = f"{first}{index // size + 1}"
            for kind, other in self.groups[1:]:
                per_block = other // (self.count // size)
                names[kind] = f"{kind}{(index % size) // per_block + 1}"
        return names


@dataclass(frozen=True)
class Template:
    name: str
    workers: int
    seats: tuple[SeatSpec, ...]
    read: dict                     # role -> tuple of (group kind or None, record)
    post: dict                     # role -> tuple of (group kind or None, record)
    rights: dict                   # right -> role, "program" or "fixed"; direct may be a tuple of roles
    gate: dict = field(default_factory=dict)
    advice: str | None = None
    knob: dict = field(default_factory=dict)
    sha256: str = ""
    text: str = ""
    pipeline: dict = field(default_factory=dict)     # {"stages": (role, ...), "submit": role}, or empty

    @property
    def roles(self):
        return {seat.role: seat for seat in self.seats}

    def as_dict(self):
        """Everything the rule function needs, as plain JSON, so a run's `trial.json` carries its
        template and the checker needs no other file."""
        return {
            "name": self.name, "workers": self.workers, "sha256": self.sha256,
            "seats": [{"role": s.role, "count": s.count, "budget_share": s.budget_share, "kind": s.kind,
                       "groups": [list(pair) for pair in s.groups], "leads": s.leads} for s in self.seats],
            "read": {role: [list(item) for item in items] for role, items in self.read.items()},
            "post": {role: [list(item) for item in items] for role, items in self.post.items()},
            "rights": {key: list(value) if isinstance(value, tuple) else value for key, value in self.rights.items()},
            "gate": dict(self.gate), "advice": self.advice, "knob": dict(self.knob),
            "pipeline": {**self.pipeline, "stages": list(self.pipeline["stages"])} if self.pipeline else {},
        }


def from_dict(data):
    """The inverse of `Template.as_dict` (the checker rebuilds a run's template from `trial.json`)."""
    return Template(
        name=data["name"], workers=data["workers"],
        seats=tuple(SeatSpec(seat["role"], seat["count"], seat["budget_share"], seat["kind"],
                             tuple(tuple(pair) for pair in seat["groups"]), seat.get("leads"))
                    for seat in data["seats"]),
        read={role: tuple(tuple(item) for item in items) for role, items in data["read"].items()},
        post={role: tuple(tuple(item) for item in items) for role, items in data["post"].items()},
        rights={key: tuple(value) if isinstance(value, list) else value for key, value in data["rights"].items()},
        gate=dict(data.get("gate") or {}), advice=data.get("advice"), knob=dict(data.get("knob") or {}),
        sha256=data.get("sha256", ""),
        pipeline={**data["pipeline"], "stages": tuple(data["pipeline"]["stages"])} if data.get("pipeline") else {},
    )


def _record(text, role, groups, allowed, what):
    if not isinstance(text, str) or not text:
        raise TemplateError(f"{role}.{what}: each entry is a record name, not {text!r}")
    kind, _, record = text.rpartition(".")
    kind = kind or None
    if record not in allowed:
        raise TemplateError(f"{role}.{what}: unknown record {record!r}; choose from {', '.join(allowed)}")
    if kind is not None and kind not in groups:
        raise TemplateError(f"{role}.{what}: {text!r} names group kind {kind!r}, which no seat uses")
    if kind is None and record == "own":
        return (None, "own")
    return (kind, record)


def parse(text):
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise TemplateError(f"Not valid TOML: {exc}") from None
    unknown = set(data) - {"template", "seat", "information", "rights", "gate", "advice", "knob", "pipeline"}
    if unknown:
        raise TemplateError(f"Unknown table(s): {', '.join(sorted(unknown))}")
    head = data.get("template") or {}
    name, workers = head.get("name"), head.get("workers")
    if not isinstance(name, str) or not name.replace("_", "").isalnum():
        raise TemplateError("[template] needs a name of letters, digits and underscores")
    if type(workers) is not int or workers < 1:
        raise TemplateError("[template] needs workers, a positive integer")
    rights = dict(data.get("rights") or {})
    if set(rights) != set(RIGHTS):
        raise TemplateError(f"[rights] names exactly {', '.join(RIGHTS)}")
    direct = rights["direct"]
    rights["direct"] = tuple(direct) if isinstance(direct, list) else direct
    holders = {value for key in ("accept", "allocate") for value in [rights[key]] if value not in (PROGRAM, FIXED)}
    advice = (data.get("advice") or {}).get("role")

    seats, seen = [], set()
    for raw in data.get("seat") or []:
        extra = set(raw) - {"role", "count", "budget_share", "group", "group_size", "kind", "leads"}
        if extra:
            raise TemplateError(f"[[seat]] has unknown key(s): {', '.join(sorted(extra))}")
        role, count, share = raw.get("role"), raw.get("count"), raw.get("budget_share")
        if not isinstance(role, str) or not role.isidentifier() or role in seen or role in (PROGRAM, FIXED):
            raise TemplateError(f"[[seat]] needs a role name used once, not {role!r}")
        seen.add(role)
        if type(count) is not int or count < 1:
            raise TemplateError(f"{role}: count is a positive integer")
        if not isinstance(share, (int, float)) or isinstance(share, bool) or not 0 < share <= 1:
            raise TemplateError(f"{role}: budget_share is a number in (0, 1]")
        # A seat is a manager when the file says so, or when its role holds accept or allocate or
        # gives advice; every other seat is a worker.
        kind = raw.get("kind") or ("manager" if role in holders or role == advice else "worker")
        if kind not in ("worker", "manager"):
            raise TemplateError(f"{role}: kind is worker or manager")
        kinds, sizes = raw.get("group", []), raw.get("group_size", DEFAULT_GROUP_SIZE)
        kinds = [kinds] if isinstance(kinds, str) else kinds
        sizes = [sizes] * len(kinds) if isinstance(sizes, int) else sizes
        if (not isinstance(kinds, list) or len(kinds) > 2 or len(set(kinds)) != len(kinds)
                or not all(isinstance(k, str) and k.isidentifier() for k in kinds)):
            raise TemplateError(f"{role}: group is the name of a kind of group, e.g. \"pod\", or two kinds that cross")
        if (not isinstance(sizes, list) or len(sizes) != len(kinds)
                or not all(type(size) is int and size >= 1 and count % size == 0 for size in sizes)):
            raise TemplateError(f"{role}: group_size must divide the seat count, one size per kind of group")
        if len(kinds) == 2 and sizes[1] % (count // sizes[0]):
            raise TemplateError(f"{role}: the two kinds of group cannot cross evenly at these sizes")
        leads = raw.get("leads")
        if leads is not None and not isinstance(leads, str):
            raise TemplateError(f"{role}: leads is the name of a kind of group")
        seats.append(SeatSpec(role, count, float(share), kind, tuple(zip(kinds, sizes)), leads))
    if not seats:
        raise TemplateError("A template needs at least one [[seat]]")
    roles = {seat.role: seat for seat in seats}
    if sum(seat.count for seat in seats if seat.kind == "worker") != workers:
        raise TemplateError(f"Worker seats must add up to workers = {workers}; mark other seats kind = \"manager\"")
    if abs(sum(seat.budget_share for seat in seats) - 1) > 1e-9:
        raise TemplateError("budget_share must add up to 1 over all seats")
    groups = {kind for seat in seats for kind, _ in seat.groups}
    for seat in seats:
        if seat.leads is None:
            continue
        # How many groups of the kind there are, from the worker role that is split into them.
        led = [other.count // dict(other.groups)[seat.leads] for other in seats
               if other.kind == "worker" and seat.leads in dict(other.groups)]
        if seat.kind != "manager" or seat.groups or not led:
            raise TemplateError(f"{seat.role}: leads names a kind of group that a worker role is split into, "
                                "and only a manager role leads")
        if seat.count != led[0]:
            raise TemplateError(f"{seat.role}: one seat for each {seat.leads}, so count = {led[0]}")

    information = data.get("information") or {}
    if set(information) - set(roles):
        raise TemplateError(f"[information] names unknown role(s): {', '.join(sorted(set(information) - set(roles)))}")
    read, post = {}, {}
    for role in roles:
        rules = information.get(role) or {}
        if set(rules) - {"read", "post"}:
            raise TemplateError(f"[information] {role} takes read and post only")
        if "read" not in rules or "post" not in rules:
            raise TemplateError(f"[information] needs {role}.read and {role}.post")
        read[role] = tuple(_record(item, role, groups, RECORDS, "read") for item in rules["read"])
        post[role] = tuple(_record(item, role, groups, POSTABLE, "post") for item in rules["post"])
        for kind, _ in read[role] + post[role]:
            if kind is not None and roles[role].kind == "worker" and kind not in dict(roles[role].groups):
                raise TemplateError(f"{role} is not split into {kind} groups, so it has no own {kind}")

    def holder(right, allowed):
        value = rights[right]
        for item in (value if isinstance(value, tuple) else (value,)):
            if item not in roles and item not in allowed:
                raise TemplateError(f"rights.{right} = {item!r} is neither a role nor one of {', '.join(allowed) or 'none'}")
        return value
    holder("direct", ())
    holder("accept", (PROGRAM,))
    holder("allocate", (FIXED,))
    if holder("select", (PROGRAM,)) != PROGRAM:
        raise TemplateError("rights.select = \"program\": the selection rule is the same for every team")
    gate = dict(data.get("gate") or {})
    if gate and rights["accept"] == PROGRAM:
        raise TemplateError("[gate] needs a role in rights.accept")
    if set(gate) - {"mode"} or gate.get("mode", "votes") not in GATE_MODES:
        raise TemplateError(f"[gate] takes mode, one of {', '.join(GATE_MODES)}")
    if advice is not None and (advice not in roles or roles[advice].kind != "manager"):
        raise TemplateError("[advice] role must be a manager seat")
    knob = dict(data.get("knob") or {})
    pipeline = dict(data.get("pipeline") or {})
    if pipeline:
        stages = pipeline.get("stages")
        if (set(pipeline) - {"stages", "submit"} or not isinstance(stages, list) or len(stages) < 2
                or len(set(stages)) != len(stages)
                or not all(stage in roles and roles[stage].kind == "worker" for stage in stages)):
            raise TemplateError("[pipeline] takes stages, two or more worker roles in order, and submit")
        if pipeline.get("submit") not in stages:
            raise TemplateError("[pipeline] submit names the stage whose seats write the factors")
        pipeline = {"stages": tuple(stages), "submit": pipeline["submit"]}
    return Template(name, workers, tuple(seats), read, post, rights, gate, advice, knob,
                    hashlib.sha256(text.encode()).hexdigest(), text, pipeline)


def load(source):
    """A template from one of the shipped names (`NAMES`) or from a file path."""
    if isinstance(source, str) and source in NAMES:
        return parse((files("orchestrator") / "org" / "templates" / f"{source}.toml").read_text())
    with open(source, encoding="utf-8") as stream:
        return parse(stream.read())
