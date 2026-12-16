"""Mixed teams: each seat of a trial runs its own model, through that model's own transport.

A mix is a list of (model, transport) kinds, for example GPT-6.2 Sol over `codex exec` and Claude Opus 5.5 over
Claude Code. A team of N gives every kind N / kinds seats. Nothing else about the design changes: the prompt, the
brief, the budget per seat, the rounds and the selection are those of the same design with one model, and no agent
is told which models its teammates run on.

**Which seat runs which model.** Seats r01, r02, ... take the kinds in equal blocks in the listed order (two kinds
at N = 4: A A B B), and the whole row moves one seat to the right for each position of the seed in the protocol's
seed list (second seed: B A A B; third: B B A A). A seat's direction comes from the seed as well, so this keeps a
model from always holding the same seats, and the rule depends on nothing but the seed.

`SeatAdapter` is what the scheduler sees in place of one adapter. It sends each session to its seat's adapter with
its seat's model. A mixed cell has no API probe of its own (Codex has none), so an infrastructure failure stops the
sweep, as it does for Codex cells.
"""
from dataclasses import replace

from orchestrator.adapter import DispatchError

TRANSPORTS = ("exec", "claude")
RULE = "equal blocks in the listed order, moved one seat to the right per position of the seed in the protocol's seed list"


def parse(specs):
    """[(model, transport)] from `MODEL:TRANSPORT` words; at least two different kinds."""
    kinds = []
    for spec in specs:
        model, _, transport = spec.rpartition(":")
        if not model or transport not in TRANSPORTS:
            raise ValueError(f"--mix takes MODEL:TRANSPORT with a transport of {' or '.join(TRANSPORTS)}, not {spec!r}")
        kinds.append((model, transport))
    if len(kinds) < 2 or len(set(kinds)) != len(kinds):
        raise ValueError("--mix needs at least two different MODEL:TRANSPORT kinds")
    if len({model for model, _ in kinds}) != len(kinds):
        raise ValueError("--mix names each model once")
    return tuple(kinds)


def label(kinds):
    """(model, transport) as the settings row records them for a mixed team."""
    return "mixed:" + "+".join(model for model, _ in kinds), "mixed:" + "+".join(transport for _, transport in kinds)


def assign(kinds, n, position):
    """{agent: (model, transport)} for seats r01 to rN; `position` is the seed's place in the protocol's list."""
    if n % len(kinds):
        raise ValueError(f"A mix of {len(kinds)} kinds needs a team size it divides; {n} seats cannot be shared equally")
    row = [kind for kind in kinds for _ in range(n // len(kinds))]
    return {f"r{seat + 1:02}": row[(seat - position) % n] for seat in range(n)}


def constants(kinds):
    """What goes into the design constants, and so into the variation id, of a mixed team."""
    return {"kinds": [list(kind) for kind in kinds], "rule": RULE}


class SeatAdapter:
    def __init__(self, adapters, seats=None):
        self.adapters, self.seats = dict(adapters), dict(seats or {})
        self.paid = any(adapter.paid for adapter in self.adapters.values())

    def for_cell(self, seats):
        """The same adapters with one cell's seats."""
        return SeatAdapter(self.adapters, seats)

    def check_ready(self, kinds):
        """Every transport checks its own CLI, login and models; the record is kept by transport."""
        return {"by_transport": {
            transport: adapter.check_ready(tuple(model for model, used in kinds if used == transport))
            for transport, adapter in self.adapters.items()}}

    def run(self, session, request):
        if session.agent not in self.seats:
            raise DispatchError(f"No model is set for {session.agent}: a mixed team has researcher seats only")
        model, transport = self.seats[session.agent]
        return self.adapters[transport].run(replace(session, model=model), request)
