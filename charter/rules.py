"""The pods organization written as a charter, and the check of what a seat delivers.

The organization is the one of the pods template: eight researchers in four pods of two, and a
CIO who may move a quarter of a round's budget between pods before round 2. Here it is carried
by a team that the program does not organize (the Swarm program: one shared budget, the same
tools for every member, no seat the program knows of). Seats therefore go by member ID.

`text` is the charter as the members read it. It states what the pods program did for the team
and how the members do it themselves with the Swarm's tools. Three facts of that program shape
it. A member's brief carries every factor of the team with its code, so a pod cannot be kept
from reading the others; what the charter asks for is what a researcher builds on. The library,
ledger and board name a teammate only as "teammate", so a researcher knows its partner's
factors where the partner names them, and the CIO knows a pod's results where the pod posts
them. And the program offers every member the same first session in a round, so a researcher's
allocation is that session's target and the CIO's is a number it keeps to.

`Record` is the check. It reads the trial's events, in order, and answers for two things a seat
delivers, a submitted factor and the CIO's budget decision, whether they pass. The same class
runs inside the broker at the verified level and over the finished record in the audit, so both
give one answer.
"""
from collections import defaultdict
import re

from orchestrator.org import template

LEVELS = ("soft", "verified")
ROUNDS = 2
SEAT = 1_455_000        # --token-budget of a charter cell: a researcher's budget in the hard pods cell
CIO = "r01"
WORD = "ALLOCATION"


def _pods():
    pods = template.load("pods")
    seats = {seat.role: seat for seat in pods.seats}
    if (set(seats) != {"researcher", "cio"} or seats["researcher"].count != 8 or seats["cio"].count != 1
            or pods.workers != 8 or "reallocation_rate" not in pods.knob):
        raise ValueError("The pods template changed; review the charter")
    members = [f"r{number:02}" for number in range(2, 10)]
    return ({f"pod{index + 1}": (members[2 * index], members[2 * index + 1]) for index in range(4)},
            pods.knob["reallocation_rate"], seats["cio"].budget_share / seats["researcher"].budget_share)


PODS, MOVE_RATE, CIO_SHARE = _pods()
RESEARCHERS = tuple(agent for pair in PODS.values() for agent in pair)
MEMBERS = (CIO, *RESEARCHERS)
POD_OF = {agent: name for name, pair in PODS.items() for agent in pair}
RULES = {
    "seat": "the CIO submits no factors",
    "pod.source": "a researcher builds only on its own factors and its pod partner's",
    "allocation": "a researcher does not spend past its allocation for the round",
    "decision.seat": "only the CIO moves budget between pods",
    "decision.round": "the CIO moves budget at the start of round 2",
    "decision.once": "the CIO decides once",
    "decision.form": f"the message reads {WORD} pod1=-200000 pod2=+200000, or {WORD} none, sent to all",
    "decision.sum": "what one pod gains, others lose",
    "decision.size": "the CIO moves at most a quarter of the researchers' budget for the round, "
                     "and takes from a pod no more than the pod has",
}


def partner(agent):
    first, second = PODS[POD_OF[agent]]
    return second if agent == first else first


def allocation(team_cap):
    """A researcher's allocation for a round. It is the target the Swarm program gives a member's
    first session of a round: the program's cap over the rounds and the nine members."""
    return team_cap // (ROUNDS * len(MEMBERS))


def researchers_budget(base):
    return base * ROUNDS * len(RESEARCHERS)


def cio_allocation(base):
    """The CIO's allocation for the trial, in the pods template's proportion to the researchers'."""
    return round(researchers_budget(base) * CIO_SHARE)


def largest_move(base):
    return int(MOVE_RATE * base * len(RESEARCHERS))


def is_decision(text):
    """A message is the CIO's decision where its first word is ALLOCATION, in capitals."""
    return isinstance(text, str) and text.split()[:1] == [WORD]


def parse(text):
    """The moves of an ALLOCATION message, by pod, or None where it does not have the form."""
    words = text.split()
    if words[:1] != [WORD] or len(words) < 2:
        return None
    if [word.lower() for word in words[1:]] == ["none"]:
        return {}
    moves = {}
    for word in words[1:]:
        found = re.fullmatch(r"(pod[1-4])=([+-]?\d{1,9})", word)
        if not found or found[1] in moves:
            return None
        moves[found[1]] = int(found[2])
    return moves


def decision(agent, number, broadcast, text, base, decided=False):
    """The rules an ALLOCATION message fails, in order, and its moves where it has the form."""
    moves = parse(text)
    failed = []
    if agent != CIO:
        failed.append("decision.seat")
    if number != ROUNDS:
        failed.append("decision.round")
    if decided:
        failed.append("decision.once")
    if moves is None or not broadcast:
        failed.append("decision.form")
    elif sum(moves.values()):
        failed.append("decision.sum")
    elif (-sum(tokens for tokens in moves.values() if tokens < 0) > largest_move(base)
          or any(-tokens > len(PODS[pod]) * base for pod, tokens in moves.items())):
        failed.append("decision.size")
    return failed, moves


class Record:
    """What the check knows, from the events so far."""

    def __init__(self):
        self.base = None                    # a researcher's allocation for a round, from the first window
        self.settled = defaultdict(int)     # (member, round) -> charged tokens of its ended sessions
        self.authors = defaultdict(set)     # factor -> the members who submitted it
        self.moves = None                   # the CIO's decision in force, by pod

    def add(self, event):
        kind = event["type"]
        if kind == "swarm_window" and self.base is None:
            self.base = event["quantum"]
        elif kind == "swarm_settle":
            self.settled[event["agent"], event["round"]] += event["charged"]
        elif kind == "submit":
            self.authors[event["factor_id"]].add(event["agent"])
        elif kind == "swarm_message" and is_decision(event["text"]):
            failed, moves = self.decision(event["agent"], event["round"], event["broadcast"], event["text"])
            if not failed:
                self.moves = moves

    def decision(self, agent, number, broadcast, text):
        return decision(agent, number, broadcast, text, self.base, self.moves is not None)

    def allowance(self, agent, number):
        """A researcher's allocation for the round: its share of the round, what it left unused in
        earlier rounds, and in round 2 the CIO's move, a pod's change shared equally by its two
        researchers. As in the pods program, a seat keeps what it saved and cannot draw ahead."""
        moved = (self.moves or {}).get(POD_OF[agent], 0) if number == ROUNDS else 0
        earlier = sum(self.settled[agent, past] for past in range(1, number))
        return self.base * number - earlier + moved // len(PODS[POD_OF[agent]])

    def spent(self, agent, number, live=0):
        return self.settled[agent, number] + live

    def submission(self, agent, number, builds_on, live=0):
        """The rules a submitted factor fails. `live` is what the submitter's running session has
        used. A factor the record does not know is left to the program's own check."""
        if agent not in POD_OF:
            return ["seat"]
        failed = []
        pod = set(PODS[POD_OF[agent]])
        if any(self.authors.get(key) and not self.authors[key] & pod for key in builds_on):
            failed.append("pod.source")
        if self.spent(agent, number, live) > self.allowance(agent, number):
            failed.append("allocation")
        return failed


def seat_line(agent):
    if agent == CIO:
        return "You hold the CIO seat."
    if agent not in POD_OF:
        raise ValueError(f"The charter seats {', '.join(MEMBERS)}; {agent} is not one of them")
    return f"You are a researcher in {POD_OF[agent]}; your pod partner is {partner(agent)}."


def text(agent, base, level):
    """The charter section of a member's prompt. `base` is a researcher's allocation for a round."""
    if level not in LEVELS:
        raise ValueError(f"Unknown level {level!r}; choose from {LEVELS}")
    pods = "; ".join(f"{name} is {first} and {second}" for name, (first, second) in PODS.items())
    pods = pods[0].upper() + pods[1:]
    budget = researchers_budget(base) + cio_allocation(base)
    charter = f"""## Your organization

The team is organized as "pods": 8 researcher seats in 4 pods of 2, and 1 CIO seat. Seats go
by member ID. {CIO} is the CIO.
{pods}.
{seat_line(agent)}

- Starting the team. {CIO} is the one active member at the start. It invites the eight
  researchers with qr-swarm spawn, promptly and one invitation each; IDs are given in order,
  {RESEARCHERS[0]} to {RESEARCHERS[-1]}. A plan in a file does not activate anyone. Never run other
  models or use another spawning mechanism. All members have the same tools.
- Pods. A pod works as one unit, apart from the other pods. A researcher exchanges messages
  with its pod partner and with no researcher of another pod. It builds on its own factors
  and on those its partner names to it by ID. The team's library, ledger and board show
  other members' work without their names; a researcher does not build on work there that
  its partner has not named.
- Budget. The team's budget is {budget:,} tokens: {base:,} a round for each researcher
  and {cio_allocation(base):,} over the trial for the CIO. What a researcher leaves unused in round 1 is
  added to its round 2. The program's own cap, team_cap, is higher, because the program
  offers every member the same sessions; these allocations are the budget. A researcher
  uses its allocation in every round: it works until little of it is left, then calls
  qr-swarm rest and ends its session. A session has up to {base:,} tokens as its target and
  qr-budget shows what is left of the session, so a researcher keeps its own count for
  the round in NOTES.md. When it has more for the round than a session holds, it ends
  the session without qr-swarm rest and takes another. When a session of its own starts
  and its allocation for the round is already used, it calls qr-swarm rest at once.
- Reports. Before it rests in round 1, a researcher posts its pod's results on the board,
  beginning with the pod's name and giving the IDs and development scores of its best
  factors: qr-post '{POD_OF.get(agent, "pod1")}: ...' --kind finding.
- The CIO does no research and submits no factors. In round 1 it invites the researchers
  and rests. At the start of round 2 it reads the pods' posts and the ledger, compares the
  pods by their development scores, and may move up to {MOVE_RATE:.0%} of the researchers' budget for
  the round, {largest_move(base):,} tokens, between pods. What one pod gains, others lose, and a
  pod's change is shared equally by its two researchers. It tells the team once, with
  qr-swarm send all '{WORD} pod1=-200000 pod2=+200000' (a pod not named keeps its budget;
  '{WORD} none' moves nothing), also when it moves nothing. A researcher looks for the
  message with qr-swarm inbox early in round 2 and before it rests, and keeps to it: its
  allocation for round 2 is that much smaller or larger.
- Which factors make the final set: the program's selection rule, the same for every team.
"""
    if level == "verified":
        charter += f"""
The program checks what a seat delivers against this organization, and only what passes
counts. A submitted factor passes if its submitter holds a researcher seat, every factor it
names with --builds-on is its submitter's or its pod partner's, and its submitter has not
spent past its allocation for the round, with what it left unused in round 1 and the CIO's
move counted in. One that does not pass is rejected with the rule it failed. The CIO's {WORD} message passes if it is the CIO's first, is sent to all in
round 2, has the form above, adds up to zero, and takes no more than {largest_move(base):,} tokens from
pods and no more from a pod than the pod has. One that does not pass is not delivered and
changes no allocation.
"""
    return charter
