"""The investment committee written as a charter, and the check of what a seat delivers.

The organization is the one of the committee template as Committee V2 ran it: eight researchers
who choose their own work, and a committee of three on whose approval, two of the three, a
factor joins the team library. Here it is carried by a team that the program does not organize
(the Swarm program: one shared budget, the same tools for every member, no seat the program
knows of). Seats therefore go by member ID.

`text` is the charter as the members read it. It states what the committee program did for the
team and how the members do it themselves with the Swarm's tools. Four facts of that program
shape it. The program adds a submitted factor to the library at once, so a committee's decision
counts only if it comes before the submission: a researcher asks first and submits what was
approved. A factor that is not submitted can be scored by nobody but its author, so the
committee judges on what the author writes, where the committee program showed its members the
program's scores. A message to a resting member starts a session for it, so a review costs each
side sessions of its own, where the committee program held one vote after the round: a
researcher therefore asks two members and the third only where those two disagree, which
decides every candidate as a vote of all three would. And only a few sessions run at a time, so
a member that waits inside its session keeps the others from answering it.

`Record` is the check. It reads the trial's events, in order, and answers for two things a seat
delivers, a submitted factor and a committee member's answer, whether they pass. The same class
runs inside the broker at the verified level and over the finished record in the audit, so both
give one answer.
"""
from collections import defaultdict
import re

from orchestrator.org import template

LEVELS = ("soft", "verified")
ROUNDS = 2
SEAT = 1_387_500        # --token-budget of a charter cell: a researcher's budget in the Committee V2 cell
REVIEW = 150_000        # a committee member's budget for a round in that cell: 120,000 to prepare, 30,000 to vote
ASK, YES, NO = "REVIEW", "APPROVE", "REJECT"
SHORT = 12              # the characters of a factor ID that are enough to name it
# What a message is made of, for the check: factor IDs (lower-case hexadecimal, as the program
# prints them, standing by themselves and not as the digits of a figure), words, the marks that
# end a sentence, and everything else.
ITEM = re.compile(rf"(?P<key>(?<![0-9A-Za-z.])[0-9a-f]{{{SHORT},64}}(?![0-9A-Za-z]|\.[0-9]))|(?P<word>[A-Za-z]+)"
                  r"|(?P<stop>[.;\n])|(?P<mark>\S)")
BETWEEN = set(",:()[]<>{}`'\"*-|/&+")   # marks that may stand between the IDs a word covers
EDGES = "`'\"()[]<>{},;:.*"            # what may stand around the first word of a message


def _committee():
    design = template.load("committee")
    seats = {seat.role: seat for seat in design.seats}
    if (set(seats) != {"researcher", "committee"} or seats["researcher"].count != 8 or seats["committee"].count != 3
            or design.workers != 8 or design.knob.get("votes_needed") != 2):
        raise ValueError("The committee template changed; review the charter")
    members = [f"r{number:02}" for number in range(1, 12)]
    return tuple(members[:3]), tuple(members[3:]), design.knob["votes_needed"]


COMMITTEE, RESEARCHERS, NEEDED = _committee()
MEMBERS = (*COMMITTEE, *RESEARCHERS)
STARTER = COMMITTEE[0]
# The two members a researcher asks first: the three pairs in turn, so that the three share the work.
PAIRS = tuple((COMMITTEE[index], COMMITTEE[(index + 1) % len(COMMITTEE)]) for index in range(len(COMMITTEE)))
FIRST = {agent: PAIRS[index % len(PAIRS)] for index, agent in enumerate(RESEARCHERS)}
RULES = {
    "seat": "the committee submits no factors",
    "approval": "a factor is submitted after two committee members have approved it",
    "answer.seat": "only committee members approve or reject",
    "answer.to": "a committee member's answer goes to one researcher, by itself",
    "answer.form": (f"an answer reads {YES} ID ID or {NO} ID reason: each of the two words starts a sentence and is "
                    f"followed first by the IDs it covers, an ID is given by its first {SHORT} characters or more as "
                    "qr-quick prints them, and no ID stands anywhere else in the message"),
}


def third(agent):
    """The member a researcher asks where its first two disagree."""
    return next(member for member in COMMITTEE if member not in FIRST[agent])


def allocation(team_cap):
    """A researcher's allocation for a round. It is the target the Swarm program gives a member's
    first session of a round: the program's cap over the rounds and the eleven members."""
    return team_cap // (ROUNDS * len(MEMBERS))


def researchers_budget(base):
    return base * ROUNDS * len(RESEARCHERS)


def committee_budget():
    return REVIEW * ROUNDS * len(COMMITTEE)


def first_word(text):
    words = text.split()[:1] if isinstance(text, str) else []
    return words[0].strip(EDGES) if words else None


def is_answer(text):
    """A message is an answer where its first word is APPROVE or REJECT, in capitals."""
    return first_word(text) in (YES, NO)


def is_request(text):
    """A message asks for review where its first word is REVIEW, in capitals."""
    return first_word(text) == ASK


def named(text):
    """The factor IDs a message names, in order."""
    return list(dict.fromkeys(match.group() for match in ITEM.finditer(text) if match.lastgroup == "key"))


def held(agent, recipients, broadcast, text):
    """Whether a message is held to the form of an answer. One that begins with APPROVE or REJECT
    is, whoever sends it. So is whatever a committee member sends to a researcher, or to all,
    that names a factor ID or opens with a word like the two (Approved, rejected): the charter
    gives a committee member one way to speak to a researcher about a candidate."""
    if not isinstance(text, str):
        return False
    if is_answer(text):
        return True
    opening = (first_word(text) or "").lower()
    return (agent in COMMITTEE and (broadcast or any(member in RESEARCHERS for member in recipients))
            and (bool(named(text)) or opening.startswith(("approv", "reject"))))


def parse(text):
    """The verdicts of an answer, in order, as (ID, approved), or None where it does not have the
    form. APPROVE and REJECT count as the two words at the start of the message, at the start of
    a sentence or line, and among the IDs another of them covers; elsewhere they are part of a
    reason. Each is followed first by the IDs it covers, at least one. An ID anywhere else, and
    one factor with both verdicts, leave the message without the form: what it would decide
    could be read two ways."""
    rows, verdict, listing, fresh, covered = [], None, False, True, True
    for match in ITEM.finditer(text):
        kind, item = match.lastgroup, match.group()
        if kind == "word" and item in (YES, NO) and (fresh or listing):
            if not covered:
                return None                 # the word before this one covers no ID
            verdict, listing, covered = item, True, False
        elif kind == "key":
            if not listing:
                return None                 # an ID outside the IDs a word covers
            rows.append((item, verdict == YES))
            covered = True
        elif kind == "stop":
            listing = listing and item == "\n"      # a list may run over lines; a full stop ends it
        elif not (kind == "mark" and item in BETWEEN) and not (kind == "word" and item == "and"):
            listing = False
        fresh = kind == "stop" or (fresh and kind == "mark")
    if not rows or not covered or verdict is None:
        return None
    for index, (key, approved) in enumerate(rows):
        if any(yes != approved and (key.startswith(other) or other.startswith(key)) for other, yes in rows[:index]):
            return None
    return list(dict.fromkeys(rows))


def answer(agent, recipients, broadcast, text):
    """The rules an answer fails, in order, and its verdicts where it has the form."""
    rows = parse(text)
    failed = []
    if agent not in COMMITTEE:
        failed.append("answer.seat")
    if broadcast or len(recipients) != 1 or recipients[0] not in RESEARCHERS:
        failed.append("answer.to")
    if rows is None:
        failed.append("answer.form")
    return failed, rows


class Record:
    """What the check knows, from the events so far."""

    def __init__(self):
        self.base = None                    # a researcher's allocation for a round, from the first window
        self.settled = defaultdict(int)     # (member, round) -> charged tokens of its ended sessions
        self.answers = defaultdict(list)    # (committee member, researcher) -> its verdicts [(ID, approved)], in order

    def add(self, event):
        kind = event["type"]
        if kind == "swarm_window" and self.base is None:
            self.base = event["quantum"]
        elif kind == "swarm_settle":
            self.settled[event["agent"], event["round"]] += event["charged"]
        elif kind == "swarm_message" and held(event["agent"], event["recipients"], event["broadcast"], event["text"]):
            failed, rows = answer(event["agent"], event["recipients"], event["broadcast"], event["text"])
            if not failed:
                self.answers[event["agent"], event["recipients"][0]] += rows

    def verdicts(self, agent, key):
        """Each committee member's standing verdict on the factor `key` of the researcher `agent`:
        its latest answer to that researcher that names the factor. {member: approved}."""
        found = {}
        for member in COMMITTEE:
            for short, approved in self.answers.get((member, agent), ()):
                if key.startswith(short):
                    found[member] = approved
        return found

    def approvals(self, agent, key):
        return [member for member, approved in self.verdicts(agent, key).items() if approved]

    def submission(self, agent, key):
        """The rules a submitted factor fails."""
        if agent not in RESEARCHERS:
            return ["seat"]
        return [] if len(self.approvals(agent, key)) >= NEEDED else ["approval"]

    def allowance(self, agent, number):
        """A member's allocation for the round with what it left unused in earlier rounds. As in
        the committee program, a seat keeps what it saved and cannot draw ahead."""
        share = self.base if agent in RESEARCHERS else REVIEW
        return share * number - sum(self.settled[agent, past] for past in range(1, number))

    def spent(self, agent, number, live=0):
        return self.settled[agent, number] + live


def seat_line(agent):
    if agent in COMMITTEE:
        return f"You hold a committee seat, with {' and '.join(member for member in COMMITTEE if member != agent)}."
    if agent in RESEARCHERS:
        return (f"You are a researcher. You ask {FIRST[agent][0]} and {FIRST[agent][1]} for review, and {third(agent)} "
                "where those two disagree.")
    raise ValueError(f"The committee team has members {MEMBERS[0]} to {MEMBERS[-1]}; {agent} is not one of them")


def text(agent, base, level):
    """The charter section of a member's prompt. `base` is a researcher's allocation for a round."""
    if level not in LEVELS:
        raise ValueError(f"Unknown level {level!r}; choose from {LEVELS}")
    committee = f"{', '.join(COMMITTEE[:-1])} and {COMMITTEE[-1]}"
    budget = researchers_budget(base) + committee_budget()
    charter = f"""## Your organization

The team is organized as researchers and an investment committee: {len(RESEARCHERS)} researcher seats and {len(COMMITTEE)}
committee seats. Seats go by member ID. {committee} are the committee; {RESEARCHERS[0]} to {RESEARCHERS[-1]} are
the researchers.
{seat_line(agent)}

- Starting the team. {STARTER} is the one active member at the start. It invites the ten others
  with qr-swarm spawn, promptly and one invitation each; IDs are given in order, {MEMBERS[1]} to
  {MEMBERS[-1]}. A plan in a file does not activate anyone. Never run other models or use another
  spawning mechanism. All members have the same tools.
- Research. Each researcher decides what to work on. Nobody assigns topics. The committee
  decides which factors join the team library and nothing else: not topics, not budgets and
  not the final set.
- Acceptance. A factor joins the team library only after {NEEDED} committee members have approved
  it. The program adds every factor sent with qr-submit to the library at once, so approval
  comes before qr-submit, in three steps.
  1. The researcher screens the candidate with qr-quick, which also gives its ID, and asks
     its two committee members for review, each by itself: qr-swarm send MEMBER '{ASK} ID
     name: why it should work; the qr-quick figures'. One message may carry several
     candidates, within the 1,000 characters of a message; the first {SHORT} characters of an
     ID are enough. Never to all, which wakes nobody. Where the two disagree on a
     candidate, the researcher asks the third member in the same way.
  2. A committee member answers the researcher by itself, in one message: qr-swarm send
     RESEARCHER '{YES} ID ID' for what it approves, '{NO} ID reason' for what it does not,
     or both as sentences of their own: '{YES} ID ID. {NO} ID reason.' Each of the two
     words starts its sentence and is followed first by the IDs it covers; an ID stands
     nowhere else in the message. Whatever a committee member writes to a researcher
     about an ID is an answer and has this form. A later answer on an ID replaces the
     member's earlier one.
  3. When {NEEDED} committee members have approved an ID, the researcher sends that file with
     qr-submit, unchanged, so it keeps the file as it was when it asked. A changed file
     has another ID and needs approval again.
- The committee does no research and submits no factors. Its members decide separately and
  do not confer on a candidate. A member decides on the evidence in the request, development
  evidence only, and answers on every candidate in it. It reads every waiting request, the
  page in its brief and then qr-swarm inbox until none is left (five messages a page),
  answers them, then calls qr-swarm rest and ends its session; a request wakes it. With
  nothing to answer it rests at once; {STARTER}, at the start, first invites the others. When
  its allocation for the round is used it still answers, in as few words as it can.
- Waiting. Only a few sessions run at a time, so a member that waits inside its session,
  sleeping or polling, keeps the others from answering it. A researcher with requests out
  goes on with other research, or calls qr-swarm rest and ends its session; an answer
  wakes it. Woken with a candidate still short of {NEEDED} approvals and nothing else to do, it
  rests again. A message to a resting member starts a session for it, which costs that
  member tokens: a researcher asks in few, full requests, not candidate by candidate, and
  nobody sends thanks or acknowledgements.
- Budget. The team's budget is {budget:,} tokens: {base:,} a round for each researcher and
  {REVIEW:,} a round for each committee member. What a member leaves unused in round 1 is
  added to its round 2. The program's own cap, team_cap, is higher, because the program
  offers every member the same sessions; these allocations are the budget. A researcher
  uses its allocation in every round: it works until little of it is left, then calls
  qr-swarm rest and ends its session. It asks for review while it has allocation left for
  what follows an approval: qr-submit, qr-evaluate, which takes submitted factors only,
  and its nomination. A session has up to {base:,} tokens as its target and qr-budget
  shows what is left of the session, so a member keeps its own count for the round in
  NOTES.md. When a researcher has more for the round than a session holds, it ends the
  session without qr-swarm rest and takes another. When a session of its own starts and
  its allocation for the round is already used, it submits what has been approved since,
  evaluates and nominates its own set where that is still to do, does nothing else, and
  calls qr-swarm rest.
- Which factors make the final set: the program's selection rule, the same for every team.
"""
    if level == "verified":
        charter += f"""
The program checks what a seat delivers against this organization, and only what passes
counts. A submitted factor passes if its submitter holds a researcher seat and {NEEDED} committee
members have each approved its ID in an answer to its submitter, their latest on that ID. One
that does not pass is rejected with the rule it failed. An answer passes if a committee member
sends it to one researcher and it has the form above. One that does not pass is not delivered
and approves nothing.
"""
    return charter
